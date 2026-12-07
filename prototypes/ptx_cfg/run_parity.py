"""Measure complete NVRTC modules against the PTX reader, lowerer and proof driver."""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import re
import sys
import tempfile

import cupy
from cupy_backends.cuda.libs import nvrtc
import numpy as np

HERE = Path(__file__).resolve().parent
# The interpreter can belong to a different worktree with an editable Lemma install.
sys.path.insert(0, str(HERE.parents[1]))

from lemma import clang, core, gpu, prove
import ints
import lower_ptx
import machine
from parity_cases import Case, ParityError, corpus
import ptx
import vc

MODES = {"default": (), "fast": ("--use_fast_math",)}
SIGNATURE = re.compile(r"__global__\s+void\s+(\w+)\s*\(([^()]*)\)")
ENTRY = re.compile(r"\.entry\s+(\w+)\s*\(")
CONTROL = {("bra",), ("bra", "uni"), ("ret",)}


@dataclass
class Result:
    # Number of consecutive stages passed: compile, parse, lower, Bend.
    passed: int = 0
    kind: str = ""
    reason: str = ""
    cpu: str = "—"
    cpu_reason: str = ""
    digest: str = ""
    ops: Counter = field(default_factory=Counter)
    missing: Counter = field(default_factory=Counter)
    # First instruction refusal in each entry, independent of whole-module admission.
    entries: dict = field(default_factory=dict)
    claims: int = 0


def compile_ptx(source, names, options):
    program = nvrtc.createProgram(source, "parity.cu", (), ())
    try:
        for name in names:
            nvrtc.addNameExpression(program, name)
        nvrtc.compileProgram(program, options)
        symbols = {nvrtc.getLoweredName(program, name): name for name in names}
        return nvrtc.getPTX(program).decode().removesuffix("\0"), symbols
    except nvrtc.NVRTCError as exc:
        raise ParityError(nvrtc.getProgramLog(program).strip() or str(exc)) from exc
    finally:
        nvrtc.destroyProgram(program)


def lower(ins):
    if ins.op not in CONTROL:
        lower_ptx.lower(ins)


def entry_bodies(text):
    """Locate emitted entry bodies for the diagnostic inventory only."""
    braces = re.compile(r"[{}]")
    for entry in ENTRY.finditer(text):
        start = text.index("{", entry.end())
        depth = 1
        for token in braces.finditer(text, start + 1):
            depth += 1 if token[0] == "{" else -1
            if not depth:
                yield entry[1], text[start + 1:token.start()]
                break
        else:
            raise ValueError(f"unterminated entry in opcode census: {entry[1]}")


def census(text, symbols, result):
    for entry, body in entry_bodies(re.sub(r"//[^\n]*", "", text)):
        name = symbols.get(entry, entry)
        # Labels, standalone directives and inline-asm scopes have no opcode.
        body = re.sub(r"(?m)^[ \t]*(?:\$\w+:|\.pragma\b[^\n]*|\.loc\b[^\n]*)", "", body)
        for statement in body.split(";"):
            stmt = statement.strip().lstrip("{} \t\n").strip()
            if not stmt or stmt.startswith("."):
                continue
            if not (m := re.match(r"(@!?%\w+\s+)?([a-z]\w*(?:\.\w+)*)\b", stmt)):
                raise ValueError(f"unclassified instruction in {name}: {stmt}")
            mnemonic = m[2]
            result.ops[mnemonic] += 1
            try:
                lower(ptx.read_instruction(" ".join(stmt.split())))
            except (ptx.Unreadable, lower_ptx.Refused) as exc:
                key = ("@pred " if m[1] else "") + mnemonic
                result.missing[key] += 1
                if not result.entries[name]:
                    result.entries[name] = str(exc)


@dataclass
class Launch:
    grid: int
    block: int
    args: dict             # PTX parameter -> tensor name or scalar value
    types: dict            # tensor name -> CUDA element type


def bind(source, kernel, name, declarations, spec):
    sizes = {n: spec.shape_of(buf)[int(axis)] for n, buf, axis in clang._SIZE.findall(source)}
    launches = clang._LAUNCH.findall(source)
    if launches:
        if len(launches) != 1 or launches[0][0] != name:
            raise ParityError("ordered multi-launch composition required")
        _, grid, block = launches[0]
        grid, block = (clang.size_value(v, sizes, f"launch of {name}") for v in (grid, block))
    else:
        guard = re.search(r"if\s*\(\s*i\s*>=\s*(\d+)\s*\)\s*return\s*;", source)
        if not guard or name not in spec.outputs or int(guard[1]) != prod(spec.shape_of(name)):
            raise ParityError("no matching legacy launch bound and spec output")
        block = gpu.BLOCK
        grid = (int(guard[1]) + block - 1) // block
    if clang._UPDATE.search(source):
        raise ParityError("in-place update binding required")
    args, types = {}, {}
    for (param, ty), decl in zip(kernel.params, declarations.split(","), strict=True):
        m = re.search(r"(\w+)\s*$", decl)
        if not m:
            raise ParityError(f"cannot bind CUDA parameter {decl}")
        buf = m[1]
        if "*" in decl:
            if ty != "u64":
                raise ParityError(f"pointer {buf} has PTX type {ty}")
            if not launches and buf == "out":
                buf = name
            if not spec.input(buf) and not spec.get(buf):
                raise ParityError(f"no buffer shape for {buf}")
            args[param] = buf
            types[buf] = " ".join(re.sub(r"\b(?:const|__restrict__)\b|\*", "", decl[:m.start()]).split())
        elif buf in sizes and ty in ("s32", "u32", "b32"):
            args[param] = sizes[buf]
        else:
            raise ParityError(f"no concrete value for scalar {buf} ({ty})")
    return Launch(grid, block, args, types)


def check_bend(kernel, spec, launch, timeout):
    report = vc.verify(kernel, spec, grid=(launch.grid,), block=(launch.block,),
                       names=launch.args, loops=[], timeout=timeout)
    if not report.result or not report.stores:
        raise ParityError("VC returned no store claims")
    for name, result, _, _ in report.result:
        if not result.ok:
            raise ParityError(f"{name}: {result.reason}")
        if not result.claim:
            raise ParityError(f"{name}: Bend returned no derived claim")
    for name, _, ok in report.int_checks:
        if not ok:
            raise ParityError(f"failed integer check: {name}")
    # The generic VC memory currently reads every global word as a real. It
    # cannot certify another element representation even if the equations match.
    for buf, ty in launch.types.items():
        if ty != "float" or (spec.input(buf) and spec.input(buf).kind != "real"):
            raise ParityError(f"VC memory has no typed tensor contract for {buf} ({ty})")
    return len(report.result)


def replay(kernel, spec, launch):
    """One deterministic CPU launch. Compare every output of the independent reference."""
    dtypes = {"int": np.int32, "signed char": np.int8, "unsigned char": np.uint8, "short": np.int16,
              "unsigned short": np.uint16, "float": np.float32, "half": np.float16, "__half": np.float16,
              "__nv_bfloat16": np.uint16, "double": np.float64}
    for ty in launch.types.values():
        if ty not in dtypes:
            raise ParityError(f"unknown concrete buffer element type {ty}")
    rng = np.random.default_rng(42)
    data = {}
    for inp in spec.inputs:
        if inp.kind == "index" and inp.name in launch.types:
            data[inp.name] = rng.integers(0, inp.bound, inp.shape, dtype=dtypes[launch.types[inp.name]])
    for inp in spec.inputs:
        if inp.kind != "real":
            continue
        if inp.name == "head_embedding":
            # Full virtual table at the shipped shape. Give every selected row
            # independent data without materializing unused checkpoint weights.
            table = np.zeros(inp.shape, np.float32)
            rows = np.unique(data["token"] if "token" in data else data["tokens"])
            table[rows] = rng.standard_normal((len(rows), inp.shape[1]), dtype=np.float32)
            data[inp.name] = table
        elif launch.types.get(inp.name) in ("half", "__half", "__nv_bfloat16"):
            # Dyadic inputs keep the reference and the narrow buffer exactly equal.
            data[inp.name] = rng.integers(-16, 17, inp.shape).astype(np.float32) / 8
        else:
            data[inp.name] = rng.uniform(-0.9, 1.1, inp.shape).astype(np.float32)
    expected = dict(data)
    for d in spec.defs:
        expected[d.name] = core.evaluate(d, expected)
    for name, ty in launch.types.items():
        if name in spec.outputs:
            data[name] = np.full(spec.shape_of(name), np.nan, np.float32)
        if ty == "__nv_bfloat16":
            data[name] = (data[name].view(np.uint32) >> 16).astype(np.uint16)
        else:
            data[name] = data[name].astype(dtypes[ty], copy=False)
    buffers = {p: data[a] if isinstance(a, str) else a for p, a in launch.args.items()}
    machine.launch(kernel, (launch.grid,), (launch.block,), buffers)
    for name in spec.outputs:
        if launch.types[name] == "__nv_bfloat16":
            data[name] = (data[name].astype(np.uint32) << 16).view(np.float32)
        if not np.allclose(data[name], expected[name], rtol=2e-5, atol=2e-6, equal_nan=False):
            raise ParityError(f"concrete output {name} differs from its reference")


def measure(case, options, timeout):
    r = Result()
    decls = dict(SIGNATURE.findall(clang.strip_comments(case.source)))
    try:
        text, symbols = compile_ptx(case.source, decls, options)
    except ParityError as exc:
        r.kind, r.reason = "CUDA compilation", str(exc)
        return r
    r.passed = 1
    r.digest = sha256(text.encode()).hexdigest()
    r.entries = {symbols.get(e, e): "" for e in ENTRY.findall(text)}
    kernel = None
    try:
        kernel = ptx.read(text)
    except ptx.Unreadable as exc:
        r.kind = "Multi-entry module" if len(r.entries) > 1 else "PTX reader"
        r.reason = str(exc)
    else:
        r.passed = 2
        score_kernel(case, kernel, symbols, decls, timeout, r)
    census(text, symbols, r)
    if kernel:
        parsed = Counter(".".join(ins.op) for block in kernel.blocks.values() for ins in block.instrs)
        if parsed != r.ops:
            raise ValueError(f"{case.name}: opcode census differs from the parsed CFG")
    return r


def score_kernel(case, kernel, symbols, decls, timeout, r):
    for block in kernel.blocks.values():
        for ins in block.instrs:
            try:
                lower(ins)
            except lower_ptx.Refused as exc:
                r.kind = "Lower " + ("@pred " if ins.guard else "") + ".".join(ins.op)
                r.reason = f"{block.label}: {exc}"
                return
    r.passed = 3
    if case.reference is None:
        r.kind, r.reason = "Reference unavailable", "no independent tensor spec bound to this source"
        return
    try:
        spec = case.reference()
        if kernel.name not in symbols:
            raise ParityError(f"no CUDA parameter declaration bound to PTX entry {kernel.name}")
        name = symbols[kernel.name]
        launch = bind(case.source, kernel, name, decls[name], spec)
    except (ParityError, clang.Reject) as exc:
        r.kind, r.reason = "Launch/spec binding", str(exc)
        return
    try:
        r.claims = check_bend(kernel, spec, launch, timeout)
        r.passed = 4
    except (ParityError, ints.Unknown, lower_ptx.Refused, ptx.Unreadable, prove.Unsupported) as exc:
        r.reason = str(exc)
        r.kind = proof_category(r.reason)
    except (AttributeError, IndexError, KeyError, TypeError, RecursionError, ValueError) as exc:
        # Keep implementation errors visible and distinct from a principled refusal.
        r.kind, r.reason = "VC error", f"{type(exc).__name__}: {exc}"
    if case.replay:
        try:
            replay(kernel, spec, launch)
            r.cpu = "pass"
        except (ParityError, lower_ptx.Refused, ptx.Unreadable) as exc:
            r.cpu, r.cpu_reason = "fail", str(exc)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            r.cpu, r.cpu_reason = "error", f"{type(exc).__name__}: {exc}"


def proof_category(reason):
    for fragment, category in (
        ("by-value", "Scalar size parameters"),
        ("cutpoint invariant", "Loop cutpoint invariants"),
        ("no invariant", "Shared-memory phase invariant"),
        ("approximate instruction", "Approximate math semantics"),
        ("float comparison", "Float predicates"),
        ("negative immediate", "Signed integer certificates"),
        ("may leave the", "Integer range bounds"),
        ("on a float or predicate", "Integer operations on loaded tensor data"),
        ("is not an addition", "Disjoint bits in index arithmetic"),
        ("before it is defined in store", "Intermediate tensors in store claims"),
        ("depends on", "Thread-dependent branch"),
        ("access width", "Typed scalar memory"),
        ("vector access", "Vector memory"),
        ("max.f32", "Float maximum"),
        ("did not derive", "Tensor proof"),
        ("bend rejected", "Tensor proof"),
    ):
        if fragment in reason:
            return category
    return reason


# Operand types for standalone probes. Binary probes use two independent inputs.
HALF, BF = "__half", "__nv_bfloat16"
INTRINSICS = {
    "expf": ("float", "float"), "sqrtf": ("float", "float"), "rsqrtf": ("float", "float"),
    "logf": ("float", "float"), "fmaxf": ("float", "float", "float"), "rintf": ("float", "float"),
    "__float2half": (HALF, "float"), "__float2half_rn": (HALF, "float"),
    "__half2float": ("float", HALF), "__hadd": (HALF, HALF, HALF), "__hmul": (HALF, HALF, HALF),
    "__float2bfloat16": (BF, "float"), "__float2bfloat16_rn": (BF, "float"), "__bfloat162float": ("float", BF),
}


def math_probes():
    for fn, (out, *types) in INTRINSICS.items():
        names = ["x", "y"][:len(types)]
        header = ""
        if HALF in (out, *types):
            header = "#include <cuda_fp16.h>\n"
        if BF in (out, *types):
            header = "#include <cuda_bf16.h>\n"
        args = ", ".join(f"const {ty}* {n}" for ty, n in zip(types, names))
        source = (header + "// lemma: launch probe grid 1 block 1\n"
                  f'extern "C" __global__ void probe({out}* out, {args}) '
                  f'{{ out[0] = {fn}({", ".join(n+"[0]" for n in names)}); }}')
        x, y = (core.Read(n, (core.IConst(0),)) for n in ("x", "y"))
        value = {"expf": core.Fn("exp", x), "logf": core.Fn("log", x), "sqrtf": core.Fn("sqrt", x),
                 "rsqrtf": core.Fn("recip", core.Fn("sqrt", x)), "fmaxf": core.Max("k", 1, y, x),
                 "__hadd": core.Add(x, y), "__hmul": core.Mul(x, y)}.get(fn, x)
        spec = core.Program([core.Input(n, (1,)) for n in names], [core.Def("out", ("i",), (1,), value)], ["out"])
        yield Case(fn, source, "Math probes", None if fn == "rintf" else lambda s=spec: s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="compute_120", help="NVRTC virtual GPU architecture")
    parser.add_argument("--match", help="measure sources containing this substring")
    parser.add_argument("--timeout", type=int, default=30, help="seconds per Bend invocation")
    parser.add_argument("--entries", action="store_true", help="also print each entry's instruction diagnostic")
    parser.add_argument("--update-report", action="store_true", help="refresh measured tables in PARITY_REPORT.md")
    args = parser.parse_args()
    if args.update_report and (args.match or args.entries):
        parser.error("--update-report requires the whole corpus and the standard tables")
    from parity_report import render
    options = ["--std=c++14", "--gpu-architecture=" + args.arch]
    cuda = cupy.cuda.get_cuda_path()
    if cuda:
        options.append("-I" + str(Path(cuda) / "include"))
    with tempfile.TemporaryDirectory(prefix="lemma-parity-") as directory:
        os.environ.update(LEMMA_LLM="0", LEMMA_DEVICE="cpu", LEMMA_DTYPE="float32", LEMMA_QUIET="1",
                          LEMMA_STRICT="0", LEMMA_CACHE=directory)
        cases = [*corpus(), *math_probes()]
        if args.match:
            cases = [c for c in cases if args.match in c.name]
            if not cases:
                parser.error(f"no sources match {args.match!r}")
        runs = [(c, [measure(c, (*options, *flags), args.timeout) for flags in MODES.values()]) for c in cases]
    report = render(runs, args.arch, args.timeout, args.entries)
    if args.update_report:
        path = HERE / "PARITY_REPORT.md"
        before, tail = path.read_text().split("<!-- measurements -->\n")
        _, after = tail.split("<!-- end measurements -->")
        path.write_text(before + "<!-- measurements -->\n" + report + "\n<!-- end measurements -->" + after)
    else:
        print(report)


if __name__ == "__main__":
    main()
