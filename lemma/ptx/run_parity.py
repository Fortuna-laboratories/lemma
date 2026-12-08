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

from lemma import clang, core, directives, gpu, prove
from . import ints
from . import lower_ptx
from .uop import Op
from . import machine
from .parity_cases import Case, ParityError, corpus
from . import ptx
from . import symbolic
from . import vc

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
    """Lower one instruction for the single-GPU gate: a flag access or fence (multi-GPU
    step 2) is refused here, as it was before the flag micro-ops existed. Only a module
    with flag directives reads them (`multi_gpu.check_launches`)."""
    if ins.op not in CONTROL:
        stmt = lower_ptx.lower(ins)
        if stmt.value.op in (Op.SYNC_LOAD, Op.SYNC_STORE, Op.FENCE):
            raise lower_ptx.Refused(f"{ins.text}: a flag access or fence, outside a module with "
                                    "`// lemma: flag` lines (multi_gpu.py)")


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
    entry: str             # PTX entry (linked name)
    grid: int
    block: int
    args: dict             # PTX parameter -> tensor name or scalar value
    types: dict            # tensor name -> CUDA element type
    scratch: dict = field(default_factory=dict)   # scratch buffer (not in the spec) -> shape


# Launches beyond this many in one source are not proved or replayed (a budget, reported
# as a refusal, never as a pass).
MAX_LAUNCHES = 64


def kernel_texts(source):
    """Each `__global__` function's text, by source name, in source order."""
    text = clang.strip_comments(source)
    starts = list(SIGNATURE.finditer(text))
    return {m[1]: text[m.start():(starts[k + 1].start() if k + 1 < len(starts) else len(text))]
            for k, m in enumerate(starts)}


def bind(source, kernels, symbols, declarations, spec):
    """The launches Lemma's launcher would run, in order, each bound to its PTX entry.

    With `// lemma: launch` lines: those launches, parameters bound to buffers by name and
    to sizes by `// lemma: size`. Without: the legacy form, one kernel per tensor named
    after it, in source order, 256 threads per block and `if (i >= N) return;` bounding
    the tensor's N elements; its `out` parameter is that tensor.

    A pointer to a buffer the spec does not name is a scratch buffer when a `// lemma:
    shape` line declares it (Lemma's launcher allocates it at that shape); a spec name
    is always the spec's tensor, whatever shape line it also has."""
    if directives.devices(source) is not None:
        # every launch runs on several ranks: proved by multi_gpu.py, never as one GPU's
        raise ParityError("a module on several GPUs (`// lemma: ranks`): bind it with multi_gpu.bind")
    sizes = {n: spec.shape_of(buf)[int(axis)] for n, buf, axis in clang._SIZE.findall(source)}
    declared = {m[1]: m[2].split() for m in clang._SHAPE.finditer(source)}
    if clang._UPDATE.search(source):
        raise ParityError("in-place update binding required")
    entry_of = {name: entry for entry, name in symbols.items()}
    launches = clang._LAUNCH.findall(source)
    plan = []
    if launches:
        for name, grid, block in launches:
            grid, block = (clang.size_value(v, sizes, f"launch of {name}") for v in (grid, block))
            plan.append((name, grid, block, False))
    else:
        for name, body in kernel_texts(source).items():
            guard = re.search(r"if\s*\(\s*i\s*>=\s*(\d+)\s*\)\s*return\s*;", body)
            if not guard or not spec.get(name) or int(guard[1]) != prod(spec.shape_of(name)):
                raise ParityError(f"no matching legacy launch bound and spec tensor for {name}")
            plan.append((name, (int(guard[1]) + gpu.BLOCK - 1) // gpu.BLOCK, gpu.BLOCK, True))
    if len(plan) > MAX_LAUNCHES:
        raise ParityError(f"{len(plan)} launches exceed the per-source budget of {MAX_LAUNCHES}")
    out = []
    for name, grid, block, legacy in plan:
        if name not in declarations or name not in entry_of or entry_of[name] not in kernels:
            raise ParityError(f"no PTX entry for the launch of {name}")
        kernel = kernels[entry_of[name]]
        args, types, scratch = {}, {}, {}
        for (param, ty), decl in zip(kernel.params, declarations[name].split(","), strict=True):
            m = re.search(r"(\w+)\s*$", decl)
            if not m:
                raise ParityError(f"cannot bind CUDA parameter {decl}")
            buf = m[1]
            if "*" in decl:
                if ty != "u64":
                    raise ParityError(f"pointer {buf} has PTX type {ty}")
                if legacy and buf == "out":
                    buf = name
                if not spec.input(buf) and not spec.get(buf):
                    if buf not in declared:
                        raise ParityError(f"buffer {buf} is neither a spec input nor a spec definition")
                    scratch[buf] = tuple(clang.size_value(v, sizes, f"shape of {buf}") for v in declared[buf])
                args[param] = buf
                elem = " ".join(re.sub(r"\b(?:const|__restrict__)\b|\*", "", decl[:m.start()]).split())
                if types.setdefault(buf, elem) != elem:
                    raise ParityError(f"{buf} is passed as two element types")
            elif buf in sizes and ty in ("s32", "u32", "b32"):
                args[param] = sizes[buf]
            else:
                raise ParityError(f"no concrete value for scalar {buf} ({ty})")
        out.append(Launch(entry_of[name], grid, block, args, types, scratch))
    return out


def buffer_types(launches):
    types = {}
    for launch in launches:
        for buf, ty in launch.types.items():
            if types.setdefault(buf, ty) != ty:
                raise ParityError(f"{buf} is passed as {types[buf]} and as {ty}")
    return types


def check_bend(kernels, spec, launches, timeout):
    # The VC memory reads a float element (half, bfloat16, float, double) as a real and an
    # integer element of an index input (signed or unsigned char, short, int) as a natural
    # below the spec's bound (symbolic.buffer_contract). It certifies no other element
    # representation: `unsigned`, a float index or an integer real has no contract.
    types = buffer_types(launches)
    for buf, ty in types.items():
        inp = spec.input(buf)
        index = inp is not None and inp.kind == "index"
        try:
            symbolic.buffer_contract(buf, ty, index, inp.bound if index else None)
        except ints.Unknown as exc:
            raise ParityError(str(exc)) from exc
    reports = vc.verify_launches(spec, [(kernels[l.entry], (l.grid,), (l.block,), l.args) for l in launches],
                                 timeout=timeout, types=types, scratch=scratch_shapes(launches))
    claims = 0
    for report in reports:
        # a launch that writes only scratch buffers has no claim of its own: what it
        # stores is proved in the claims of the launches that read it
        if (not report.result or not report.stores) and not report.scratch:
            raise ParityError("VC returned no store claims")
        for name, result, _, _ in report.result:
            if not result.ok:
                raise ParityError(f"{name}: {result.reason}")
            if not result.claim:
                raise ParityError(f"{name}: Bend returned no derived claim")
        for name, _, ok in report.int_checks:
            if not ok:
                raise ParityError(f"failed integer check: {name}")
        claims += len(report.result)
    if not claims:
        raise ParityError("VC returned no store claims")
    return claims


def scratch_shapes(launches):
    shapes = {}
    for launch in launches:
        for buf, shape in launch.scratch.items():
            if shapes.setdefault(buf, shape) != shape:
                raise ParityError(f"scratch buffer {buf} has two shapes")
    return shapes


def replay(kernels, spec, launches):
    """The launches, in order, on the CPU with one seeded input. Compare every output of
    the independent reference."""
    types = buffer_types(launches)
    dtypes = {"int": np.int32, "signed char": np.int8, "unsigned char": np.uint8, "short": np.int16,
              "unsigned short": np.uint16, "float": np.float32, "half": np.float16, "__half": np.float16,
              "__nv_bfloat16": np.uint16, "double": np.float64}
    for ty in types.values():
        if ty not in dtypes:
            raise ParityError(f"unknown concrete buffer element type {ty}")
    rng = np.random.default_rng(42)
    # A kernel that narrows to half or bfloat16 (in memory or in a register) gets dyadic
    # inputs k / 8, |k| <= 16, which both formats hold exactly: the reference over the
    # reals and the narrowed kernel then agree without loosening the tolerance.
    narrow = {"half", "__half", "__nv_bfloat16"} & set(types.values()) or any(
        ins.op[0] == "cvt" and len(ins.op) > 2 and ins.op[-2] in ("f16", "bf16", "bf16x2")
        for launch in launches for block in kernels[launch.entry].blocks.values() for ins in block.instrs)
    data = {}
    for inp in spec.inputs:
        if inp.kind == "index" and inp.name in types:
            data[inp.name] = rng.integers(0, inp.bound, inp.shape, dtype=dtypes[types[inp.name]])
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
        elif narrow:
            # Dyadic inputs keep the reference and the narrowed values exactly equal.
            data[inp.name] = rng.integers(-16, 17, inp.shape).astype(np.float32) / 8
        else:
            data[inp.name] = rng.uniform(-0.9, 1.1, inp.shape).astype(np.float32)
    expected = dict(data)
    for d in spec.defs:
        expected[d.name] = core.evaluate(d, expected)
    scratch = scratch_shapes(launches)
    for name, ty in types.items():
        if not spec.input(name):
            # every buffer a launch writes starts as NaN: an unwritten element shows
            data[name] = np.full(scratch[name] if name in scratch else spec.shape_of(name), np.nan, np.float32)
        if ty == "__nv_bfloat16":
            data[name] = (data[name].view(np.uint32) >> 16).astype(np.uint16)
        else:
            data[name] = data[name].astype(dtypes[ty], copy=False)
    for launch in launches:
        buffers = {p: data[a] if isinstance(a, str) else a for p, a in launch.args.items()}
        machine.launch(kernels[launch.entry], (launch.grid,), (launch.block,), buffers)
    for name in spec.outputs:
        if name not in types:
            raise ParityError(f"no launch is passed output {name}")
        if types[name] == "__nv_bfloat16":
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
    kernels = None
    try:
        kernels = ptx.read_module(text)
    except ptx.Unreadable as exc:
        r.kind, r.reason = "PTX reader", str(exc)
    else:
        r.passed = 2
        score_module(case, kernels, symbols, decls, timeout, r)
    census(text, symbols, r)
    if kernels:
        parsed = Counter(".".join(ins.op) for kernel in kernels.values()
                         for block in kernel.blocks.values() for ins in block.instrs)
        if parsed != r.ops:
            raise ValueError(f"{case.name}: opcode census differs from the parsed CFG")
    return r


def score_module(case, kernels, symbols, decls, timeout, r):
    """Lower every entry; then prove and replay the launches the source makes."""
    for kernel in kernels.values():
        for block in kernel.blocks.values():
            for ins in block.instrs:
                try:
                    lower(ins)
                except lower_ptx.Refused as exc:
                    r.kind = "Lower " + ("@pred " if ins.guard else "") + ".".join(ins.op)
                    where = f"{symbols.get(kernel.name, kernel.name)}: " if len(kernels) > 1 else ""
                    r.reason = f"{where}{block.label}: {exc}"
                    return
    r.passed = 3
    if case.reference is None:
        r.kind, r.reason = "Reference unavailable", "no independent tensor spec bound to this source"
        return
    try:
        spec = case.reference()
        launches = bind(case.source, kernels, symbols, decls, spec)
    except (ParityError, clang.Reject) as exc:
        r.kind, r.reason = "Launch/spec binding", str(exc)
        return
    try:
        r.claims = check_bend(kernels, spec, launches, timeout)
        r.passed = 4
    except (ParityError, ints.Unknown, lower_ptx.Refused, ptx.Unreadable, prove.Unsupported) as exc:
        r.reason = str(exc)
        r.kind = proof_category(r.reason)
    except (AttributeError, IndexError, KeyError, TypeError, RecursionError, ValueError) as exc:
        # Keep implementation errors visible and distinct from a principled refusal.
        r.kind, r.reason = "VC error", f"{type(exc).__name__}: {exc}"
    if case.replay:
        try:
            replay(kernels, spec, launches)
            r.cpu = "pass"
        except (ParityError, lower_ptx.Refused, ptx.Unreadable) as exc:
            r.cpu, r.cpu_reason = "fail", str(exc)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            r.cpu, r.cpu_reason = "error", f"{type(exc).__name__}: {exc}"


def proof_category(reason):
    for fragment, category in (
        ("scratch buffer", "Scratch buffers between launches"),
        ("beyond the flat gate's budget", "Claim size budget"),
        ("data-dependent condition", "Data-dependent branch"),
        ("loaded index data", "Data-dependent index elements"),
        ("holds 32-bit integers", "Typed tensor memory"),
        ("the spec makes it", "Typed tensor memory"),
        ("duplicate writers", "Shared-memory derivation"),
        ("uninitialized read", "Shared-memory derivation"),
        ("different barriers", "Shared-memory derivation"),
        ("no barrier between a store and a load", "Shared-memory derivation"),
        ("store sites of phase", "Shared-memory derivation"),
        ("numbering of the block's threads", "Shared-memory derivation"),
        ("not a mixed radix", "Shared-memory derivation"),
        ("does not name the writer", "Shared-memory derivation"),
        ("solves to a thread outside", "Shared-memory derivation"),
        ("changed once later phases", "Shared-memory derivation"),
        ("by-value", "Scalar size parameters"),
        ("cutpoint invariant", "Loop cutpoint invariants"),
        ("no invariant", "Shared-memory phase invariant"),
        ("approximate instruction", "Approximate math semantics"),
        ("neither a spec input nor a spec definition", "Intermediate buffer outside the spec"),
        ("unsupported spec.lm", "Spec notation outside the restricted decoder"),
        ("no typed tensor contract", "Typed tensor memory"),
        ("negative coefficient", "Signed integer certificates"),
        ("may be negative", "Integer range bounds"),
        ("not well-formed", "Tensor proof"),
        ("no base-2 exp or log", "Base-2 exp/log (no real reading)"),
        ("has no definition in the spec", "Intermediate buffer outside the spec"),
        ("is a recurrence, which cannot be inlined", "Recurrence intermediate"),
        ("is read and written", "Buffer read before it is written"),
        ("writes no buffer", "Buffer written by two launches"),
        ("per-source budget", "Launch budget"),
        ("thread-dependent condition before a loop", "Thread-dependent branch before a loop"),
        ("boxes (more than", "Thread-dependent branch"),
        ("directed rounding", "Directed rounding"),
        ("on the bits of an integer", "Float bit tricks"),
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
        ("cvt.sat", "Saturating conversion (cvt.sat)"),
        ("machine stack overflowed", "Bend stack depth in integer certificates"),
        ("cannot eliminate", "Bit-law elimination"),
        ("arithmetic index differs", "Bit-law elimination"),
        ("accepted only through a translated claim", "Translated claim only"),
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
    from .parity_report import render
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
        path = HERE.parents[1] / "prototypes" / "ptx_cfg" / "PARITY_REPORT.md"
        before, tail = path.read_text().split("<!-- measurements -->\n")
        _, after = tail.split("<!-- end measurements -->")
        path.write_text(before + "<!-- measurements -->\n" + report + "\n<!-- end measurements -->" + after)
    else:
        print(report)


if __name__ == "__main__":
    main()
