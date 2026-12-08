"""CUDA translation units and independent reference programs for run_parity."""
import ast
from dataclasses import dataclass
from functools import cache, partial
from hashlib import sha256
import inspect
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable

import lemma as lm
from lemma import core

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Case:
    name: str
    source: str
    group: str
    reference: Callable[[], core.Program] | None = None
    replay: bool = False


class ParityError(Exception):
    """A compiler, reference binding or result check failed."""


def saved_program(path):
    """Read the gather and recurrence equations in shipped specs reaching the VC.

    The canonical printer must reproduce the complete file, including shapes,
    index bounds, every definition and all outputs. Unsupported notation refuses.
    """
    def expr(node, index=False):
        if isinstance(node, ast.Name) and index:
            return core.IVar(node.id)
        if index and isinstance(node, ast.BinOp):
            ops = {ast.Add: "+", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%"}
            if type(node.op) in ops:
                return core.IBin(ops[type(node.op)], expr(node.left, True), expr(node.right, True))
        # sum[v:N](body) and max[v:N](init=x, body): reductions over v in 0 .. N - 1
        if (not index and isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript)
                and isinstance(node.func.value, ast.Name) and node.func.value.id in ("sum", "max")
                and isinstance(node.func.slice, ast.Slice) and isinstance(node.func.slice.lower, ast.Name)
                and node.func.slice.step is None):
            size = expr(node.func.slice.upper, True)
            size = size.value if isinstance(size, core.IConst) else size
            var = node.func.slice.lower.id
            if node.func.value.id == "sum" and not node.keywords and len(node.args) == 1:
                return core.Sum(var, size, expr(node.args[0]))
            if node.func.value.id == "max" and not node.keywords and len(node.args) == 2:
                return core.Max(var, size, expr(node.args[1]), expr(node.args[0]))   # read_expr dropped `init=`
        # select(i == j, a, b) and delta(i, j)
        if not index and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if (node.func.id == "select" and len(node.args) == 3 and isinstance(node.args[0], ast.Compare)
                    and [type(o) for o in node.args[0].ops] == [ast.Eq]):
                test = node.args[0]
                return core.Select(expr(test.left, True), expr(test.comparators[0], True),
                                   expr(node.args[1]), expr(node.args[2]))
            if node.func.id == "delta" and len(node.args) == 2:
                return core.Select(expr(node.args[0], True), expr(node.args[1], True), core.Const(1.0), core.Const(0.0))
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return core.IConst(node.value) if index else core.Const(node.value)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            slices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            at = tuple(expr(s, True) for s in slices)
            if node.value.id == "prev" and not index:
                return core.Prev(at)
            return (core.IRead if index else core.Read)(node.value.id, at)
        if not index:
            if isinstance(node, ast.BinOp):
                a, b = expr(node.left), expr(node.right)
                if isinstance(node.op, ast.Add):
                    return core.Add(a, b)
                if isinstance(node.op, ast.Sub):
                    return core.Add(a, core.Neg(b))
                if isinstance(node.op, ast.Mult):
                    return core.Mul(a, b)
                if isinstance(node.op, ast.Div):
                    return core.Mul(a, core.Fn("recip", b))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                return core.Const(-node.operand.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return core.Neg(expr(node.operand))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in core.FNS:
                arg, = node.args
                return core.Fn(node.func.id, expr(arg))
        raise ParityError(f"unsupported spec.lm expression {ast.unparse(node)}")

    def read_expr(text):
        try:
            # `max[v:N](init=x, body)` is not Python; read it as max[v:N](x, body)
            # `t[]` (a 0-d read) is not Python either; read it as t[()]
            return expr(ast.parse(text.replace("](init=", "](").replace("[]", "[()]"), mode="eval").body)
        except SyntaxError as exc:
            raise ParityError(f"unsupported spec.lm expression {text}") from exc

    text = path.read_text()
    program = core.Program([], [], [])
    for line in text.splitlines():
        if m := re.fullmatch(r"input (\w+): (index|real)\[([\d,]*)\](?: < (\d+))?", line):
            dims = tuple(int(d) for d in m[3].split(",") if d)
            program.inputs.append(core.Input(m[1], dims, m[2], int(m[4]) if m[4] else None))
        elif m := re.fullmatch(r"def (\w+)\[([^]]*)\] = (.*)", line):
            axes = [a.split(":") for a in m[2].split(", ") if a]
            vars_ = tuple(v for v, _ in axes)
            if scan := re.fullmatch(r"recur\(row 0: (.*); row (\w+) \+ 1: (.*)\)", m[3]):
                body = core.Scan(read_expr(scan[1]), read_expr(scan[3]))
            else:
                body = read_expr(m[3])
            program.defs.append(core.Def(m[1], vars_, tuple(int(n) for _, n in axes), body))
        elif line.startswith("output "):
            program.outputs = line[7:].split(", ")
        else:
            raise ParityError(f"unsupported spec.lm line {line}")
    if program.text() != text:
        raise ParityError("the reference program did not round-trip to the complete spec.lm")
    return program


def cumulative(n, width, smooth=False):
    t, c, k = map(core.IVar, ("t", "c", "k"))
    inputs = [core.Input("x", (n, width))]
    defs = []
    end = core.IBin("+", t, core.IConst(1))
    value = core.Sum("k", end, core.Read("x", (k, c)))
    if smooth:
        inputs.append(core.Input("state", (width,)))
        update = core.Add(core.Mul(core.Const(0.5), core.Prev((c,))), core.Read("x", (t, c)))
        defs.append(core.Def("h", ("t", "c"), (n + 1, width), core.Scan(core.Read("state", (c,)), update)))
        value = core.Read("h", (end, c))
    return core.Program(inputs, defs + [core.Def("ret", ("t", "c"), (n, width), value)], ["ret"])


@cache
def architecture(name):
    from examples.historical_architectures import cases as historical
    from examples.small_architectures import cases as small
    case = next(c for c in (*small(), *historical()) if c.name == name)
    args = case.inputs(3)
    compiled = lm.compile(case.model, loops=False)
    bound = compiled.sig.bind(*args).arguments
    _, kernel = compiled._trace(args, {}, bound, [])
    return kernel.ir


def plain_references():
    """Recover the same independent programs by the content hash used by tests/saved_cuda.py."""
    import test_cuda
    lookup = {}

    def add(spec):
        lookup[sha256(spec.text().encode()).hexdigest()[:16]] = lambda: spec

    for make in test_cuda.PROGRAMS.values():
        add(make().ir)
    add(test_cuda.hand_built_spec())
    # test_plain_cuda_with_any_argument_name returns the sum over axis 2.
    i, j, k = map(core.IVar, "ijk")
    for name in test_cuda.ARGUMENT_NAMES.values():
        output = core.Def("ret", ("i", "j"), (2, 3), core.Sum("k", 4, core.Read(name, (i, j, k))))
        add(core.Program([core.Input(name, (2, 3, 4))], [output], ["ret"]))
    return lookup


def fixture_cases():
    import test_dtypes as dt
    import test_float4 as f4
    import test_kernels as kernels

    def case(module, label, src, spec):
        return Case(f"tests/{module.__name__}.py::{label}", src, "Inline tests", spec, True)

    for label in ("DOT", "SCALAR"):
        yield case(f4, label, getattr(f4, label), f4.dot_spec)
    yield case(dt, "HALF_DOT", dt.HALF_DOT, f4.dot_spec)
    for dtype in ("signed char", "unsigned char", "short", "unsigned short", "int"):
        yield case(dt, f"LOOKUP[{dtype}]", dt.LOOKUP.replace("T*", dtype + "*"), partial(dt.lookup_spec, 10))
    # Reuse the same CUDA bodies and header/launch prefix as lift_one in test_dtypes.
    head = inspect.signature(dt.lift_one).parameters["head"].default + "// lemma: launch f grid 1 block 8\n"
    for test, argument, prefix in (
        (dt.test_conversions_between_floating_types_are_the_identity, "body", head),
        (dt.test_the_older_cuda_form_reads_every_floating_type_as_reals, "src", ""),
    ):
        mark, = (m for m in test.pytestmark if m.name == "parametrize" and m.args[0] == argument)
        for i, body in enumerate(mark.args[1]):
            yield case(dt, f"{test.__name__}[{i}]", prefix + body, dt.half_spec)

    t, k = map(core.IVar, ("t", "k"))
    dot = core.Sum("k", 128, core.Mul(core.Read("a", (t, k)), core.Read("b", (k,))))
    matvec = core.Program([core.Input("a", (4, 128)), core.Input("b", (128,))],
                          [core.Def("o", ("t",), (4,), dot)], ["o"])
    yield case(kernels, "MATVEC", kernels.MATVEC, lambda: matvec)
    for label in ("TILED", "TILED_2D", "TWO_COLUMNS", "REGISTERS", "PARTS", "PADDED"):
        yield case(kernels, label, getattr(kernels, label), kernels.product_spec)
    yield case(kernels, "WIDE", kernels.WIDE, kernels.wide_spec)
    yield case(kernels, "SIZED[n=5]", kernels.SIZED, partial(kernels.sized_spec, 5))


def corpus():
    sys.path.insert(0, str(ROOT / "tests"))
    from examples.attention_10k.verify import attention_spec
    from lemma.gpu import _AS_INDEX

    plain = plain_references()
    shipped = {}
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.cu"], cwd=ROOT).decode().split("\0")
    for name in sorted(p for p in paths if p and p.split("/")[0] in {"examples", "lemma", "tests"}):
        path = ROOT / name
        source = path.read_text()
        group = "Other tracked CUDA files"
        reference = None
        replay = False
        if path.with_name("spec.lm").is_file():
            group = "Shipped candidate/spec pairs"
            reference = cache(partial(saved_program, path.with_name("spec.lm")))
            replay = path.parent.name.startswith(("embed-", "arrive-"))
            shipped[source] = reference
        elif source in shipped:
            reference = shipped[source]
        elif path.parent.name in ("fused", "codex", "historical"):
            reference = partial(architecture, path.stem)
            replay = path.stem in ("linear_readout", "residual_mlp", "temporal_conv", "attention_pool")
        elif path.parent.name == "attention_10k":
            reference = attention_spec
        elif path.parent.name == "astra_cumsum" or path.stem == "cumsum_astra":
            reference = partial(cumulative, 1024, 256)
        elif path.stem in ("cumsum_n", "smooth_n"):
            smooth = path.stem == "smooth_n"
            reference = partial(cumulative, 9 if smooth else 7, 3, smooth)
            replay = True
        elif path.parent == ROOT / "tests/cuda":
            group = "Saved CUDA tests"
            reference = plain.get(path.stem)
            replay = reference is not None
        yield Case(name, source, group, reference, replay)
    yield Case("lemma/gpu.py::_AS_INDEX", _AS_INDEX, "Runtime")
    yield from fixture_cases()
