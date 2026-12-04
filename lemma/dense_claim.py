"""Generate concrete shape, read-bounds and semantic certificates for dense tensor blocks."""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import core, prove
from .python_claim import _coords, _signature
from .python_frontend import DenseProgram, DenseRef, DenseStep

KERNEL_ENTRY = "SHAPES.bend"
FLAT_ENTRY = "SOURCE.bend"
VERDICT = "BendTT verified dense instruction lowering and source shapes"
SOURCE_LIBRARIES = ("DenseShape.bend", "DenseSyntax.bend", "DenseInstruction.bend")
FLAT_LIBRARIES = ("Prelude.bend", "Kernel.bend", "Dense.bend", "DenseBounds.bend", "DenseUnit.bend")
FLAT_IMPORTS = ["import ./Dense.bend as D", "import ./DenseSyntax.bend as DS", "import ./SOURCE.bend as S"]
GLUE_IMPORTS = ""
_OPERATORS = {"+": "Plus", "*": "Times", "-": "Minus", "relu": "Relu", "@": "Matmul"}


@dataclass(frozen=True)
class Normalized:
    """Carry the raw executor IR while proving a candidate against its unit-axis normal form."""
    program: DenseProgram
    raw: core.Program


def comparison(spec, candidate, source):
    """Use a proved unit-axis normalization bridge for already-normalized candidates."""
    if type(source) is not DenseProgram or not any(1 in inp.shape for inp in spec.inputs):
        return spec, source
    # Callers can also submit a raw (un-normalized) IR candidate directly.
    # Preserve the original all-coordinate proof route for those programs.
    try:
        normalized_candidate = core.normalize(candidate)
        normalized = core.normalize(spec)
    except ValueError:
        # Some flat IR constants have no CUDA float32 spelling.
        return spec, source
    if any(normal != core.canon(d) for d, normal in zip(candidate.defs, normalized_candidate.defs)):
        return spec, source
    if all(normal == core.canon(d) for d, normal in zip(spec.defs, normalized.defs)):
        return spec, source
    return normalized, Normalized(source, spec)


def extra_imports(source):
    if isinstance(source, Normalized):
        from .dense_unit import bridge_imports
        return bridge_imports
    return []


def raw_source(source, spec, sizes):
    if isinstance(source, Normalized):
        # The candidate model omits the literal 1 when a one-term sum
        # disappears. Extend its table without renumbering any existing ID.
        for size in prove._Emitter(source.raw, source.raw).sid:
            if size not in sizes:
                sizes[size] = len(sizes)
        return source.program, source.raw
    return source, spec


def validate(source, spec):
    if tuple(spec.inputs) != source.inputs or not source.steps:
        raise prove.Unsupported("the IR input interface differs from the dense source")
    if len(spec.defs) != len(source.steps) or spec.outputs != ["ret"] or spec.defs[-1].name != "ret":
        raise prove.Unsupported("the dense IR must return the final source operation")
    if any(inp.kind != "real" for inp in spec.inputs):
        raise prove.Unsupported("the dense frontend requires real inputs")
    for item in (*spec.inputs, *spec.defs):
        if len(item.shape) not in (1, 2) or any(type(d) is not int or not 0 < d < prove.MAX_LITERAL
                                                for d in item.shape):
            raise prove.Unsupported("dense dimensions must be positive integers below 2^31")
    for i, (step, host) in enumerate(zip(source.steps, spec.defs)):
        if type(step) is not DenseStep or step.op not in _OPERATORS or step.shape != host.shape:
            raise prove.Unsupported("the IR shapes or operations differ from the dense source")
        arity = 1 if step.op in ("-", "relu") else 2
        if len(step.operands) != arity:
            raise prove.Unsupported("malformed dense operation")
        ranks = []
        for r in step.operands:
            if (type(r) is not DenseRef or type(r.local) is not bool or type(r.slot) is not int or
                    not 0 <= r.slot < (i if r.local else len(spec.inputs))):
                raise prove.Unsupported("dense operand is outside its source scope")
            operand = source.steps[r.slot] if r.local else source.inputs[r.slot]
            ranks.append(len(operand.shape))
        if (step.op == "@" and ranks != [2, 2]) or len(step.shape) != max(ranks):
            raise prove.Unsupported("dense operation has incompatible tensor ranks")
    if len(source.shape) != 2:
        raise prove.Unsupported("a dense program must return a matrix")


def _list(items):
    return "[" + ", ".join(items) + "]"


def _shape(shape):
    return _list(f"{axis}n" for axis in shape)


def _source_ops(source, sizes):
    """Serialize source operations independently of the reifier for host IR."""
    for i, step in enumerate(source.steps):
        args, shapes = [], []
        for r in step.operands:
            shape = source.steps[r.slot].shape if r.local else source.inputs[r.slot].shape
            ref = f"DS.Var{{{i - 1 - r.slot}n}}" if r.local else f"DS.Arg{{{r.slot}n}}"
            if step.op != "@":
                rank = "Matrix" if len(shape) == 2 else "Vector"
                ref = f"DS.{rank}{{{ref}}}"
            args.append(ref)
            shapes.append(shape)
        if step.op == "@":
            if any(len(shape) != 2 for shape in shapes) or shapes[0][1] not in sizes:
                raise prove.Unsupported("the IR lacks the source matrix contraction extent")
            args.insert(0, f"{sizes[shapes[0][1]]}n")
        yield f"DS.{_OPERATORS[step.op]}{{{', '.join(args)}}}"


def _block(source, sizes):
    lines = ["def start() -> DS.Block:", "  DS.Empty{}", ""]
    last = "start()"
    for i, (step, op) in enumerate(zip(source.steps, _source_ops(source, sizes))):
        vector = "True{}" if len(step.shape) == 1 else "False{}"
        lines += [f"def block{i}() -> DS.Block:", f"  DS.Line{{{vector}, {op}, {last}}}", ""]
        last = f"block{i}()"
    return [*lines, "def python_block() -> DS.Block:", "  " + last, ""]


def _materialized(bodies, *, certify=True):
    lines = []
    last = "K.End{}"
    for i, body in enumerate(bodies):
        lines += [f"def body{i}() -> K.Exp:", "  " + body, "",
                  f"def defs{i}() -> K.Defs:", f"  K.Def{{body{i}(), {last}}}", ""]
        last = f"defs{i}()"
    if not certify:
        return lines
    return [*lines, f"def materialization() -> {{compiled() == {last} : K.Defs}}:", "  {==}", ""]


def _checked_shapes(source):
    shapes = _list(_shape(s.shape) for s in reversed(source.steps))
    witness = "Unit{}"
    for step in source.steps:
        op = "({==}, {==})" if len(step.operands) == 2 else "{==}"
        witness = f"({op}, {witness})"
    return [f"def result_shapes() -> DSHP.Well(~dims, ~sizes, python_block(), {shapes}):", "  " + witness, ""]


def _bounded_reads(source):
    lines = ["def initial_shapes() -> +List<+List<Nat>>:", "  []", ""]
    previous = "initial_shapes()"
    for i, step in enumerate(source.steps):
        lines += [f"def locals{i}(j: Nat) -> +List<Nat>:", f"  DSHP.at_shape({previous}, j)", "",
                  f"def shapes{i}() -> +List<+List<Nat>>:", f"  {_shape(step.shape)} <> {previous}", ""]
        previous = f"shapes{i}()"
        coords = [f"v{j}" for j in range(len(step.shape))]
        bounds = [f"h{j}" for j in range(len(step.shape))]
        params = [(v, "Nat") for v in coords] + [
            (h, f"{{Nat.is_lt({v},{d}n) == True{{}} : Bool}}") for v, h, d in zip(coords, bounds, step.shape)]
        signature = _signature([p for p in prove.PRE if p[0] in ("ix", "io")], params)
        if step.op == "@":
            proof = "(Unit{}, +k => +hk => ((h0,(hk,Unit{})),(hk,(h1,Unit{}))))"
        else:
            operands = []
            for ref in step.operands:
                shape = source.steps[ref.slot].shape if ref.local else source.inputs[ref.slot].shape
                operand = "Unit{}"
                for h in reversed(bounds[-len(shape):]):
                    operand = f"({h},{operand})"
                operands.append(operand)
            proof = operands[0] if len(operands) == 1 else "(" + ", ".join(operands) + ")"
        lines += [f"def reads_in_bounds{i}({signature}) ->",
                  f"    DB.Safe(~dims, ~locals{i}, ~ix, ~io, ~sizes, body{i}(), {_list(coords)}):",
                  "  " + proof, ""]
    return lines


def kernel_claim(source, spec, bodies, sizes):
    concrete = _list(f"{v - 1}n" for v in sorted(sizes, key=sizes.get))
    inputs = _list(_shape(inp.shape) for inp in spec.inputs)
    return "\n".join(["import Base", "import ./DenseSyntax.bend as DS", "import ./DenseShape.bend as DSHP",
                      "import ./DenseInstruction.bend as DI", "",
                      # Size interpretations in candidate proofs have to be positive even at unused IDs.
                      "def sizes(k: Nat) -> Nat:", f"  1n+DSHP.get({concrete}, k)", "",
                      "def dims(k: Nat) -> +List<Nat>:", f"  DSHP.at_shape({inputs}, k)", "",
                      *_block(source, sizes), *_checked_shapes(source)])


def flat_claim(source, spec, bodies, sizes):
    return "\n".join(["import Base", "import ./Kernel.bend as K", "import ./DenseSyntax.bend as DS",
                      "import ./Dense.bend as D", "import ./DenseBounds.bend as DB",
                      "import ./DenseShape.bend as DSHP", "import ./SHAPES.bend as H", "",
                      "def sizes(k: Nat) -> Nat:", "  H.sizes(k)", "",
                      "def dims(k: Nat) -> +List<Nat>:", "  H.dims(k)", "",
                      "def python_block() -> DS.Block:", "  H.python_block()", "",
                      "def compiled() -> K.Defs:", "  D.compile(python_block())", "",
                      *_materialized(bodies), *_bounded_reads(source), *source_theorem(source)])


def declarations(source, spec, bodies, sizes):
    if isinstance(source, Normalized):
        from . import dense_unit
        sizes = dict(sizes)
        program, _ = raw_source(source, spec, sizes)
        return [*_block(program, sizes),
                "def same_source() -> {python_block() == S.python_block() : DS.Block}:", "  {==}", "",
                "def sizes(k: Nat) -> Nat:", "  S.sizes(k)", "",
                *_materialized(bodies, certify=False),
                "def compiled() -> K.Defs:", f"  defs{len(bodies)-1}()", "",
                *dense_unit.bridge(program, sizes)]
    return [*_block(source, sizes),
            "def same_source() -> {python_block() == S.python_block() : DS.Block}:", "  {==}", "",
            "def sizes(k: Nat) -> Nat:", "  S.sizes(k)", "",
            "def compiled() -> K.Defs:", "  D.compile(python_block())", "", *_materialized(bodies)]


# The pair's ordinary proof abstracts over size IDs. Instantiate that proof
# at the certificate's concrete table so the source sum uses the Python extent.
_PARAMS = [p for p in prove.PRE if p[0] != "n"]
_ARGS = ", ".join(f"~{p}" for p, _ in _PARAMS)


def source_theorem(source, hyps=(), candidate=None):
    unit = isinstance(source, Normalized)
    shape = source.program.shape if unit else source.shape
    coord = _coords(*shape)
    algebra = [p for p in prove.AXIOMS if p[0] in ("add_comm", "add_zero")] if unit else []
    decl = _signature(_PARAMS + algebra, coord)
    model = _ARGS + ", ~sizes"
    at = "[v0, v1]"
    meaning = f"D.meaning({model}, python_block(), 0n, {at})"
    value = f"K.value({model}, compiled(), 0n, {at})"
    name = "source_result" if candidate is None else "lowering_sound"
    sound = f"D.compile_sound({model}, python_block(), 0n, {at})"
    if unit:
        normalized = f"normalized_sound({_ARGS}, ~add_comm, ~add_zero, v0, v1, hrow, hcol)"
        raw = f"K.value({model}, S.compiled(), 0n, {at})"
        sound = f"Equal.trans(R, {value}, {raw}, {meaning}, {normalized}, S.source_result({_ARGS}, v0, v1, hrow, hcol))"
    proof = [f"def source_value({_signature(_PARAMS, coord[:2])}) -> R:", f"  {meaning}", "",
             f"def {name}({decl}) -> {{{value} == source_value({_ARGS}, v0, v1) : R}}:", "  " + sound, ""]
    if candidate is None:
        return proof
    value = f"K.value({model}, system(), {candidate}n, {at})"
    return [*proof, "law source_result:", *(f"  for ~{a}: {ty}" for a, ty in _PARAMS),
            *(f"  for ~{a}: {ty}" for a, ty in _sized_hypotheses(hyps)),
            *(f"  for +{a}: {ty}" for a, ty in coord),
            f"  {{source_value({_ARGS}, v0, v1) == {value} : R}}", ""]


def _sized_hypotheses(hyps):
    # Change only calls to the size interpretation; names such as fn are unrelated.
    return [(name, re.sub(r"\bn\(", "sizes(", ty)) for name, ty in hyps]


def compose(stated, source):
    params = [name for name, _ in _PARAMS + stated.hyps]
    signature = ", ".join([*params, "v0", "v1", "hrow", "hcol"])
    model = _ARGS + ", ~C.sizes"
    same_args = ", ".join([model, *("~" + a for a, _ in stated.hyps), "v0", "v1"])
    value = f"K.value({model}, C.system(), {stated.place['C']['ret']}n, [v0, v1])"
    compiled = f"K.value({model}, C.compiled(), 0n, [v0, v1])"
    meaning = f"C.source_value({_ARGS}, v0, v1)"
    algebra = ", ~add_comm, ~add_zero" if isinstance(source, Normalized) else ""
    sound = f"C.lowering_sound({_ARGS}{algebra}, v0, v1, hrow, hcol)"
    return (f"\ndef C.source_result({signature}):\n"
            f"  Equal.trans(R, {meaning}, {compiled}, {value},\n"
            f"    Equal.sym(R, {compiled}, {meaning}, {sound}), C.same0({same_args}))\n")
