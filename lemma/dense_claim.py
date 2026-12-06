"""Generate concrete shape, read-bounds and semantic certificates for dense tensor blocks."""
from __future__ import annotations

import re
from math import prod
from dataclasses import dataclass

from . import core, prove
from .python_claim import _signature
from .python_frontend import DenseProgram, DenseRef, DenseStep

KERNEL_ENTRY = "SHAPES.bend"
FLAT_ENTRY = "SOURCE.bend"
VERDICT = "BendTT verified dense instruction lowering and source shapes"
SOURCE_LIBRARIES = ("DenseLayout.bend", "DenseShape.bend", "DenseSyntax.bend", "DenseInstruction.bend")
FLAT_LIBRARIES = ("Prelude.bend", "Kernel.bend", "Dense.bend", "DenseBounds.bend", "DenseUnit.bend",
                  "FlattenBounds.bend", "NativeLayout.bend", "NativeIndex.bend", "SequenceOrder.bend")
FLAT_IMPORTS = ["import ./Dense.bend as D", "import ./DenseSyntax.bend as DS", "import ./SOURCE.bend as S"]
GLUE_IMPORTS = "import ./Dense.bend as D\n"
_OPERATORS = {"+": "Plus", "*": "Times", "-": "Minus", "relu": "Relu", "@": "Matmul",
              "sum0": "Sum0", "sum1": "Sum1", "flatten": "Flatten"}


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
        if not item.shape or any(type(d) is not int or not 0 < d < prove.MAX_LITERAL
                                                for d in item.shape):
            raise prove.Unsupported("dense dimensions must be positive integers below 2^31")
    for i, (step, host) in enumerate(zip(source.steps, spec.defs)):
        if type(step) is not DenseStep or step.op not in _OPERATORS or step.shape != host.shape:
            raise prove.Unsupported("the IR shapes or operations differ from the dense source")
        arity = 2 if step.op in ("+", "*", "@") else 1
        if len(step.operands) != arity:
            raise prove.Unsupported("malformed dense operation")
        ranks = []
        for r in step.operands:
            if (type(r) is not DenseRef or type(r.local) is not bool or type(r.slot) is not int or
                    not 0 <= r.slot < (i if r.local else len(spec.inputs))):
                raise prove.Unsupported("dense operand is outside its source scope")
            operand = source.steps[r.slot] if r.local else source.inputs[r.slot]
            ranks.append(len(operand.shape))
        if step.op == "flatten":
            valid = ranks[0] >= 2 and len(step.shape) == 2
        elif step.op in ("sum0", "sum1"):
            valid = ranks == [2] and len(step.shape) == 1
        else:
            valid = max(ranks) == len(step.shape) <= 2 and (step.op != "@" or ranks == [2, 2])
        if not valid:
            raise prove.Unsupported("dense operation has incompatible tensor ranks")
    if len(source.shape) not in (1, 2):
        raise prove.Unsupported("a dense program must return a vector or matrix")


def _list(items):
    return "[" + ", ".join(items) + "]"


def _shape(shape):
    return _list(f"{axis}n" for axis in shape)


def _operand_shape(source, ref):
    return source.steps[ref.slot].shape if ref.local else source.inputs[ref.slot].shape


def _tail_axes(shape):
    return [(width, prod(shape[i + 1:])) for i, width in enumerate(shape) if i]


def _shape_sizes(source, sizes):
    # Axes omitted by flat index simplification still occur in the source shape.
    table = dict(sizes)
    for step in source.steps:
        if step.op == "flatten":
            for pair in _tail_axes(_operand_shape(source, step.operands[0])):
                for dimension in pair:
                    if dimension > 1 and dimension not in table:
                        table[dimension] = len(table)
    return table


def _axes(shape, sizes):
    def dimension(value):
        return "DS.One{}" if value == 1 else f"DS.Size{{{sizes[value]}n}}"
    axes = "DS.NoAxes{}"
    for width, stride in reversed(_tail_axes(shape)):
        axes = f"DS.Axis{{{dimension(width)}, {dimension(stride)}, {axes}}}"
    return axes


def _source_ops(source, sizes):
    """Serialize source operations independently of the reifier for host IR."""
    for i, step in enumerate(source.steps):
        args, shapes = [], []
        for r in step.operands:
            shape = source.steps[r.slot].shape if r.local else source.inputs[r.slot].shape
            ref = f"DS.Var{{{i - 1 - r.slot}n}}" if r.local else f"DS.Arg{{{r.slot}n}}"
            if step.op in ("+", "*", "-", "relu"):
                rank = "Matrix" if len(shape) == 2 else "Vector"
                ref = f"DS.{rank}{{{ref}}}"
            args.append(ref)
            shapes.append(shape)
        if step.op == "@":
            if any(len(shape) != 2 for shape in shapes) or shapes[0][1] not in sizes:
                raise prove.Unsupported("the IR lacks the source matrix contraction extent")
            args.insert(0, f"{sizes[shapes[0][1]]}n")
        elif step.op in ("sum0", "sum1"):
            extent = shapes[0][int(step.op[-1])]
            if extent not in sizes:
                raise prove.Unsupported("the IR lacks the source reduction extent")
            args.insert(0, f"{sizes[extent]}n")
        elif step.op == "flatten":
            args.append(_axes(shapes[0], sizes))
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
        if step.op == "flatten":
            tail = "Unit{}"
            for _ in _tail_axes(_operand_shape(source, step.operands[0])):
                tail = f"({{==}}, {tail})"
            op = f"({{==}}, ({{==}}, {tail}))"
        witness = f"({op}, {witness})"
    return [f"def result_shapes() -> DSHP.Well(~dims, ~sizes, python_block(), {shapes}):", "  " + witness, ""]


def _flatten_bounds(shape):
    flat_width = prod(shape[1:])
    first = True
    bounds = ["h0"]
    for width, stride in _tail_axes(shape):
        if width == 1:
            bounds.append("{==}")
            continue
        quotient = "v1" if stride == 1 else f"Nat.div(v1,{stride}n)"
        if not first:
            proof = f"FB.mod_bound({quotient}, {width - 1}n)"
        elif stride == 1:
            proof = "h1"
        else:
            proof = f"FB.div_bound(v1, {flat_width - 1}n, {stride - 1}n, {width - 1}n, h1, {{==}})"
        bounds.append(proof)
        first = False
    proof = "Unit{}"
    for bound in reversed(bounds):
        proof = f"({bound}, {proof})"
    return proof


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
        index_params = [p for p in _model_params(source) if p[0] in ("ix", "io")]
        index_op = "index_op" if _has_flatten(source) else "io"
        signature = _signature(index_params, params)
        if step.op == "@":
            proof = "(Unit{}, +k => +hk => ((h0,(hk,Unit{})),(hk,(h1,Unit{}))))"
        elif step.op == "sum0":
            proof = "(Unit{}, +k => +hk => (hk,(h0,Unit{})))"
        elif step.op == "sum1":
            proof = "(Unit{}, +k => +hk => (h0,(hk,Unit{})))"
        elif step.op == "flatten":
            proof = _flatten_bounds(_operand_shape(source, step.operands[0]))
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
                  f"    DB.Safe(~dims, ~locals{i}, ~ix, ~{index_op}, ~sizes, body{i}(), {_list(coords)}):",
                  "  " + proof, ""]
    return lines


def kernel_claim(source, spec, bodies, sizes):
    sizes = _shape_sizes(source, sizes)
    concrete = _list(f"{v - 1}n" for v in sorted(sizes, key=sizes.get))
    inputs = _list(_shape(inp.shape) for inp in spec.inputs)
    return "\n".join(["import Base", "import ./DenseSyntax.bend as DS", "import ./DenseShape.bend as DSHP",
                      "import ./DenseInstruction.bend as DI", "",
                      # Size interpretations in candidate proofs have to be positive even at unused IDs.
                      "def sizes(k: Nat) -> Nat:", f"  1n+DSHP.get({concrete}, k)", "",
                      "def dims(k: Nat) -> +List<Nat>:", f"  DSHP.at_shape({inputs}, k)", "",
                      *_block(source, sizes), *_checked_shapes(source)])


def flat_claim(source, spec, bodies, sizes):
    from . import flatten_layout

    return "\n".join(["import Base", "import ./Kernel.bend as K", "import ./DenseSyntax.bend as DS",
                      "import ./Dense.bend as D", "import ./DenseBounds.bend as DB",
                      "import ./FlattenBounds.bend as FB", "import ./NativeLayout.bend as NL",
                      "import ./DenseShape.bend as DSHP", "import ./SHAPES.bend as H", "",
                      "def sizes(k: Nat) -> Nat:", "  H.sizes(k)", "",
                      "def dims(k: Nat) -> +List<Nat>:", "  H.dims(k)", "",
                      *(_index_definition(source, "FB.index_op")),
                      "def python_block() -> DS.Block:", "  H.python_block()", "",
                      "def compiled() -> K.Defs:", "  D.compile(python_block())", "",
                      *_materialized(bodies), *_bounded_reads(source), *flatten_layout.proofs(source), *source_theorem(source)])


def declarations(source, spec, bodies, sizes):
    if isinstance(source, Normalized):
        from . import dense_unit
        sizes = dict(sizes)
        program, _ = raw_source(source, spec, sizes)
        sizes = _shape_sizes(program, sizes)
        return [*_index_definition(program, "S.index_op"), *_block(program, sizes),
                "def unit_id() -> Nat:", f"  {sizes.get(1, len(sizes))}n", "",
                "def same_source() -> {python_block() == S.python_block() : DS.Block}:", "  {==}", "",
                "def sizes(k: Nat) -> Nat:", "  S.sizes(k)", "",
                *_materialized(bodies, certify=False),
                "def compiled() -> K.Defs:", f"  defs{len(bodies)-1}()", "",
                *dense_unit.bridge(program, sizes)]
    return [*_index_definition(source, "S.index_op"), *_block(source, _shape_sizes(source, sizes)),
            "def same_source() -> {python_block() == S.python_block() : DS.Block}:", "  {==}", "",
            "def sizes(k: Nat) -> Nat:", "  S.sizes(k)", "",
            "def compiled() -> K.Defs:", "  D.compile(python_block())", "", *_materialized(bodies)]


# The pair's ordinary proof abstracts over size IDs. Instantiate that proof
# at the certificate's concrete table so the source sum uses the Python extent.
def _has_flatten(source):
    return any(s.op == "flatten" for s in source.steps)


def _index_definition(source, target):
    return (["def index_op(code: Nat, a: Nat, b: Nat) -> Nat:", f"  {target}(code,a,b)", ""]
            if _has_flatten(source) else [])


def _model_params(source):
    return [p for p in prove.PRE if p[0] != "n" and (p[0] != "io" or not _has_flatten(source))]


def _arguments(params):
    return ", ".join("~" + a for a, _ in params)


def _model(source, prefix=""):
    return ", ".join("~" + (prefix + "sizes" if a == "n" else
                            prefix + "index_op" if a == "io" and _has_flatten(source) else a)
                     for a, _ in prove.PRE)


def _coords(shape):
    variables = [f"v{i}" for i in range(len(shape))]
    coords = [(v, "Nat") for v in variables] + [
        (f"h{i}", f"{{Nat.is_lt({v},{extent}n) == True{{}} : Bool}}")
        for i, (v, extent) in enumerate(zip(variables, shape))]
    return variables, coords


def source_theorem(source, hyps=(), candidate=None):
    unit = isinstance(source, Normalized)
    program = source.program if unit else source
    variables, coords = _coords(program.shape)
    at = _list(variables)
    params = _model_params(program)
    model = _model(program)
    if candidate is None:
        # Keep the generic theorem's arguments syntactically identical here.
        # Otherwise Bend can unfold the entire concrete network during conversion.
        value = f"K.value({model}, D.compile(python_block()), 0n, {at})"
        meaning = f"D.meaning({model}, python_block(), 0n, {at})"
        return [f"def source_result({_signature(params, coords)}) -> {{{value} == {meaning} : R}}:",
                f"  D.compile_sound({model}, python_block(), 0n, {at})", ""]

    # Abstract over reduction lengths while checking the assembled proof.
    # A numeric specialization appears only in the public law below.
    generic = prove.PRE_ARGS
    algebra = []
    meaning = f"D.meaning({generic}, python_block(), 0n, {at})"
    value = f"K.value({generic}, compiled(), 0n, {at})"
    sound = f"D.compile_sound({generic}, python_block(), 0n, {at})"
    if unit:
        algebra = [("unit_size", "{n(unit_id()) == 1n : Nat}"),
                   *(p for p in prove.AXIOMS if p[0] in ("add_comm", "add_zero"))]
        bounded = ", ".join(x for x, _ in coords)
        normalized = f"normalized_sound({generic}, ~unit_size, ~add_comm, ~add_zero, {bounded})"
        raw = f"K.value({generic}, S.compiled(), 0n, {at})"
        sound = f"Equal.trans(R, {value}, {raw}, {meaning}, {normalized}, {sound})"

    indices = ", ".join(variables)
    final = f"K.value({generic}, system(), {candidate}n, {at})"
    return [f"def lowering_sound({_signature(prove.PRE + algebra, coords)}) -> {{{value} == {meaning} : R}}:",
            "  " + sound, "",
            f"def CandidateEqualsSource({_signature(prove.PRE, coords[:len(variables)])}) -> Type:",
            f"  {{{meaning} == {final} : R}}", "",
            "law source_result:", *(f"  for ~{a}: {ty}" for a, ty in params),
            *(f"  for ~{a}: {ty}" for a, ty in _specialized_hypotheses(program, hyps)),
            *(f"  for +{a}: {ty}" for a, ty in coords),
            f"  CandidateEqualsSource({model}, {indices})", ""]


def _specialized_hypotheses(source, hyps):
    for name, ty in hyps:
        ty = re.sub(r"\bn\(", "sizes(", ty)
        if _has_flatten(source):
            ty = re.sub(r"\bio\(", "index_op(", ty)
        yield name, ty


def compose(stated, source):
    unit = isinstance(source, Normalized)
    program = source.program if unit else source
    variables, coords = _coords(program.shape)
    indices = ", ".join(variables)
    bounded = ", ".join(a for a, _ in coords)
    hyps = _arguments(stated.hyps)
    model = prove.PRE_ARGS
    at = _list(variables)
    value = f"K.value({model}, C.system(), {stated.place['C']['ret']}n, {at})"
    compiled = f"K.value({model}, C.compiled(), 0n, {at})"
    meaning = f"D.meaning({model}, C.python_block(), 0n, {at})"
    algebra = ", ~unit_size, ~add_comm, ~add_zero" if unit else ""
    extra = [("unit_size", "{n(C.unit_id()) == 1n : Nat}")] if unit else []
    sound = f"C.lowering_sound({model}{algebra}, {bounded})"
    same = f"C.same0({model}, {hyps}, {indices})"
    signature = ", ".join([*(a for a, _ in _model_params(program) + stated.hyps), bounded])
    given = ", ~{==}" if unit else ""
    return (f"\ndef checked_source_candidate({_signature(prove.PRE + stated.hyps + extra, coords)}) -> "
            f"C.CandidateEqualsSource({model}, {indices}):\n"
            f"  Equal.trans(R, {meaning}, {compiled}, {value},\n"
            f"    Equal.sym(R, {compiled}, {meaning}, {sound}), {same})\n"
            f"\ndef C.source_result({signature}):\n"
            f"  checked_source_candidate({_model(program, 'C.')}, {hyps}{given}, {bounded})\n")
