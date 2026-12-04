"""State the connection between captured Python syntax and the flat tensor kernel."""
from __future__ import annotations

from . import prove


def backend(source):
    from . import dense_claim, python_claim
    from .python_frontend import DenseProgram

    return dense_claim if type(source) in (DenseProgram, dense_claim.Normalized) else python_claim


def validate(source, spec):
    from .python_frontend import SourceProgram

    if type(source) is not SourceProgram:
        raise prove.Unsupported("expected a captured Python tensor program")
    if tuple(spec.inputs) != source.inputs:
        raise prove.Unsupported("the IR input interface differs from the Python arguments")
    if len(spec.defs) != 1 or spec.outputs != ["ret"] or spec.defs[0].name != "ret":
        raise prove.Unsupported("the Python tensor frontend requires one definition returning ret")
    shape = spec.defs[0].shape
    if len(shape) != 2 or source.shape != shape:
        raise prove.Unsupported("the IR output shape differs from the Python matrix result")
    if any(inp.kind != "real" or inp.shape not in (shape, shape[1:]) for inp in spec.inputs):
        raise prove.Unsupported("the Python inputs must be matrices and matching row vectors")


KERNEL_ENTRY = "SOURCE.bend"
FLAT_ENTRY = "FLAT_SOURCE.bend"
VERDICT = "BendTT verified the Python lowering"
GLUE_IMPORTS = "import ./PythonBlock.bend as PB\n"
SOURCE_LIBRARIES = ("SourceKernel.bend", "PythonTensor.bend", "PythonBlock.bend")
FLAT_LIBRARIES = ("Prelude.bend", "Kernel.bend", "PythonKernelBridge.bend")
FLAT_IMPORTS = ["import ./PythonBlock.bend as PB", "import ./PythonKernelBridge.bend as PK",
                "import ./SOURCE.bend as S"]


def _block(source, spec):
    from .python_frontend import Argument, Binary, Local, Negative

    local_types = []

    def encode(expr):
        # The second term supplies the Typed premises for these leaves.
        if type(expr) is Argument and type(expr.slot) is int and 0 <= expr.slot < len(spec.inputs):
            kind = "Matrix" if len(spec.inputs[expr.slot].shape) == 2 else "Vector"
            return f"PB.{kind}{{{expr.slot}n}}", "{==}"
        if type(expr) is Local and type(expr.back) is int and 0 <= expr.back < len(local_types):
            return f"PB.Local{{{expr.back}n}}", local_types[-1 - expr.back]
        if type(expr) is Binary and expr.op in ("+", "*"):
            op = "Plus" if expr.op == "+" else "Times"
            left, left_type = encode(expr.left)
            right, right_type = encode(expr.right)
            return f"PB.{op}{{{left}, {right}}}", f"({left_type}, {right_type})"
        if type(expr) is Negative:
            child, child_type = encode(expr.value)
            return f"PB.Minus{{{child}}}", child_type
        raise prove.Unsupported("unknown Python tensor expression")

    bindings = []
    for rhs in source.bindings:
        value, value_type = encode(rhs)
        bindings.append(value)
        local_types.append(value_type)
    term, typed = encode(source.expr)
    block = f"PB.Return{{{term}}}"
    for rhs in reversed(bindings):
        block = f"PB.Bind{{{rhs}, {block}}}"
    return block, typed


def _coords(rows, cols):
    return [("v0", "Nat"), ("v1", "Nat"), ("hrow", f"{{Nat.is_lt(v0, {rows}n) == True{{}} : Bool}}"),
            ("hcol", f"{{Nat.is_lt(v1, {cols}n) == True{{}} : Bool}}")]


def _signature(params, coords):
    return ",\n    ".join([*(f"~{a}: {ty}" for a, ty in params), *(f"+{a}: {ty}" for a, ty in coords)])


def kernel_claim(source, spec, bodies, sizes):
    """SOURCE.bend is checked by the formalized kernel, using only the pointwise language."""
    spec_body, = bodies
    rows, cols = source.shape
    block, typed = _block(source, spec)
    model = [(a, ty) for a, ty in prove.PRE if a in ("R", "add", "mul", "neg", "t")]
    signature = _signature(model, _coords(rows, cols))
    model_args = ", ".join(f"~{a}" for a, _ in model)
    shapes = ", ".join("[" + ", ".join(f"{n}n" for n in inp.shape) + "]" for inp in spec.inputs)
    return "\n".join([
        "import Base", "import ./SourceKernel.bend as SK", "import ./PythonTensor.bend as PT",
        "import ./PythonBlock.bend as PB", "",
        "def python_block() -> PB.Block:",
        f"  {block}",
        "",
        "def locals_in_scope() -> {PB.scoped(python_block(), 0n) == True{} : Bool}:",
        "  {==}",
        "",
        "def python_expr() -> PT.Expr:",
        "  PB.expand(python_block())",
        "",
        "def dims(k: Nat) -> +List<Nat>:",
        f"  PT.input_shape([{shapes}], k)",
        "",
        f"def input_types() -> PT.Typed(~dims, python_expr(), {rows}n, {cols}n):",
        f"  {typed}",
        "",
        "# Check the extents of the host result against the Python expression's shape.",
        f"def result_shape() -> {{PT.shape(python_expr(), {rows}n, {cols}n) == [{rows}n, {cols}n] : +List<Nat>}}:",
        "  {==}",
        "",
        "def compiled() -> SK.Defs:",
        f"  PB.compile(python_block(), {rows}n, {cols}n)",
        "",
        "# Check the IR used by the executor against the result of the proved compiler.",
        "def materialized_body() -> SK.Exp:",
        "  " + spec_body.replace("K.", "SK."),
        "",
        "def materialization() -> {compiled() == SK.One{materialized_body()} : SK.Defs}:",
        "  {==}",
        "",
        "def reads_in_bounds(+row: Nat, +col: Nat,",
        f"                    +hr: {{Nat.is_lt(row, {rows}n) == True{{}} : Bool}},",
        f"                    +hc: {{Nat.is_lt(col, {cols}n) == True{{}} : Bool}}) ->",
        "    PT.Safe(~dims, materialized_body(), [row, col]):",
        f"  PT.safe(~dims, python_expr(), {rows}n, {cols}n, row, col, input_types(), hr, hc)",
        "",
        f"def source_result({signature}) ->",
        f"    {{SK.value({model_args}, compiled(), [v0, v1]) == "
        f"PB.meaning({model_args}, python_block(), v0, v1) : R}}:",
        f"  PB.compile_sound({model_args}, python_block(), {rows}n, {cols}n, v0, v1, hrow, hcol)", "",
    ])


def declarations(source, spec, bodies, sizes):
    """Embed the very same program checked in SOURCE.bend into the general flat kernel."""
    spec_body, = bodies
    block, _ = _block(source, spec)
    return ["def python_block() -> PB.Block:", f"  {block}", "",
            "def same_source() -> {python_block() == S.python_block() : PB.Block}:", "  {==}", "",
            "def compiled() -> K.Defs:", "  PK.embed(S.compiled())", "",
            f"def materialization() -> {{compiled() == K.Def{{{spec_body}, K.End{{}}}} : K.Defs}}:", "  {==}", ""]


def source_theorem(source, hyps=(), candidate=None):
    """Derive the Python meaning directly from the universal lowering theorem."""
    rows, cols = source.shape
    coord = _coords(rows, cols)
    decl = _signature(prove.PRE, coord)
    compiled = f"K.value({prove.PRE_ARGS}, compiled(), 0n, [v0, v1])"
    meaning = "PB.meaning(~R, ~add, ~mul, ~neg, ~t, python_block(), v0, v1)"
    output = "source_result" if candidate is None else "lowering_sound"
    proof = [f"def {output}({decl}) -> {{{compiled} == {meaning} : R}}:",
             f"  PK.compile_sound({prove.PRE_ARGS}, python_block(), {rows}n, {cols}n, v0, v1, hrow, hcol)", ""]
    if candidate is None:
        return proof

    value = f"K.value({prove.PRE_ARGS}, system(), {candidate}n, [v0, v1])"
    return [*proof, "law source_result:", *(f"  for ~{a}: {ty}" for a, ty in [*prove.PRE, *hyps]),
            *(f"  for +{a}: {ty}" for a, ty in coord), f"  {{{meaning} == {value} : R}}", ""]


def flat_claim(source, spec, bodies, sizes):
    return "\n".join(["import Base", "import ./Kernel.bend as K", *FLAT_IMPORTS, "",
                      *declarations(source, spec, bodies, sizes), *source_theorem(source)])


def extra_imports(source):
    return []


def raw_source(source, spec, sizes):
    return source, spec


def compose(stated, source):
    """Fill the source-to-candidate law after the ordinary flat proof has supplied C.same0."""
    params = [name for name, _ in prove.PRE + stated.hyps]
    signature = ", ".join([*params, "v0", "v1", "hrow", "hcol"])
    same = f"C.same0({', '.join('~' + a for a in params)}, v0, v1)"
    value = f"K.value({prove.PRE_ARGS}, C.system(), {stated.place['C']['ret']}n, [v0, v1])"
    compiled = f"K.value({prove.PRE_ARGS}, C.compiled(), 0n, [v0, v1])"
    meaning = "PB.meaning(~R, ~add, ~mul, ~neg, ~t, C.python_block(), v0, v1)"
    sound = f"C.lowering_sound({prove.PRE_ARGS}, v0, v1, hrow, hcol)"
    return (f"\ndef C.source_result({signature}):\n"
            f"  Equal.trans(R, {meaning}, {compiled}, {value},\n"
            f"    Equal.sym(R, {compiled}, {meaning}, {sound}), {same})\n")
