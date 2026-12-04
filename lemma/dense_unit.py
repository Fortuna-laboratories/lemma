"""Generate the dense specialization's proof of singleton-axis normalization."""

from . import prove
from .python_claim import _coords, _signature

bridge_imports = ["import ./DenseUnit.bend as U", "import ./DenseInstruction.bend as DI"]


def bridge(source, sizes):
    """For any coordinates, normalized IR agrees with raw IR at clamped coordinates.

    This stronger invariant applies to earlier bindings even inside a reduction.
    At the output, bounds witnesses show that clamping has no effect.
    """
    from .dense_claim import _PARAMS, _ARGS

    params = _PARAMS + [p for p in prove.AXIOMS if p[0] in ("add_comm", "add_zero")]
    args = _ARGS + ", ~add_comm, ~add_zero"
    model = _ARGS + ", ~sizes"
    last = len(source.steps) - 1
    lines = []

    def value(slot, pos, raw):
        block = "S.compiled()" if raw else "compiled()"
        return f"K.value({model}, {block}, {last - slot}n, [{', '.join(pos)}])"

    def shape(ref):
        return source.steps[ref.slot].shape if ref.local else source.inputs[ref.slot].shape

    def operand(ref, pos):
        coords = ["0n" if dim == 1 else v for dim, v in zip(shape(ref), pos, strict=True)]
        if ref.local:
            norm = value(ref.slot, coords, False)
            raw = value(ref.slot, coords, True)
            eq = f"binding{ref.slot}({args}, {', '.join(coords)})"
        else:
            norm = raw = f"t({ref.slot}n, [{', '.join(coords)}])"
            eq = "{==}"
        return norm, raw, eq

    def binary(op, lhs, rhs):
        left, raw_left, left_eq = lhs
        right, raw_right, right_eq = rhs
        return (f"{op}({left},{right})", f"{op}({raw_left},{raw_right})",
                f"DI.cong2(~R,~{op}, {left},{right}, {raw_left},{raw_right}, {left_eq},{right_eq})")

    for i, step in enumerate(source.steps):
        coords = [f"v{j}" for j in range(len(step.shape))]
        clamped = ["0n" if dim == 1 else v for dim, v in zip(step.shape, coords)]
        norm, raw = value(i, coords, False), value(i, clamped, True)
        signature = _signature(params, [(v, "Nat") for v in coords])
        lines += [f"def binding{i}({signature}) ->", f"    {{{norm} == {raw} : R}}:"]
        if step.op == "@":
            left, right = step.operands
            extent = shape(left)[1]
            k = "0n" if extent == 1 else "k"
            f, g, equal = binary("mul", operand(left, [coords[0], k]), operand(right, [k, coords[1]]))
            if extent == 1:
                proof = (f"Equal.trans(R, {f}, {g}, add(c(0n),{g}), {equal}, "
                         f"U.zero_add(~R,~add,~(c(0n)),~add_comm,~add_zero,{g}))")
            else:
                proof = (f"K.sum_ext(~R,~add,~(c(0n)),~(c(0n)),~(+k => {f}),"
                         f"~(+k => {g}),~{{==}},~(+k => {equal}),sizes({sizes[extent]}n))")
        else:
            children = [operand(ref, coords[-len(shape(ref)):]) for ref in step.operands]
            if step.op in ("+", "*"):
                _, _, proof = binary({"+": "add", "*": "mul"}[step.op], *children)
            else:
                f, g, equal = children[0]
                unary = {"relu": "x => fn(4n,x)", "-": "neg"}[step.op]
                proof = f"Equal.cong(R,R,{unary},{f},{g},{equal})"
        lines += ["  " + proof, ""]

    coords = ["v0", "v1"]
    norm = value(last, coords, False)
    raw = value(last, coords, True)
    lines += [f"def normalized_sound({_signature(params, _coords(*source.shape))}) ->",
              f"    {{{norm} == {raw} : R}}:"]
    clamped = coords.copy()
    for j, (dim, h) in enumerate(zip(source.shape, ("hrow", "hcol"), strict=True)):
        if dim == 1:
            clamped[j] = "_"
            lines.append(f"  %U.below_one({coords[j]}, {h}) : {{{norm} == {value(last, clamped, True)} : R}}")
            clamped[j] = "0n"
    lines += [f"  binding{last}({args}, v0, v1)", ""]
    return lines
