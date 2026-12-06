"""Generate the dense specialization's proof of singleton-axis normalization."""

from . import prove
from .python_claim import _signature

bridge_imports = ["import ./DenseUnit.bend as U", "import ./DenseInstruction.bend as DI"]


def bridge(source, sizes):
    """For any coordinates, normalized IR agrees with raw IR at clamped coordinates.

    This stronger invariant applies to earlier bindings even inside a reduction.
    At the output, bounds witnesses show that clamping has no effect.
    """
    from .dense_claim import _coords, _tail_axes

    # Keep sizes abstract here: reducing an entire concrete model while checking
    # a local equation would unroll every earlier dot product.
    params = [*prove.PRE, ("unit_size", "{n(unit_id()) == 1n : Nat}"),
              *(p for p in prove.AXIOMS if p[0] in ("add_comm", "add_zero"))]
    model = prove.PRE_ARGS
    args = model + ", ~unit_size, ~add_comm, ~add_zero"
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

    def raw_read(ref, pos):
        if ref.local:
            return value(ref.slot, pos, True)
        return f"t({ref.slot}n, [{', '.join(pos)}])"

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
        if step.op in ("@", "sum0", "sum1"):
            left = step.operands[0]
            axis = 0 if step.op == "sum0" else 1
            extent = shape(left)[axis]
            k = "0n" if extent == 1 else "k"
            if step.op == "@":
                right = step.operands[1]
                f, g, equal = binary("mul", operand(left, [coords[0], k]), operand(right, [k, coords[1]]))
            else:
                position = [k, coords[0]] if axis == 0 else [coords[0], k]
                f, g, equal = operand(left, position)
            if extent == 1:
                if step.op == "@":
                    lhs = raw_read(left, [clamped[0], "k"])
                    rhs = raw_read(right, ["k", clamped[1]])
                    term = f"mul({lhs}, {rhs})"
                else:
                    pos = ["k", clamped[0]] if axis == 0 else [clamped[0], "k"]
                    term = raw_read(left, pos)
                proof = (f"Equal.trans(R, {f}, {g}, {raw}, {equal}, "
                         f"U.sum_once(~R,~add,~(c(0n)),~(+k => {term}),"
                         f"~add_comm,~add_zero,n(unit_id()),unit_size))")
            else:
                proof = (f"K.sum_ext(~R,~add,~(c(0n)),~(c(0n)),~(+k => {f}),"
                         f"~(+k => {g}),~{{==}},~(+k => {equal}),n({sizes[extent]}n))")
        elif step.op == "flatten":
            source_ref = step.operands[0]
            pos = [coords[0]]
            first = True
            for width, stride in _tail_axes(shape(source_ref)):
                if width == 1:
                    pos.append("0n")
                    continue
                q = coords[1] if stride == 1 else f"io(0n,{coords[1]},n({sizes[stride]}n))"
                pos.append(q if first else f"io(1n,{q},n({sizes[width]}n))")
                first = False
            _, _, proof = operand(source_ref, pos)
        else:
            children = [operand(ref, coords[-len(shape(ref)):]) for ref in step.operands]
            if step.op in ("+", "*"):
                _, _, proof = binary({"+": "add", "*": "mul"}[step.op], *children)
            else:
                f, g, equal = children[0]
                unary = {"relu": "x => fn(4n,x)", "-": "neg"}[step.op]
                proof = f"Equal.cong(R,R,{unary},{f},{g},{equal})"
        lines += ["  " + proof, ""]

    coords, constraints = _coords(source.shape)
    norm = value(last, coords, False)
    raw = value(last, coords, True)
    lines += [f"def normalized_sound({_signature(params, constraints)}) ->",
              f"    {{{norm} == {raw} : R}}:"]
    clamped = coords.copy()
    for j, dim in enumerate(source.shape):
        h = f"h{j}"
        if dim == 1:
            clamped[j] = "_"
            lines.append(f"  %U.below_one({coords[j]}, {h}) : {{{norm} == {value(last, clamped, True)} : R}}")
            clamped[j] = "0n"
    lines += [f"  binding{last}({args}, {', '.join(coords)})", ""]
    return lines
