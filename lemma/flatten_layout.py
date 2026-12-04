"""Prove that the actual flatten read uses the row-major digit at each axis."""
from math import prod


def proofs(source):
    lines = []
    for i, step in enumerate(source.steps):
        if step.op != "flatten":
            continue
        ref, = step.operands
        operand = source.steps[ref.slot] if ref.local else source.inputs[ref.slot]
        tail = operand.shape[1:]
        width = prod(tail)
        signature = (f"~ix: Nat -> Nat -> Nat -> Nat, +row: Nat, +col: Nat, "
                     f"+hc: {{Nat.is_lt(col,{width}n) == True{{}} : Bool}}")
        pos = f"K.indices(~ix,~index_op,~sizes,DB.read_positions(body{i}()),[row,col])"
        lines += [f"def flatten{i}_batch({signature}) -> {{K.get({pos},0n) == row : Nat}}:", "  {==}", ""]
        leading = True
        for axis, extent in enumerate(tail, 1):
            stride = prod(tail[axis:])
            digit = f"NL.coordinate(col,{extent}n,{stride}n)"
            if extent == 1:
                proof = f"NL.unit_axis(col,{stride}n)"
            elif stride == 1:
                # The IR elides division by one. The leading non-unit axis
                # can also elide the remainder when col is in bounds.
                eq = (f"Equal.cong(Nat,Nat,x => Nat.mod(x,{extent}n),col,Nat.div(col,1n),"
                      f"Equal.sym(Nat,Nat.div(col,1n),col,NL.div_one(col)))")
                if leading:
                    part = f"NL.unsplit(col,{extent-1}n,FB.lt_le(col,{extent-1}n,hc))"
                    proof = f"Equal.trans(Nat,col,Nat.mod(col,{extent}n),{digit},{part},{eq})"
                else:
                    proof = eq
            elif leading:
                q = f"Nat.div(col,{stride}n)"
                lt = f"FB.div_bound(col,{width-1}n,{stride-1}n,{extent-1}n,hc,{{==}})"
                proof = f"NL.unsplit({q},{extent-1}n,FB.lt_le({q},{extent-1}n,{lt}))"
            else:
                proof = "{==}"
            lines += [f"def flatten{i}_axis{axis}({signature}) ->",
                      f"    {{K.get({pos},{axis}n) == {digit} : Nat}}:", "  " + proof, ""]
            if extent != 1:
                leading = False
    return lines
