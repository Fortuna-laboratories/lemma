import Base
import ../../../lemma/bend/Prelude.bend as P
import ../../../lemma/bend/Lemmas.bend as Lem
import ./StemModel.bend as S

def step(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~z: R, ~one: R,
         ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
         ~unit: @x: R -> {add(x, z) == x : R},
         ~off: @x: R -> {mul(x, z) == z : R}, ~on: @x: R -> {mul(x, one) == x : R},
         +x: R, +a: R, b: Bool) ->
         {P.sel(~R, b, a, add(x, a)) == add(a, mul(x, P.sel(~R, b, z, one))) : R}:
  match b:
    case True{}:
      Equal.sym(R, add(a, mul(x, z)), a,
        Equal.trans(R, add(a, mul(x, z)), add(a, z), a,
          Equal.cong(R, R, u => add(a, u), mul(x, z), z, off(x)), unit(a)))
    case False{}:
      Equal.trans(R, add(x, a), add(a, x), add(a, mul(x, one)), comm(x, a),
        Equal.cong(R, R, u => add(a, u), x, mul(x, one), Equal.sym(R, mul(x, one), x, on(x))))

def S.fold(R, add, mul, z, one, comm, unit, neg, assoc, inv, dist, on, w, skip, n):
  match n:
    case 0n:
      {==}
    case 1n+p:
      +a = S.sparse(~R, ~add, ~z, ~w, ~skip, p)
      +d = P.sum(~R, ~add, ~z, ~(i => mul(w(i), P.sel(~R, skip(i), z, one))), p)
      +v = mul(w(p), P.sel(~R, skip(p), z, one))
      Equal.trans(R, P.sel(~R, skip(p), a, add(w(p), a)), add(a, v), add(d, v),
        step(~R, ~add, ~mul, ~z, ~one, ~comm, ~unit, ~(x => Lem.mul_zero(~R, ~add, ~mul, ~neg, ~z, ~assoc, ~unit, ~inv, ~dist, x)), ~on, w(p), a, skip(p)),
        Equal.cong(R, R, u => add(u, v), a, d, S.fold(~R, ~add, ~mul, ~z, ~one, ~comm, ~unit, ~neg, ~assoc, ~inv, ~dist, ~on, ~w, ~skip, p)))
