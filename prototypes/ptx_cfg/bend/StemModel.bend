# Real interpretation of the loop recognized in the actual PTX stores. A missing
# spatial tap has an identically true zero guard. P.sum is Lemma's reduction.
import Base
import ../../../lemma/bend/Prelude.bend as P

def sparse(~R: Data, ~add: R -> R -> R, ~z: R, ~w: Nat -> R, ~skip: Nat -> Bool, +n: Nat) -> R:
  match n:
    case 0n:
      z
    case 1n+p:
      +acc = sparse(~R, ~add, ~z, ~w, ~skip, p)
      P.sel(~R, skip(p), acc, add(w(p), acc))

law fold:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~z: R
  for ~one: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, z) == x : R}
  for ~neg: R -> R
  for ~assoc: @x: R -> @y: R -> @t: R -> {add(add(x, y), t) == add(x, add(y, t)) : R}
  for ~inv: @x: R -> {add(x, neg(x)) == z : R}
  for ~dist: @x: R -> @y: R -> @t: R -> {mul(x, add(y, t)) == add(mul(x, y), mul(x, t)) : R}
  for ~on: @x: R -> {mul(x, one) == x : R}
  for ~w: Nat -> R
  for ~skip: Nat -> Bool
  for +n: Nat
  {sparse(~R, ~add, ~z, ~w, ~skip, n) ==
   P.sum(~R, ~add, ~z, ~(i => mul(w(i), P.sel(~R, skip(i), z, one))), n) : R}
