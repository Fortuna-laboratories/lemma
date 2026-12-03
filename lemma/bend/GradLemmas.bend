# Lemmas the gradient derivations use (`lemma/gradproof.py`). Not trusted:
# every one of these is checked by Bend like any other proof.
#
# They say that multiplying by a scalar and selecting on a condition pass
# through a sum, and that a sum of one-hot terms picks one term out. With
# `sum_swap` and `sum_add` from Lemmas.bend this is all that turning a
# forward derivative into a reverse one needs.
import Base
import ./Prelude.bend as P
import ./Lemmas.bend as Lem

# A scalar times a sum that starts at z0: the scaled start, plus the sum of the scaled terms.
law scal_sum_init:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @v: R -> {add(add(x, y), v) == add(x, add(y, v)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~dist: @x: R -> @y: R -> @v: R -> {mul(x, add(y, v)) == add(mul(x, y), mul(x, v)) : R}
  for ~s: R
  for ~z0: R
  for ~f: @+i: Nat -> R
  for +n: Nat
  {mul(s, P.sum(~R, ~add, ~z0, ~f, n)) == add(mul(s, z0), P.sum(~R, ~add, ~zero, ~(+k => mul(s, f(k))), n)) : R}

def scal_sum_init(R, add, mul, zero, assoc, unit, dist, s, z0, f, n):
  match n:
    case 0n:
      Equal.sym(R, add(mul(s, z0), zero), mul(s, z0), unit(mul(s, z0)))
    case 1n+p:
      +whole = P.sum(~R, ~add, ~z0, ~f, p)
      +scaled = P.sum(~R, ~add, ~zero, ~(+k => mul(s, f(k))), p)
      +last = mul(s, f(p))
      Equal.trans(R, mul(s, add(whole, f(p))), add(mul(s, whole), last), add(mul(s, z0), add(scaled, last)),
        dist(s, whole, f(p)),
        Equal.trans(R, add(mul(s, whole), last), add(add(mul(s, z0), scaled), last), add(mul(s, z0), add(scaled, last)),
          Equal.cong(R, R, x => add(x, last), mul(s, whole), add(mul(s, z0), scaled),
            scal_sum_init(~R, ~add, ~mul, ~zero, ~assoc, ~unit, ~dist, ~s, ~z0, ~f, p)),
          assoc(mul(s, z0), scaled, last)))

# A scalar times a sum from zero is the sum of the scaled terms.
law scal_sum:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @v: R -> {add(add(x, y), v) == add(x, add(y, v)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @v: R -> {mul(x, add(y, v)) == add(mul(x, y), mul(x, v)) : R}
  for ~s: R
  for ~f: @+i: Nat -> R
  for +n: Nat
  {mul(s, P.sum(~R, ~add, ~zero, ~f, n)) == P.sum(~R, ~add, ~zero, ~(+k => mul(s, f(k))), n) : R}

def scal_sum(R, add, mul, neg, zero, assoc, unit, inv, dist, s, f, n):
  match n:
    case 0n:
      Lem.mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, s)
    case 1n+p:
      +whole = P.sum(~R, ~add, ~zero, ~f, p)
      +scaled = P.sum(~R, ~add, ~zero, ~(+k => mul(s, f(k))), p)
      +last = mul(s, f(p))
      Equal.trans(R, mul(s, add(whole, f(p))), add(mul(s, whole), last), add(scaled, last),
        dist(s, whole, f(p)),
        Equal.cong(R, R, x => add(x, last), mul(s, whole), scaled,
          scal_sum(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~s, ~f, p)))

# The same with the scalar on the right.
law sum_scal:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @v: R -> {add(add(x, y), v) == add(x, add(y, v)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @v: R -> {mul(x, add(y, v)) == add(mul(x, y), mul(x, v)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~s: R
  for ~f: @+i: Nat -> R
  for +n: Nat
  {mul(P.sum(~R, ~add, ~zero, ~f, n), s) == P.sum(~R, ~add, ~zero, ~(+k => mul(f(k), s)), n) : R}

def sum_scal(R, add, mul, neg, zero, assoc, unit, inv, dist, comm, s, f, n):
  +whole = P.sum(~R, ~add, ~zero, ~f, n)
  +left = P.sum(~R, ~add, ~zero, ~(+k => mul(s, f(k))), n)
  +right = P.sum(~R, ~add, ~zero, ~(+k => mul(f(k), s)), n)
  Equal.trans(R, mul(whole, s), mul(s, whole), right,
    comm(whole, s),
    Equal.trans(R, mul(s, whole), left, right,
      scal_sum(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~s, ~f, n),
      Lem.sum_cong(~R, ~add, ~zero, ~(+k => mul(s, f(k))), ~(+k => mul(f(k), s)), ~(+k => comm(s, f(k))), n)))

# A scalar times a choice: the scalar goes to the branch that is taken.
law sel_split:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @v: R -> {add(add(x, y), v) == add(x, add(y, v)) : R}
  for ~acomm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @v: R -> {mul(x, add(y, v)) == add(mul(x, y), mul(x, v)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for +s: R
  for +x: R
  for +y: R
  for +b: Bool
  {mul(s, P.sel(~R, b, x, y)) == add(mul(P.sel(~R, b, s, zero), x), mul(P.sel(~R, b, zero, s), y)) : R}

def sel_split(R, add, mul, neg, zero, assoc, acomm, unit, inv, dist, comm, s, x, y, b):
  match b:
    case True{}:
      %Equal.sym(R, mul(zero, y), zero, Lem.zero_mul(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~comm, y)) : {mul(s, x) == add(mul(s, x), _) : R}
      Equal.sym(R, add(mul(s, x), zero), mul(s, x), unit(mul(s, x)))
    case False{}:
      %Equal.sym(R, mul(zero, x), zero, Lem.zero_mul(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~comm, x)) : {mul(s, y) == add(_, mul(s, y)) : R}
      Equal.sym(R, add(zero, mul(s, y)), mul(s, y), Lem.zero_add(~R, ~add, ~zero, ~acomm, ~unit, mul(s, y)))

# A choice between a value and zero, times a factor: the factor goes inside.
law sel_mul:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @v: R -> {add(add(x, y), v) == add(x, add(y, v)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @v: R -> {mul(x, add(y, v)) == add(mul(x, y), mul(x, v)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for +x: R
  for +y: R
  for +b: Bool
  {mul(P.sel(~R, b, x, zero), y) == P.sel(~R, b, mul(x, y), zero) : R}

def sel_mul(R, add, mul, neg, zero, assoc, unit, inv, dist, comm, x, y, b):
  match b:
    case True{}:
      {==}
    case False{}:
      Lem.zero_mul(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~comm, y)

# Extend a sum of one-hot terms over columns 0..p-1 by column p.
law pick_step:
  for ~R: Data
  for ~add: R -> R -> R
  for ~z: R
  for ~left: @x: R -> {add(z, x) == x : R}
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~f: @+i: Nat -> R
  for +y: Nat
  for +p: Nat
  {add(P.sel(~R, Nat.is_lt(y, p), f(y), z), P.sel(~R, Nat.is_eq(y, p), f(p), z)) == P.sel(~R, Nat.is_lt(y, 1n+p), f(y), z) : R}

def pick_step(R, add, z, left, right, f, y, p):
  match y p:
    case 0n 0n:
      left(f(0n))
    case 0n 1n+pp:
      right(f(0n))
    case 1n+yp 0n:
      %Equal.sym(Bool, Nat.is_lt(yp, 0n), False{}, Lem.lt_zero(yp)) : {add(z, z) == P.sel(~R, _, f(1n+yp), z) : R}
      right(z)
    case 1n+yp 1n+pp:
      pick_step(~R, ~add, ~z, ~left, ~right, ~(+j => f(1n+j)), yp, pp)

law pick_prefix:
  for ~R: Data
  for ~add: R -> R -> R
  for ~z: R
  for ~left: @x: R -> {add(z, x) == x : R}
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~f: @+i: Nat -> R
  for +y: Nat
  for +width: Nat
  {P.sum(~R, ~add, ~z, ~(+j => P.sel(~R, Nat.is_eq(y, j), f(j), z)), width) == P.sel(~R, Nat.is_lt(y, width), f(y), z) : R}

def pick_prefix(R, add, z, left, right, f, y, width):
  match width:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(y, 0n), False{}, Lem.lt_zero(y)) : {z == P.sel(~R, _, f(y), z) : R}
      {==}
    case 1n+p:
      +before = P.sum(~R, ~add, ~z, ~(+j => P.sel(~R, Nat.is_eq(y, j), f(j), z)), p)
      +selected = P.sel(~R, Nat.is_lt(y, p), f(y), z)
      %Equal.sym(R, before, selected, pick_prefix(~R, ~add, ~z, ~left, ~right, ~f, y, p)) : {add(_, P.sel(~R, Nat.is_eq(y, p), f(p), z)) == P.sel(~R, Nat.is_lt(y, 1n+p), f(y), z) : R}
      pick_step(~R, ~add, ~z, ~left, ~right, ~f, y, p)

# A sum of terms that are zero except where the index is y is the term at y,
# when y is inside the range.
law sum_pick:
  for ~R: Data
  for ~add: R -> R -> R
  for ~z: R
  for ~left: @x: R -> {add(z, x) == x : R}
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~f: @+i: Nat -> R
  for +y: Nat
  for +width: Nat
  for +bound: {Nat.is_lt(y, width) == True{} : Bool}
  {P.sum(~R, ~add, ~z, ~(+j => P.sel(~R, Nat.is_eq(y, j), f(j), z)), width) == f(y) : R}

def sum_pick(R, add, z, left, right, f, y, width, bound):
  %bound : {P.sum(~R, ~add, ~z, ~(+j => P.sel(~R, Nat.is_eq(y, j), f(j), z)), width) == P.sel(~R, _, f(y), z) : R}
  pick_prefix(~R, ~add, ~z, ~left, ~right, ~f, y, width)

# Index zero is inside every size that is a successor.
law zero_lt:
  for ~m: Nat
  for ~p: Nat
  for ~succ: {m == 1n+p : Nat}
  {Nat.is_lt(0n, m) == True{} : Bool}

def zero_lt(m, p, succ):
  %Equal.sym(Nat, m, 1n+p, succ) : {Nat.is_lt(0n, _) == True{} : Bool}
  {==}
