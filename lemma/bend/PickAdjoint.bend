# The adjoint of picking column y scatters the upstream scalar u into column y.
# The inner product of that row with any tangent h is u * h(y).
import Base
import ./Prelude.bend as P

law lt_zero:
  for +y: Nat
  {Nat.is_lt(y, 0n) == False{} : Bool}

def lt_zero(y):
  match y:
    case 0n: {==}
    case 1n+p: {==}

# Extend a prefix containing columns 0..p-1 by its last column p.
law extend:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~z: R
  for ~left: @x: R -> {add(z, x) == x : R}
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~absorb: @x: R -> {mul(z, x) == z : R}
  for ~h: @+i: Nat -> R
  for ~u: R
  for +y: Nat
  for +p: Nat
  {add(P.sel(~R, Nat.is_lt(y, p), mul(u, h(y)), z),
       mul(P.sel(~R, Nat.is_eq(y, p), u, z), h(p)))
    == P.sel(~R, Nat.is_lt(y, 1n+p), mul(u, h(y)), z) : R}

def extend(R, add, mul, z, left, right, absorb, h, u, y, p):
  match y p:
    case 0n 0n:
      left(mul(u, h(0n)))
    case 0n 1n+pp:
      %Equal.sym(R, mul(z, h(1n+pp)), z, absorb(h(1n+pp))) : {add(mul(u, h(0n)), _) == mul(u, h(0n)) : R}
      right(mul(u, h(0n)))
    case 1n+yp 0n:
      %Equal.sym(Bool, Nat.is_lt(yp, 0n), False{}, lt_zero(yp)) : {add(z, mul(z, h(0n))) == P.sel(~R, _, mul(u, h(1n+yp)), z) : R}
      %Equal.sym(R, mul(z, h(0n)), z, absorb(h(0n))) : {add(z, _) == z : R}
      right(z)
    case 1n+yp 1n+pp:
      extend(~R, ~add, ~mul, ~z, ~left, ~right, ~absorb, ~(+j => h(1n+j)), ~u, yp, pp)

law prefix:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~z: R
  for ~left: @x: R -> {add(z, x) == x : R}
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~absorb: @x: R -> {mul(z, x) == z : R}
  for ~h: @+i: Nat -> R
  for ~u: R
  for +y: Nat
  for +width: Nat
  {P.sum(~R, ~add, ~z, ~(+j => mul(P.sel(~R, Nat.is_eq(y, j), u, z), h(j))), width)
    == P.sel(~R, Nat.is_lt(y, width), mul(u, h(y)), z) : R}

def prefix(R, add, mul, z, left, right, absorb, h, u, y, width):
  match width:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(y, 0n), False{}, lt_zero(y)) : {z == P.sel(~R, _, mul(u, h(y)), z) : R}
      {==}
    case 1n+p:
      before = P.sum(~R, ~add, ~z, ~(+j => mul(P.sel(~R, Nat.is_eq(y, j), u, z), h(j))), p)
      selected = P.sel(~R, Nat.is_lt(y, p), mul(u, h(y)), z)
      %Equal.sym(R, before, selected, prefix(~R, ~add, ~mul, ~z, ~left, ~right, ~absorb, ~h, ~u, y, p)) : {add(_, mul(P.sel(~R, Nat.is_eq(y, p), u, z), h(p))) == P.sel(~R, Nat.is_lt(y, 1n+p), mul(u, h(y)), z) : R}
      extend(~R, ~add, ~mul, ~z, ~left, ~right, ~absorb, ~h, ~u, y, p)

law transpose:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~z: R
  for ~left: @x: R -> {add(z, x) == x : R}
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~absorb: @x: R -> {mul(z, x) == z : R}
  for ~h: @+i: Nat -> R
  for ~u: R
  for +y: Nat
  for +width: Nat
  for +bound: {Nat.is_lt(y, width) == True{} : Bool}
  {P.sum(~R, ~add, ~z, ~(+j => mul(P.sel(~R, Nat.is_eq(y, j), u, z), h(j))), width) == mul(u, h(y)) : R}

def transpose(R, add, mul, z, left, right, absorb, h, u, y, width, bound):
  %bound : {P.sum(~R, ~add, ~z, ~(+j => mul(P.sel(~R, Nat.is_eq(y, j), u, z), h(j))), width) == P.sel(~R, _, mul(u, h(y)), z) : R}
  prefix(~R, ~add, ~mul, ~z, ~left, ~right, ~absorb, ~h, ~u, y, width)

# Derive the left-zero multiplication used above from the library's ring laws.
law absorb:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~z: R
  for ~right: @x: R -> {add(x, z) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == z : R}
  for ~assoc: @x: R -> @y: R -> @v: R -> {add(add(x, y), v) == add(x, add(y, v)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~dist: @x: R -> @y: R -> @v: R -> {mul(x, add(y, v)) == add(mul(x,y), mul(x,v)) : R}
  for +x: R
  {mul(z, x) == z : R}

def absorb(R, add, mul, neg, z, right, inv, assoc, comm, dist, x):
  +p = mul(x, z)
  %Equal.sym(R, mul(z, x), p, comm(z, x)) : {_ == z : R}
  %inv(p) : {p == _ : R}
  %right(z) : {p == add(mul(x, _), neg(p)) : R}
  %Equal.sym(R, mul(x, add(z, z)), add(p, p), dist(x, z, z)) : {p == add(_, neg(p)) : R}
  %Equal.sym(R, add(add(p, p), neg(p)), add(p, add(p, neg(p))), assoc(p, p, neg(p))) : {p == _ : R}
  %Equal.sym(R, add(p, neg(p)), z, inv(p)) : {p == add(p, _) : R}
  Equal.sym(R, add(p, z), p, right(p))

law left_id:
  for ~R: Data
  for ~op: R -> R -> R
  for ~id: R
  for ~comm: @x: R -> @y: R -> {op(x, y) == op(y, x) : R}
  for ~right: @x: R -> {op(x, id) == x : R}
  for +x: R
  {op(id, x) == x : R}

def left_id(R, op, id, comm, right, x):
  %Equal.sym(R, op(id, x), op(x, id), comm(id, x)) : {_ == x : R}
  right(x)
