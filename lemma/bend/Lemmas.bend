# Lemmas about sums over an abstract commutative ring.  Not trusted: every
# one of these is checked by Bend like any other proof.
import Base
import ./Prelude.bend as P

law zero_add:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for +x: R
  {add(zero, x) == x : R}

def zero_add(R, add, zero, comm, unit, x):
  Equal.trans(R, add(zero, x), add(x, zero), x, comm(zero, x), unit(x))

law mul_zero:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for +x: R
  {mul(x, zero) == zero : R}

def mul_zero(R, add, mul, neg, zero, assoc, unit, inv, dist, x):
  +a = mul(x, zero)
  %inv(a) : {a == _ : R}
  %unit(zero) : {a == add(mul(x, _), neg(a)) : R}
  %Equal.sym(R, mul(x, add(zero, zero)), add(a, a), dist(x, zero, zero)) : {a == add(_, neg(a)) : R}
  %Equal.sym(R, add(add(a, a), neg(a)), add(a, add(a, neg(a))), assoc(a, a, neg(a))) : {a == _ : R}
  %Equal.sym(R, add(a, neg(a)), zero, inv(a)) : {a == add(a, _) : R}
  Equal.sym(R, add(a, zero), a, unit(a))

law zero_mul:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for +x: R
  {mul(zero, x) == zero : R}

def zero_mul(R, add, mul, neg, zero, assoc, unit, inv, dist, comm, x):
  Equal.trans(R, mul(zero, x), mul(x, zero), zero, comm(zero, x),
    mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, x))

# Multiplying by an additive inverse commutes with taking the inverse.
law mul_neg:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, zero) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == zero : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for +x: R
  for +y: R
  {mul(x, neg(y)) == neg(mul(x, y)) : R}

def mul_neg(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, x, y):
  +xy = mul(x, y)
  +nxy = neg(xy)
  +xn = mul(x, neg(y))
  %add_zero(nxy) : {xn == _ : R}
  %add_comm(zero, nxy) : {xn == _ : R}
  %mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_zero, ~add_neg, ~distrib, x) : {xn == add(_, nxy) : R}
  %add_neg(y) : {xn == add(mul(x, _), nxy) : R}
  %Equal.sym(R, mul(x, add(y, neg(y))), add(xy, xn), distrib(x, y, neg(y))) : {xn == add(_, nxy) : R}
  %add_comm(xn, xy) : {xn == add(_, nxy) : R}
  %Equal.sym(R, add(add(xn, xy), nxy), add(xn, add(xy, nxy)), add_assoc(xn, xy, nxy)) : {xn == _ : R}
  %Equal.sym(R, add(xy, nxy), zero, add_neg(xy)) : {xn == add(xn, _) : R}
  %Equal.sym(R, add(xn, zero), xn, add_zero(xn)) : {xn == _ : R}
  {==}

# Move an initial accumulator outside a sum, by induction on its length.
law sum_init:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~f: @+i: Nat -> R
  for +m: Nat
  for +z: R
  {P.sum(~R, ~add, ~z, ~f, m) == add(P.sum(~R, ~add, ~zero, ~f, m), z) : R}

def sum_init(R, add, zero, assoc, comm, unit, f, m, z):
  match m:
    case 0n:
      Equal.sym(R, add(zero, z), z, zero_add(~R, ~add, ~zero, ~comm, ~unit, z))
    case 1n+p:
      +s = P.sum(~R, ~add, ~zero, ~f, p)
      +a = f(p)
      %Equal.sym(R, P.sum(~R, ~add, ~z, ~f, p), add(s, z), sum_init(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~f, p, z)) : {add(_, a) == add(add(s, a), z) : R}
      %Equal.sym(R, add(add(s, z), a), add(s, add(z, a)), assoc(s, z, a)) : {_ == add(add(s, a), z) : R}
      %comm(a, z) : {add(s, _) == add(add(s, a), z) : R}
      Equal.sym(R, add(add(s, a), z), add(s, add(a, z)), assoc(s, a, z))

law lt_zero:
  for +y: Nat
  {Nat.is_lt(y, 0n) == False{} : Bool}

def lt_zero(y):
  match y:
    case 0n:
      {==}
    case 1n+p:
      {==}

# The summand has value g(True{}) at one index, and g(False{}) = zero elsewhere.
law select_step:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +y: Nat
  for +p: Nat
  {add(P.sel(~R, Nat.is_lt(y, p), g(True{}), zero), g(Nat.is_eq(y, p))) == P.sel(~R, Nat.is_lt(y, 1n+p), g(True{}), zero) : R}

def select_step(R, add, zero, comm, unit, g, miss, y, p):
  match y p:
    case 0n 0n:
      zero_add(~R, ~add, ~zero, ~comm, ~unit, g(True{}))
    case 0n 1n+pp:
      %Equal.sym(R, g(False{}), zero, miss) : {add(g(True{}), _) == g(True{}) : R}
      unit(g(True{}))
    case 1n+yp 0n:
      %Equal.sym(Bool, Nat.is_lt(yp, 0n), False{}, lt_zero(yp)) : {add(zero, g(False{})) == P.sel(~R, _, g(True{}), zero) : R}
      %Equal.sym(R, g(False{}), zero, miss) : {add(zero, _) == zero : R}
      unit(zero)
    case 1n+yp 1n+pp:
      select_step(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, yp, pp)

law sum_select:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +m: Nat
  for +y: Nat
  {P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m) == P.sel(~R, Nat.is_lt(y, m), g(True{}), zero) : R}

def sum_select(R, add, zero, comm, unit, g, miss, m, y):
  match m:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(y, 0n), False{}, lt_zero(y)) : {zero == P.sel(~R, _, g(True{}), zero) : R}
      {==}
    case 1n+p:
      +s = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), p)
      +hit = P.sel(~R, Nat.is_lt(y, p), g(True{}), zero)
      %Equal.sym(R, s, hit, sum_select(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, p, y)) : {add(_, g(Nat.is_eq(y, p))) == P.sel(~R, Nat.is_lt(y, 1n+p), g(True{}), zero) : R}
      select_step(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, y, p)

law bounded_sum_select:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +m: Nat
  for +y: Nat
  for bound: {Nat.is_lt(y, m) == True{} : Bool}
  {P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m) == g(True{}) : R}

def bounded_sum_select(R, add, zero, comm, unit, g, miss, m, y, bound):
  +s = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m)
  %bound : {s == P.sel(~R, _, g(True{}), zero) : R}
  sum_select(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, m, y)

# A pointwise equality lifts through a fold with any combining operation.
law sum_cong:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~pointwise: @+i: Nat -> {f(i) == g(i) : R}
  for +n: Nat
  {P.sum(~R, ~combine, ~init, ~f, n) == P.sum(~R, ~combine, ~init, ~g, n) : R}

def sum_cong(R, combine, init, f, g, pointwise, n):
  match n:
    case 0n:
      {==}
    case 1n+p:
      +s = P.sum(~R, ~combine, ~init, ~f, p)
      %sum_cong(~R, ~combine, ~init, ~f, ~g, ~pointwise, p) : {combine(s, f(p)) == combine(_, g(p)) : R}
      Equal.cong(R, R, x => combine(s, x), f(p), g(p), pointwise(p))


law index_eq_comm:
  for +x: Nat
  for +y: Nat
  {Nat.is_eq(x, y) == Nat.is_eq(y, x) : Bool}

def index_eq_comm(x, y):
  match x y:
    case 0n 0n:
      {==}
    case 0n 1n+p:
      {==}
    case 1n+p 0n:
      {==}
    case 1n+p 1n+q:
      index_eq_comm(p, q)

law bounded_sum_select_rev:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +m: Nat
  for +y: Nat
  for bound: {Nat.is_lt(y, m) == True{} : Bool}
  {P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(j, y))), m) == g(True{}) : R}

def bounded_sum_select_rev(R, add, zero, comm, unit, g, miss, m, y, bound):
  +a = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(j, y))), m)
  +b = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m)
  ab = sum_cong(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(j, y))), ~(+j => g(Nat.is_eq(y, j))),
    ~(+j => Equal.cong(Bool, R, g, Nat.is_eq(j, y), Nat.is_eq(y, j), index_eq_comm(j, y))), m)
  Equal.trans(R, a, b, g(True{}), ab, bounded_sum_select(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, m, y, bound))
