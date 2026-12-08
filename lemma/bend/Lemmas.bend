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

# The additive inverse of an additive inverse: x = 1 - (1 - x) needs it.
law neg_neg:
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
  {neg(neg(x)) == x : R}

def neg_neg(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, x):
  +nx = neg(x)
  +nnx = neg(nx)
  %add_zero(x) : {nnx == _ : R}
  %add_neg(nx) : {nnx == add(x, _) : R}
  %add_assoc(x, nx, nnx) : {nnx == _ : R}
  %Equal.sym(R, add(x, nx), zero, add_neg(x)) : {nnx == add(_, nnx) : R}
  %add_comm(nnx, zero) : {nnx == _ : R}
  %Equal.sym(R, add(nnx, zero), nnx, add_zero(nnx)) : {nnx == _ : R}
  {==}

# A sum plus the sum of the inverses of its terms is zero.
law add_negs:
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
  {add(add(x, y), add(neg(x), neg(y))) == zero : R}

def add_negs(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, x, y):
  +nx = neg(x)
  +ny = neg(y)
  +t = add(nx, ny)
  %Equal.sym(R, add(add(x, y), t), add(x, add(y, t)), add_assoc(x, y, t)) : {_ == zero : R}
  %add_comm(ny, nx) : {add(x, add(y, _)) == zero : R}
  %add_assoc(y, ny, nx) : {add(x, _) == zero : R}
  %Equal.sym(R, add(y, ny), zero, add_neg(y)) : {add(x, add(_, nx)) == zero : R}
  %add_comm(nx, zero) : {add(x, _) == zero : R}
  %Equal.sym(R, add(nx, zero), nx, add_zero(nx)) : {add(x, _) == zero : R}
  add_neg(x)

# The additive inverse of a sum is the sum of the inverses: (1 - c) * (b - a) expands with it.
# With t = -x + -y, s + t = 0 (`add_negs`), so -s = -s + (s + t) = (-s + s) + t = t.
law neg_add:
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
  {neg(add(x, y)) == add(neg(x), neg(y)) : R}

def neg_add(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, x, y):
  +s = add(x, y)
  +ns = neg(s)
  +t = add(neg(x), neg(y))
  +st = add_negs(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~distrib, x, y)
  %add_zero(t) : {ns == _ : R}
  %add_comm(zero, t) : {ns == _ : R}
  %add_neg(s) : {ns == add(_, t) : R}
  %add_comm(ns, s) : {ns == add(_, t) : R}
  %Equal.sym(R, add(add(ns, s), t), add(ns, add(s, t)), add_assoc(ns, s, t)) : {ns == _ : R}
  %Equal.sym(R, add(s, t), zero, st) : {ns == add(ns, _) : R}
  %Equal.sym(R, add(ns, zero), ns, add_zero(ns)) : {ns == _ : R}
  {==}

# Distribute a minus sign using multiplication by negative one.
def times_negative_one(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~zero: R, ~one: R,
    ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
    ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
    ~unit: @x: R -> {add(x, zero) == x : R}, ~inv: @x: R -> {add(x, neg(x)) == zero : R},
    ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R},
    ~mc: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}, ~mu: @x: R -> {mul(x, one) == x : R},
    +x: R) -> {mul(neg(one), x) == neg(x) : R}:
  Equal.trans(R, mul(neg(one), x), mul(x, neg(one)), neg(x), mc(neg(one), x),
    Equal.trans(R, mul(x, neg(one)), neg(mul(x, one)), neg(x),
      mul_neg(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~comm, ~unit, ~inv, ~dist, x, one),
      Equal.cong(R, R, u => neg(u), mul(x, one), x, mu(x))))

def neg_sum(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~zero: R, ~one: R,
    ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
    ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
    ~unit: @x: R -> {add(x, zero) == x : R}, ~inv: @x: R -> {add(x, neg(x)) == zero : R},
    ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R},
    ~mc: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}, ~mu: @x: R -> {mul(x, one) == x : R},
    +a: R, +b: R) -> {neg(add(a, b)) == add(neg(a), neg(b)) : R}:
  %times_negative_one(~R, ~add, ~mul, ~neg, ~zero, ~one, ~assoc, ~comm, ~unit, ~inv, ~dist, ~mc, ~mu, add(a, b)) : {_ == add(neg(a), neg(b)) : R}
  %times_negative_one(~R, ~add, ~mul, ~neg, ~zero, ~one, ~assoc, ~comm, ~unit, ~inv, ~dist, ~mc, ~mu, a) : {mul(neg(one), add(a, b)) == add(_, neg(b)) : R}
  %times_negative_one(~R, ~add, ~mul, ~neg, ~zero, ~one, ~assoc, ~comm, ~unit, ~inv, ~dist, ~mc, ~mu, b) : {mul(neg(one), add(a, b)) == add(mul(neg(one), a), _) : R}
  dist(neg(one), a, b)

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

# A fold depends only on its start value and its terms.
law sum_ext:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~a: R
  for ~b: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~init: {a == b : R}
  for ~body: @+i: Nat -> {f(i) == g(i) : R}
  for +n: Nat
  {P.sum(~R, ~combine, ~a, ~f, n) == P.sum(~R, ~combine, ~b, ~g, n) : R}

def sum_ext(R, combine, a, b, f, g, init, body, n):
  match n:
    case 0n: init
    case 1n+p:
      +s = P.sum(~R, ~combine, ~a, ~f, p)
      +u = P.sum(~R, ~combine, ~b, ~g, p)
      Equal.trans(R, combine(s, f(p)), combine(u, f(p)), combine(u, g(p)),
        Equal.cong(R, R, x => combine(x, f(p)), s, u, sum_ext(~R, ~combine, ~a, ~b, ~f, ~g, ~init, ~body, p)),
        Equal.cong(R, R, x => combine(u, x), f(p), g(p), body(p)))

# Natural-number addition commutes. Base defines it by recursion on the left.
law add_zero_r:
  for +a: Nat
  {Nat.add(a, 0n) == a : Nat}

def add_zero_r(a):
  match a:
    case 0n:
      {==}
    case 1n+p:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(p, 0n), p, add_zero_r(p))

law add_succ_r:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, 1n+b) == 1n+Nat.add(a, b) : Nat}

def add_succ_r(a, b):
  match a:
    case 0n:
      {==}
    case 1n+p:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(p, 1n+b), 1n+Nat.add(p, b), add_succ_r(p, b))

law add_comm:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, b) == Nat.add(b, a) : Nat}

def add_comm(a, b):
  match a:
    case 0n:
      Equal.sym(Nat, Nat.add(b, 0n), b, add_zero_r(b))
    case 1n+p:
      Equal.trans(Nat, 1n+Nat.add(p, b), 1n+Nat.add(b, p), Nat.add(b, 1n+p),
        Equal.cong(Nat, Nat, x => 1n+x, Nat.add(p, b), Nat.add(b, p), add_comm(p, b)),
        Equal.sym(Nat, Nat.add(b, 1n+p), 1n+Nat.add(b, p), add_succ_r(b, p)))

# Natural-number addition is associative.
law add_assoc_nat:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.add(Nat.add(a, b), c) == Nat.add(a, Nat.add(b, c)) : Nat}

def add_assoc_nat(a, b, c):
  match a:
    case 0n:
      {==}
    case 1n+p:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(Nat.add(p, b), c), Nat.add(p, Nat.add(b, c)), add_assoc_nat(p, b, c))

# The first m terms of a sum, then the next n.
law sum_append:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~f: @+i: Nat -> R
  for +m: Nat
  for +n: Nat
  {P.sum(~R, ~add, ~zero, ~f, Nat.add(n, m)) == add(P.sum(~R, ~add, ~zero, ~f, m), P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(m, r))), n)) : R}

def sum_append(R, add, zero, assoc, unit, f, m, n):
  match n:
    case 0n:
      Equal.sym(R, add(P.sum(~R, ~add, ~zero, ~f, m), zero), P.sum(~R, ~add, ~zero, ~f, m), unit(P.sum(~R, ~add, ~zero, ~f, m)))
    case 1n+q:
      +head = P.sum(~R, ~add, ~zero, ~f, m)
      +tail = P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(m, r))), q)
      +both = P.sum(~R, ~add, ~zero, ~f, Nat.add(q, m))
      Equal.trans(R, add(both, f(Nat.add(q, m))), add(add(head, tail), f(Nat.add(m, q))), add(head, add(tail, f(Nat.add(m, q)))),
        Equal.trans(R, add(both, f(Nat.add(q, m))), add(add(head, tail), f(Nat.add(q, m))), add(add(head, tail), f(Nat.add(m, q))),
          Equal.cong(R, R, x => add(x, f(Nat.add(q, m))), both, add(head, tail), sum_append(~R, ~add, ~zero, ~assoc, ~unit, ~f, m, q)),
          Equal.cong(Nat, R, k => add(add(head, tail), f(k)), Nat.add(q, m), Nat.add(m, q), add_comm(q, m))),
        assoc(head, tail, f(Nat.add(m, q))))

# A sum over a * b terms, taken b at a time.
law sum_split:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~f: @+i: Nat -> R
  for +a: Nat
  for +b: Nat
  {P.sum(~R, ~add, ~zero, ~f, Nat.mul(a, b)) == P.sum(~R, ~add, ~zero, ~(+c => P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(Nat.mul(c, b), r))), b)), a) : R}

def sum_split(R, add, zero, assoc, unit, f, a, b):
  match a:
    case 0n:
      {==}
    case 1n+p:
      +whole = P.sum(~R, ~add, ~zero, ~f, Nat.mul(p, b))
      +rows = P.sum(~R, ~add, ~zero, ~(+c => P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(Nat.mul(c, b), r))), b)), p)
      +last = P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(Nat.mul(p, b), r))), b)
      Equal.trans(R, P.sum(~R, ~add, ~zero, ~f, Nat.add(b, Nat.mul(p, b))), add(whole, last), add(rows, last),
        sum_append(~R, ~add, ~zero, ~assoc, ~unit, ~f, Nat.mul(p, b), b),
        Equal.cong(R, R, x => add(x, last), whole, rows, sum_split(~R, ~add, ~zero, ~assoc, ~unit, ~f, p, b)))

# Sums whose terms need only agree below the size. A premise can be used once, so the
# two facts a step needs travel as a pair.
law lt_self:
  for +p: Nat
  {Nat.is_lt(p, 1n+p) == True{} : Bool}

def lt_self(p):
  match p:
    case 0n:
      {==}
    case 1n+q:
      lt_self(q)

law lt_add:
  for +p: Nat
  for +d: Nat
  {Nat.is_lt(p, 1n+Nat.add(p, d)) == True{} : Bool}

def lt_add(p, d):
  match p:
    case 0n:
      {==}
    case 1n+q:
      lt_add(q, d)

# From "p + 1 and d more reach the bound": p and d + 1 more reach it, and p is below it.
law step_down:
  for ~bound: Nat
  for +p: Nat
  for +d: Nat
  for fits: {Nat.add(1n+p, d) == bound : Nat}
  {Nat.add(p, 1n+d) == bound : Nat} & {Nat.is_lt(p, bound) == True{} : Bool}

def step_down(bound, p, d, fits):
  %fits : {Nat.add(p, 1n+d) == _ : Nat} & {Nat.is_lt(p, _) == True{} : Bool}
  (add_succ_r(p, d), lt_add(p, d))

# One more term than p, when the terms up to p are below the bound.
law sum_cong_upto:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~bound: Nat
  for ~pointwise: @+i: Nat -> @below: {Nat.is_lt(i, bound) == True{} : Bool} -> {f(i) == g(i) : R}
  for +p: Nat
  for +d: Nat
  for both: {Nat.add(p, 1n+d) == bound : Nat} & {Nat.is_lt(p, bound) == True{} : Bool}
  {combine(P.sum(~R, ~combine, ~init, ~f, p), f(p)) == combine(P.sum(~R, ~combine, ~init, ~g, p), g(p)) : R}

def sum_cong_upto(R, combine, init, f, g, bound, pointwise, p, d, both):
  match p:
    case 0n:
      (rest, below) = both
      Equal.cong(R, R, x => combine(init, x), f(0n), g(0n), pointwise(0n, below))
    case 1n+q:
      (rest, below) = both
      +s = P.sum(~R, ~combine, ~init, ~f, 1n+q)
      +u = P.sum(~R, ~combine, ~init, ~g, 1n+q)
      Equal.trans(R, combine(s, f(1n+q)), combine(u, f(1n+q)), combine(u, g(1n+q)),
        Equal.cong(R, R, x => combine(x, f(1n+q)), s, u,
          sum_cong_upto(~R, ~combine, ~init, ~f, ~g, ~bound, ~pointwise, q, 1n+d, step_down(~bound, q, 1n+d, rest))),
        Equal.cong(R, R, x => combine(u, x), f(1n+q), g(1n+q), pointwise(1n+q, below)))

law add_one_r:
  for +a: Nat
  {Nat.add(a, 1n) == 1n+a : Nat}

def add_one_r(a):
  Equal.trans(Nat, Nat.add(a, 1n), 1n+Nat.add(a, 0n), 1n+a, add_succ_r(a, 0n),
    Equal.cong(Nat, Nat, x => 1n+x, Nat.add(a, 0n), a, add_zero_r(a)))

# The last index of a size that is a successor, and the count that reaches it.
law last_below:
  for ~bound: Nat
  for ~pred: Nat
  for ~succ: {bound == 1n+pred : Nat}
  {Nat.add(pred, 1n) == bound : Nat} & {Nat.is_lt(pred, bound) == True{} : Bool}

def last_below(bound, pred, succ):
  %Equal.sym(Nat, bound, 1n+pred, succ) : {Nat.add(pred, 1n) == _ : Nat} & {Nat.is_lt(pred, _) == True{} : Bool}
  (add_one_r(pred), lt_self(pred))

# A pointwise equality on the terms below the size is enough for the whole fold.
law sum_cong_bounded:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~bound: Nat
  for ~pred: Nat
  for ~succ: {bound == 1n+pred : Nat}
  for ~pointwise: @+i: Nat -> @below: {Nat.is_lt(i, bound) == True{} : Bool} -> {f(i) == g(i) : R}
  {P.sum(~R, ~combine, ~init, ~f, bound) == P.sum(~R, ~combine, ~init, ~g, bound) : R}

def sum_cong_bounded(R, combine, init, f, g, bound, pred, succ, pointwise):
  %Equal.sym(Nat, bound, 1n+pred, succ) : {P.sum(~R, ~combine, ~init, ~f, _) == P.sum(~R, ~combine, ~init, ~g, _) : R}
  sum_cong_upto(~R, ~combine, ~init, ~f, ~g, ~bound, ~pointwise, pred, 0n, last_below(~bound, ~pred, ~succ))

# Four terms regrouped: (a + b) + (c + d) is (a + c) + (b + d).
law add_swap4:
  for ~R: Data
  for ~add: R -> R -> R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for +a: R
  for +b: R
  for +c: R
  for +d: R
  {add(add(a, b), add(c, d)) == add(add(a, c), add(b, d)) : R}

def add_swap4(R, add, assoc, comm, a, b, c, d):
  Equal.trans(R, add(add(a, b), add(c, d)), add(a, add(b, add(c, d))), add(add(a, c), add(b, d)),
    assoc(a, b, add(c, d)),
    Equal.trans(R, add(a, add(b, add(c, d))), add(a, add(c, add(b, d))), add(add(a, c), add(b, d)),
      Equal.cong(R, R, x => add(a, x), add(b, add(c, d)), add(c, add(b, d)),
        Equal.trans(R, add(b, add(c, d)), add(add(b, c), d), add(c, add(b, d)),
          Equal.sym(R, add(add(b, c), d), add(b, add(c, d)), assoc(b, c, d)),
          Equal.trans(R, add(add(b, c), d), add(add(c, b), d), add(c, add(b, d)),
            Equal.cong(R, R, x => add(x, d), add(b, c), add(c, b), comm(b, c)),
            assoc(c, b, d)))),
      Equal.sym(R, add(add(a, c), add(b, d)), add(a, add(c, add(b, d))), assoc(a, c, add(b, d)))))

# A sum of zeros is zero.
law sum_zero:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for +n: Nat
  {P.sum(~R, ~add, ~zero, ~(+i => zero), n) == zero : R}

def sum_zero(R, add, zero, unit, n):
  match n:
    case 0n:
      {==}
    case 1n+p:
      Equal.trans(R, add(P.sum(~R, ~add, ~zero, ~(+i => zero), p), zero), P.sum(~R, ~add, ~zero, ~(+i => zero), p), zero,
        unit(P.sum(~R, ~add, ~zero, ~(+i => zero), p)),
        sum_zero(~R, ~add, ~zero, ~unit, p))

# The sum of termwise sums is the sum of the two sums.
law sum_add:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~u: @+i: Nat -> R
  for ~v: @+i: Nat -> R
  for +n: Nat
  {P.sum(~R, ~add, ~zero, ~(+i => add(u(i), v(i))), n) == add(P.sum(~R, ~add, ~zero, ~u, n), P.sum(~R, ~add, ~zero, ~v, n)) : R}

def sum_add(R, add, zero, assoc, comm, unit, u, v, n):
  match n:
    case 0n:
      Equal.sym(R, add(zero, zero), zero, unit(zero))
    case 1n+p:
      +su = P.sum(~R, ~add, ~zero, ~u, p)
      +sv = P.sum(~R, ~add, ~zero, ~v, p)
      +both = P.sum(~R, ~add, ~zero, ~(+i => add(u(i), v(i))), p)
      Equal.trans(R, add(both, add(u(p), v(p))), add(add(su, sv), add(u(p), v(p))), add(add(su, u(p)), add(sv, v(p))),
        Equal.cong(R, R, x => add(x, add(u(p), v(p))), both, add(su, sv), sum_add(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~u, ~v, p)),
        add_swap4(~R, ~add, ~assoc, ~comm, su, sv, u(p), v(p)))

# Two nested sums, in either order.
law sum_swap:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: @+i: Nat -> @+j: Nat -> R
  for +a: Nat
  for +b: Nat
  {P.sum(~R, ~add, ~zero, ~(+i => P.sum(~R, ~add, ~zero, ~(+j => g(i, j)), b)), a) == P.sum(~R, ~add, ~zero, ~(+j => P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), a)), b) : R}

def sum_swap(R, add, zero, assoc, comm, unit, g, a, b):
  match a:
    case 0n:
      Equal.sym(R, P.sum(~R, ~add, ~zero, ~(+j => zero), b), zero, sum_zero(~R, ~add, ~zero, ~unit, b))
    case 1n+p:
      +rows = P.sum(~R, ~add, ~zero, ~(+i => P.sum(~R, ~add, ~zero, ~(+j => g(i, j)), b)), p)
      +cols = P.sum(~R, ~add, ~zero, ~(+j => P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), p)), b)
      +last = P.sum(~R, ~add, ~zero, ~(+j => g(p, j)), b)
      +wide = P.sum(~R, ~add, ~zero, ~(+j => add(P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), p), g(p, j))), b)
      Equal.trans(R, add(rows, last), add(cols, last), wide,
        Equal.cong(R, R, x => add(x, last), rows, cols, sum_swap(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~g, p, b)),
        Equal.sym(R, wide, add(cols, last),
          sum_add(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~(+j => P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), p)), ~(+j => g(p, j)), b)))

# A factor that does not depend on the index moves out of a sum.
law sum_scale:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~f: @+i: Nat -> R
  for +n: Nat
  for +k: R
  {P.sum(~R, ~add, ~zero, ~(+i => mul(k, f(i))), n) == mul(k, P.sum(~R, ~add, ~zero, ~f, n)) : R}

def sum_scale(R, add, mul, neg, zero, assoc, unit, inv, dist, f, n, k):
  match n:
    case 0n:
      Equal.sym(R, mul(k, zero), zero, mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, k))
    case 1n+p:
      +s = P.sum(~R, ~add, ~zero, ~f, p)
      +scaled = P.sum(~R, ~add, ~zero, ~(+i => mul(k, f(i))), p)
      Equal.trans(R, add(scaled, mul(k, f(p))), add(mul(k, s), mul(k, f(p))), mul(k, add(s, f(p))),
        Equal.cong(R, R, x => add(x, mul(k, f(p))), scaled, mul(k, s), sum_scale(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~f, p, k)),
        Equal.sym(R, mul(k, add(s, f(p))), add(mul(k, s), mul(k, f(p))), dist(k, s, f(p))))

# A pointwise equality on the terms below the length is enough, for a length of any form.
law sum_cong_below:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for +n: Nat
  for pointwise: @+i: Nat -> @+below: {Nat.is_lt(i, n) == True{} : Bool} -> {f(i) == g(i) : R}
  {P.sum(~R, ~combine, ~init, ~f, n) == P.sum(~R, ~combine, ~init, ~g, n) : R}

def sum_cong_below(R, combine, init, f, g, n, pointwise):
  match n:
    case 0n:
      {==}
    case 1n+p:
      sum_cong_upto(~R, ~combine, ~init, ~f, ~g, ~(1n+p), ~(+i => below => pointwise(i, below)), p, 0n, last_below(~(1n+p), ~p, ~{==}))

def lt_true(flag: Bool) -> Type:
  match flag:
    case True{}: Unit
    case False{}: Empty

def lt_void(-T: Type, void: Empty) -> T:
  match void:

def lt_never(-T: Type, wrong: {False{} == True{} : Bool}) -> T:
  no = Equal.sym(Bool, False{}, True{}, wrong)
  lt_void(T, %no : lt_true(_); Unit{})

def lt_below_zero(+j: Nat, +m: Nat, a: {Nat.is_lt(j, 0n) == True{} : Bool}) -> {Nat.is_lt(1n+j, m) == True{} : Bool}:
  match j:
    case 0n: lt_never({Nat.is_lt(1n, m) == True{} : Bool}, a)
    case 1n+k: lt_never({Nat.is_lt(2n+k, m) == True{} : Bool}, a)

# Below 1 + v, and v below m: below m.
law lt_below_succ:
  for +i: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(i, 1n+v) == True{} : Bool}
  for b: {Nat.is_lt(v, m) == True{} : Bool}
  {Nat.is_lt(i, m) == True{} : Bool}

def lt_below_succ(i, v, m, a, b):
  match i v m:
    case 0n 0n 0n: lt_never({Nat.is_lt(0n, 0n) == True{} : Bool}, b)
    case 0n 0n 1n+q: {==}
    case 0n 1n+w 0n: lt_never({Nat.is_lt(0n, 0n) == True{} : Bool}, b)
    case 0n 1n+w 1n+q: {==}
    case 1n+j 0n m: lt_below_zero(j, m, a)
    case 1n+j 1n+w 0n: lt_never({Nat.is_lt(1n+j, 0n) == True{} : Bool}, b)
    case 1n+j 1n+w 1n+q: lt_below_succ(j, w, q, a, b)

# Below v + 1, and v below m: below m.
law lt_below_add_one:
  for +i: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(i, Nat.add(v, 1n)) == True{} : Bool}
  for b: {Nat.is_lt(v, m) == True{} : Bool}
  {Nat.is_lt(i, m) == True{} : Bool}

def lt_below_add_one(i, v, m, a, b):
  +moved = Equal.cong(Nat, Bool, x => Nat.is_lt(i, x), 1n+v, Nat.add(v, 1n), Equal.sym(Nat, Nat.add(v, 1n), 1n+v, add_one_r(v)))
  lt_below_succ(i, v, m, Equal.trans(Bool, Nat.is_lt(i, 1n+v), Nat.is_lt(i, Nat.add(v, 1n)), True{}, moved, a), b)

# Below v, and v below m: below m.
law lt_lt_trans:
  for +i: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(i, v) == True{} : Bool}
  for b: {Nat.is_lt(v, m) == True{} : Bool}
  {Nat.is_lt(i, m) == True{} : Bool}

def lt_lt_trans(i, v, m, a, b):
  match i v m:
    case 0n 0n m: lt_never({Nat.is_lt(0n, m) == True{} : Bool}, a)
    case 0n 1n+w 0n: lt_never({Nat.is_lt(0n, 0n) == True{} : Bool}, b)
    case 0n 1n+w 1n+q: {==}
    case 1n+j 0n m: lt_never({Nat.is_lt(1n+j, m) == True{} : Bool}, a)
    case 1n+j 1n+w 0n: lt_never({Nat.is_lt(1n+j, 0n) == True{} : Bool}, b)
    case 1n+j 1n+w 1n+q: lt_lt_trans(j, w, q, a, b)

# Below v, and v below 1 + m: below m.
law lt_pred:
  for +j: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(j, v) == True{} : Bool}
  for b: {Nat.is_lt(v, 1n+m) == True{} : Bool}
  {Nat.is_lt(j, m) == True{} : Bool}

def lt_pred(j, v, m, a, b):
  match v:
    case 0n:
      lt_never({Nat.is_lt(j, m) == True{} : Bool},
        Equal.trans(Bool, False{}, Nat.is_lt(j, 0n), True{}, Equal.sym(Bool, Nat.is_lt(j, 0n), False{}, lt_zero(j)), a))
    case 1n+w:
      lt_below_succ(j, w, m, a, b)

# The only number below 1 is 0.
law lt_one_zero:
  for +j: Nat
  for a: {Nat.is_lt(j, 1n) == True{} : Bool}
  {j == 0n : Nat}

def lt_one_zero(j, a):
  match j:
    case 0n:
      {==}
    case 1n+k:
      lt_never({1n+k == 0n : Nat},
        Equal.trans(Bool, False{}, Nat.is_lt(k, 0n), True{}, Equal.sym(Bool, Nat.is_lt(k, 0n), False{}, lt_zero(k)), a))

# Below y: not y. A select on an index equal to a bound it is below takes its other arm.
law lt_ne:
  for +x: Nat
  for +y: Nat
  for a: {Nat.is_lt(x, y) == True{} : Bool}
  {Nat.is_eq(x, y) == False{} : Bool}

def lt_ne(x, y, a):
  match x y:
    case 0n 0n: lt_never({Nat.is_eq(0n, 0n) == False{} : Bool}, a)
    case 0n 1n+q: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+q: lt_ne(p, q, a)

law lt_ne_r:
  for +x: Nat
  for +y: Nat
  for a: {Nat.is_lt(x, y) == True{} : Bool}
  {Nat.is_eq(y, x) == False{} : Bool}

def lt_ne_r(x, y, a):
  Equal.trans(Bool, Nat.is_eq(y, x), Nat.is_eq(x, y), False{}, index_eq_comm(y, x), lt_ne(x, y, a))

# Over the reals max(a, b) = add(b, fn(4n, add(a, neg(b)))), so max(a, a) == a.
law max_idem:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~zero: R
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, zero) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == zero : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for +a: R
  {add(a, fn(4n, add(a, neg(a)))) == a : R}

def max_idem(R, add, mul, neg, fn, zero, add_assoc, add_comm, add_zero, add_neg, mul_comm, distrib, relu_step, a):
  +d = add(a, neg(a))
  +r0 = fn(4n, zero)
  +z0 = mul(zero, fn(5n, zero))
  p1 = Equal.cong(R, R, u => add(a, fn(4n, u)), d, zero, add_neg(a))
  p2 = Equal.cong(R, R, u => add(a, u), r0, z0, relu_step(zero))
  p3 = Equal.cong(R, R, u => add(a, u), z0, zero,
    zero_mul(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_zero, ~add_neg, ~distrib, ~mul_comm, fn(5n, zero)))
  Equal.trans(R, add(a, fn(4n, d)), add(a, r0), a, p1,
    Equal.trans(R, add(a, r0), add(a, z0), a, p2,
      Equal.trans(R, add(a, z0), add(a, zero), a, p3, add_zero(a))))

# Shift a left-fold by one term when the first step equals the shifted initial value.
law sum_shift_one:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init_l: R
  for ~init_r: R
  for ~f: @+i: Nat -> R
  for ~base: {combine(init_r, f(0n)) == init_l : R}
  for +t: Nat
  {P.sum(~R, ~combine, ~init_l, ~(+j => f(1n+j)), t) == P.sum(~R, ~combine, ~init_r, ~f, 1n+t) : R}

def sum_shift_one(R, combine, init_l, init_r, f, base, t):
  match t:
    case 0n:
      Equal.sym(R, combine(init_r, f(0n)), init_l, base)
    case 1n+p:
      +sl = P.sum(~R, ~combine, ~init_l, ~(+j => f(1n+j)), p)
      +sr = P.sum(~R, ~combine, ~init_r, ~f, 1n+p)
      Equal.cong(R, R, x => combine(x, f(1n+p)), sl, sr,
        sum_shift_one(~R, ~combine, ~init_l, ~init_r, ~f, ~base, p))

# Natural-number multiplication laws (Base defines Nat.mul by recursion on the left).
law mul_zero_r:
  for +a: Nat
  {Nat.mul(a, 0n) == 0n : Nat}

def mul_zero_r(a):
  match a:
    case 0n:
      {==}
    case 1n+p:
      mul_zero_r(p)

law mul_succ_r:
  for +a: Nat
  for +b: Nat
  {Nat.mul(a, 1n+b) == Nat.add(a, Nat.mul(a, b)) : Nat}

def mul_succ_r(a, b):
  match a:
    case 0n:
      {==}
    case 1n+p:
      +pb = Nat.mul(p, b)
      +s1 = Equal.cong(Nat, Nat, x => Nat.add(b, x), Nat.mul(p, 1n+b), Nat.add(p, pb), mul_succ_r(p, b))
      +s2 = Equal.sym(Nat, Nat.add(Nat.add(b, p), pb), Nat.add(b, Nat.add(p, pb)), add_assoc_nat(b, p, pb))
      +s3 = Equal.cong(Nat, Nat, x => Nat.add(x, pb), Nat.add(b, p), Nat.add(p, b), add_comm(b, p))
      +s4 = add_assoc_nat(p, b, pb)
      +mid = Equal.trans(Nat, Nat.add(b, Nat.mul(p, 1n+b)), Nat.add(b, Nat.add(p, pb)), Nat.add(p, Nat.add(b, pb)), s1,
        Equal.trans(Nat, Nat.add(b, Nat.add(p, pb)), Nat.add(Nat.add(b, p), pb), Nat.add(p, Nat.add(b, pb)), s2,
          Equal.trans(Nat, Nat.add(Nat.add(b, p), pb), Nat.add(Nat.add(p, b), pb), Nat.add(p, Nat.add(b, pb)), s3, s4)))
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(b, Nat.mul(p, 1n+b)), Nat.add(p, Nat.add(b, pb)), mid)

law mul_comm_nat:
  for +a: Nat
  for +b: Nat
  {Nat.mul(a, b) == Nat.mul(b, a) : Nat}

def mul_comm_nat(a, b):
  match a:
    case 0n:
      Equal.sym(Nat, Nat.mul(b, 0n), 0n, mul_zero_r(b))
    case 1n+p:
      Equal.trans(Nat, Nat.add(b, Nat.mul(p, b)), Nat.add(b, Nat.mul(b, p)), Nat.mul(b, 1n+p),
        Equal.cong(Nat, Nat, x => Nat.add(b, x), Nat.mul(p, b), Nat.mul(b, p), mul_comm_nat(p, b)),
        Equal.sym(Nat, Nat.mul(b, 1n+p), Nat.add(b, Nat.mul(b, p)), mul_succ_r(b, p)))

law mul_distrib_r:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.mul(Nat.add(a, b), c) == Nat.add(Nat.mul(a, c), Nat.mul(b, c)) : Nat}

def mul_distrib_r(a, b, c):
  match a:
    case 0n:
      {==}
    case 1n+p:
      +pc = Nat.mul(p, c)
      +bc = Nat.mul(b, c)
      Equal.trans(Nat, Nat.add(c, Nat.mul(Nat.add(p, b), c)), Nat.add(c, Nat.add(pc, bc)), Nat.add(Nat.add(c, pc), bc),
        Equal.cong(Nat, Nat, x => Nat.add(c, x), Nat.mul(Nat.add(p, b), c), Nat.add(pc, bc), mul_distrib_r(p, b, c)),
        Equal.sym(Nat, Nat.add(Nat.add(c, pc), bc), Nat.add(c, Nat.add(pc, bc)), add_assoc_nat(c, pc, bc)))

law mul_assoc_nat:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.mul(Nat.mul(a, b), c) == Nat.mul(a, Nat.mul(b, c)) : Nat}

def mul_assoc_nat(a, b, c):
  match a:
    case 0n:
      {==}
    case 1n+p:
      +bc = Nat.mul(b, c)
      Equal.trans(Nat, Nat.mul(Nat.add(b, Nat.mul(p, b)), c), Nat.add(bc, Nat.mul(Nat.mul(p, b), c)), Nat.add(bc, Nat.mul(p, bc)),
        mul_distrib_r(b, Nat.mul(p, b), c),
        Equal.cong(Nat, Nat, x => Nat.add(bc, x), Nat.mul(Nat.mul(p, b), c), Nat.mul(p, bc), mul_assoc_nat(p, b, c)))



# 1 / exp(k) is exp(j) where k + j = 0 (j = -k, or k = -j): from exp(x + y) = exp(x) exp(y),
# and exp(x) / exp(x) = 1. A softmax that subtracts the maximum from every exponent is then
# the softmax that does not.
law recip_exp:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~exp: R -> R
  for ~recip: R -> R
  for ~zero: R
  for ~one: R
  for ~add_zero: @x: R -> {add(x, zero) == x : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, one) == x : R}
  for ~exp_add: @x: R -> @y: R -> {exp(add(x, y)) == mul(exp(x), exp(y)) : R}
  for ~cancel: @x: R -> {mul(exp(x), recip(exp(x))) == one : R}
  for +k: R
  for +j: R
  for inv: {add(k, j) == zero : R}
  {recip(exp(k)) == exp(j) : R}

def recip_exp(R, add, mul, exp, recip, zero, one, add_zero, mul_assoc, mul_comm, mul_one, exp_add, cancel, k, j, inv):
  +e0 = exp(zero)
  +r0 = recip(e0)
  +e = exp(k)
  +m = exp(j)
  +r = recip(e)
  # exp(0) is exp(0) * exp(0)
  +square = Equal.trans(R, e0, exp(add(zero, zero)), mul(e0, e0),
    Equal.cong(R, R, u => exp(u), zero, add(zero, zero), Equal.sym(R, add(zero, zero), zero, add_zero(zero))),
    exp_add(zero, zero))
  # so 1 = exp(0) / exp(0) = exp(0) exp(0) / exp(0) = exp(0)
  +unit = Equal.trans(R, one, mul(e0, r0), e0, Equal.sym(R, mul(e0, r0), one, cancel(zero)),
    Equal.trans(R, mul(e0, r0), mul(mul(e0, e0), r0), e0,
      Equal.cong(R, R, u => mul(u, r0), e0, mul(e0, e0), square),
      Equal.trans(R, mul(mul(e0, e0), r0), mul(e0, mul(e0, r0)), e0, mul_assoc(e0, e0, r0),
        Equal.trans(R, mul(e0, mul(e0, r0)), mul(e0, one), e0,
          Equal.cong(R, R, u => mul(e0, u), mul(e0, r0), one, cancel(zero)), mul_one(e0)))))
  # exp(k) exp(j) = exp(k + j) = exp(0) = 1
  +both = Equal.trans(R, mul(e, m), exp(add(k, j)), one, Equal.sym(R, exp(add(k, j)), mul(e, m), exp_add(k, j)),
    Equal.trans(R, exp(add(k, j)), e0, one, Equal.cong(R, R, u => exp(u), add(k, j), zero, inv),
      Equal.sym(R, one, e0, unit)))
  # 1 / exp(k) = (1 / exp(k)) exp(k) exp(j) = exp(j)
  Equal.trans(R, r, mul(r, one), m, Equal.sym(R, mul(r, one), r, mul_one(r)),
    Equal.trans(R, mul(r, one), mul(r, mul(e, m)), m, Equal.cong(R, R, u => mul(r, u), one, mul(e, m), Equal.sym(R, mul(e, m), one, both)),
      Equal.trans(R, mul(r, mul(e, m)), mul(mul(r, e), m), m, Equal.sym(R, mul(mul(r, e), m), mul(r, mul(e, m)), mul_assoc(r, e, m)),
        Equal.trans(R, mul(mul(r, e), m), mul(mul(e, r), m), m, Equal.cong(R, R, u => mul(u, m), mul(r, e), mul(e, r), mul_comm(r, e)),
          Equal.trans(R, mul(mul(e, r), m), mul(one, m), m, Equal.cong(R, R, u => mul(u, m), mul(e, r), one, cancel(k)),
            Equal.trans(R, mul(one, m), mul(m, one), m, mul_comm(one, m), mul_one(m)))))))

# A sum over N terms read one place further, cyclically, is the same sum: md is the remainder
# by N (a number below N is its own remainder, and N's is 0).
law sum_cyc:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~md: Nat -> Nat
  for ~N: Nat
  for ~m: Nat
  for ~succ: {N == 1n+m : Nat}
  for ~lo: @r: Nat -> {Nat.is_lt(r, N) == True{} : Bool} -> {md(r) == r : Nat}
  for ~wrap: {md(N) == 0n : Nat}
  for ~g: @+i: Nat -> R
  {P.sum(~R, ~add, ~zero, ~(+t => g(md(1n+t))), N) == P.sum(~R, ~add, ~zero, ~g, N) : R}

def sum_cyc(R, add, zero, assoc, comm, unit, md, N, m, succ, lo, wrap, g):
  +front = P.sum(~R, ~add, ~zero, ~(+j => g(1n+j)), m)
  +g0 = g(0n)
  # the first m terms: below N, 1 + t is its own remainder
  +inner = sum_cong_below(~R, ~add, ~zero, ~(+t => g(md(1n+t))), ~(+j => g(1n+j)), m,
    +t => below => Equal.cong(Nat, R, x => g(x), md(1n+t), 1n+t,
      lo(1n+t, Equal.trans(Bool, Nat.is_lt(1n+t, N), Nat.is_lt(1n+t, 1n+m), True{},
        Equal.cong(Nat, Bool, x => Nat.is_lt(1n+t, x), N, 1n+m, succ), below))))
  # the last term: N's remainder is 0
  +last = Equal.trans(R, g(md(1n+m)), g(md(N)), g0,
    Equal.cong(Nat, R, x => g(md(x)), 1n+m, N, Equal.sym(Nat, N, 1n+m, succ)),
    Equal.cong(Nat, R, x => g(x), md(N), 0n, wrap))
  +left = Equal.trans(R, add(P.sum(~R, ~add, ~zero, ~(+t => g(md(1n+t))), m), g(md(1n+m))), add(front, g(md(1n+m))), add(front, g0),
    Equal.cong(R, R, x => add(x, g(md(1n+m))), P.sum(~R, ~add, ~zero, ~(+t => g(md(1n+t))), m), front, inner),
    Equal.cong(R, R, x => add(front, x), g(md(1n+m)), g0, last))
  # the right side: the sum from g(0) of the terms after it
  +start = P.sum(~R, ~add, ~(add(zero, g0)), ~(+j => g(1n+j)), m)
  +right = Equal.trans(R, add(front, g0), add(front, add(zero, g0)), P.sum(~R, ~add, ~zero, ~g, 1n+m),
    Equal.cong(R, R, x => add(front, x), g0, add(zero, g0), Equal.sym(R, add(zero, g0), g0, zero_add(~R, ~add, ~zero, ~comm, ~unit, g0))),
    Equal.trans(R, add(front, add(zero, g0)), start, P.sum(~R, ~add, ~zero, ~g, 1n+m),
      Equal.sym(R, start, add(front, add(zero, g0)), sum_init(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~(+j => g(1n+j)), m, add(zero, g0))),
      sum_shift_one(~R, ~add, ~(add(zero, g0)), ~zero, ~g, ~{==}, m)))
  +whole = Equal.trans(R, add(P.sum(~R, ~add, ~zero, ~(+t => g(md(1n+t))), m), g(md(1n+m))), add(front, g0), P.sum(~R, ~add, ~zero, ~g, 1n+m), left, right)
  %Equal.sym(Nat, N, 1n+m, succ) : {P.sum(~R, ~add, ~zero, ~(+t => g(md(1n+t))), _) == P.sum(~R, ~add, ~zero, ~g, _) : R}
  whole

# A sum over N terms read u places further, cyclically, is the same sum, for u below N: on
# each of N devices, a ring all-reduce adds the same terms in another order.
law sum_rot:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~md: Nat -> Nat
  for ~N: Nat
  for ~m: Nat
  for ~succ: {N == 1n+m : Nat}
  for ~lo: @r: Nat -> {Nat.is_lt(r, N) == True{} : Bool} -> {md(r) == r : Nat}
  for ~wrap: {md(N) == 0n : Nat}
  for ~mm: @x: Nat -> @y: Nat -> {md(Nat.add(md(x), y)) == md(Nat.add(x, y)) : Nat}
  for ~f: @+i: Nat -> R
  for +u: Nat
  for below: {Nat.is_lt(u, N) == True{} : Bool}
  {P.sum(~R, ~add, ~zero, ~(+t => f(md(Nat.add(u, t)))), N) == P.sum(~R, ~add, ~zero, ~f, N) : R}

def sum_rot(R, add, zero, assoc, comm, unit, md, N, m, succ, lo, wrap, mm, f, u, below):
  match u:
    case 0n:
      sum_cong_below(~R, ~add, ~zero, ~(+t => f(md(t))), ~f, N,
        +t => b => Equal.cong(Nat, R, x => f(x), md(t), t, lo(t, b)))
    case 1n+p:
      # term t: md((1 + p) + t) = md(p + md(1 + t))
      +first = sum_cong(~R, ~add, ~zero, ~(+t => f(md(Nat.add(1n+p, t)))), ~(+t => f(md(Nat.add(p, md(1n+t))))),
        ~(+t => Equal.cong(Nat, R, x => f(x), md(Nat.add(1n+p, t)), md(Nat.add(p, md(1n+t))),
          Equal.trans(Nat, md(1n+Nat.add(p, t)), md(Nat.add(1n+t, p)), md(Nat.add(p, md(1n+t))),
            Equal.cong(Nat, Nat, x => md(1n+x), Nat.add(p, t), Nat.add(t, p), add_comm(p, t)),
            Equal.trans(Nat, md(Nat.add(1n+t, p)), md(Nat.add(md(1n+t), p)), md(Nat.add(p, md(1n+t))),
              Equal.sym(Nat, md(Nat.add(md(1n+t), p)), md(Nat.add(1n+t, p)), mm(1n+t, p)),
              Equal.cong(Nat, Nat, x => md(x), Nat.add(md(1n+t), p), Nat.add(p, md(1n+t)), add_comm(md(1n+t), p)))))), N)
      +turned = sum_cyc(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~md, ~N, ~m, ~succ, ~lo, ~wrap, ~(+s => f(md(Nat.add(p, s)))))
      +rest = sum_rot(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~md, ~N, ~m, ~succ, ~lo, ~wrap, ~mm, ~f, p,
        lt_lt_trans(p, 1n+p, N, lt_self(p), below))
      Equal.trans(R, P.sum(~R, ~add, ~zero, ~(+t => f(md(Nat.add(1n+p, t)))), N),
        P.sum(~R, ~add, ~zero, ~(+t => f(md(Nat.add(p, md(1n+t))))), N),
        P.sum(~R, ~add, ~zero, ~f, N), first,
        Equal.trans(R, P.sum(~R, ~add, ~zero, ~(+t => f(md(Nat.add(p, md(1n+t))))), N),
          P.sum(~R, ~add, ~zero, ~(+s => f(md(Nat.add(p, s)))), N), P.sum(~R, ~add, ~zero, ~f, N), turned, rest))

# Keep the original parentheses for evaluation; flatten only when comparing terms.
type SumTree<-R: Data> is Data:
  SumZero{}
  SumAtom{value: R}
  SumPlus{left: SumTree<R>, right: SumTree<R>}

def tree_value(~R: Data, ~add: R -> R -> R, ~zero: R, +tree: SumTree<R>) -> R:
  match tree:
    case SumZero{}: zero
    case SumAtom{x}: x
    case SumPlus{x,y}: add(tree_value(~R, ~add, ~zero, x), tree_value(~R, ~add, ~zero, y))

def tree_terms(~R: Data, +tree: SumTree<R>, +tail: List<&2,R>) -> List<&2,R>:
  match tree:
    case SumZero{}: tail
    case SumAtom{x}: x <> tail
    case SumPlus{x,y}: tree_terms(~R, x, tree_terms(~R, y, tail))

def term_sum(~R: Data, ~add: R -> R -> R, +terms: List<&2,R>, +acc: R) -> R:
  match terms:
    case Nil{}: acc
    case x <> rest: term_sum(~R, ~add, rest, add(acc, x))

def insert_term(~R: Data, +at: Nat, +x: R, +terms: List<&2,R>) -> List<&2,R>:
  match at:
    case 0n: x <> terms
    case 1n+p:
      match terms:
        case Nil{}: [x]
        case y <> rest: y <> insert_term(~R, p, x, rest)

def rank_terms(~R: Data, +terms: List<&2,R>, +ranks: List<&2,Nat>) -> List<&2,R>:
  match terms:
    case Nil{}: []
    case x <> rest:
      match ranks:
        case Nil{}: x <> rest
        case i <> next: insert_term(~R, i, x, rank_terms(~R, rest, next))

def term_sum_insert(~R: Data, ~add: R -> R -> R,
                    ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
                    ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
                    +at: Nat, +acc: R, +x: R, +terms: List<&2,R>) ->
    {term_sum(~R, ~add, insert_term(~R, at, x, terms), acc) ==
     term_sum(~R, ~add, terms, add(acc, x)) : R}:
  match at:
    case 0n: {==}
    case 1n+p:
      match terms:
        case Nil{}: {==}
        case y <> rest:
          +moved = add(add(acc, y), x)
          +original = add(add(acc, x), y)
          +step = Equal.trans(R, moved, add(acc, add(y, x)), original, assoc(acc, y, x),
            Equal.trans(R, add(acc, add(y, x)), add(acc, add(x, y)), original,
              Equal.cong(R, R, v => add(acc, v), add(y, x), add(x, y), comm(y, x)),
              Equal.sym(R, original, add(acc, add(x, y)), assoc(acc, x, y))))
          Equal.trans(R,
            term_sum(~R, ~add, insert_term(~R, p, x, rest), add(acc, y)),
            term_sum(~R, ~add, rest, moved),
            term_sum(~R, ~add, rest, original),
            term_sum_insert(~R, ~add, ~assoc, ~comm, p, add(acc, y), x, rest),
            Equal.cong(R, R, v => term_sum(~R, ~add, rest, v), moved, original, step))

def term_sum_rank(~R: Data, ~add: R -> R -> R,
                  ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
                  ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
                  +terms: List<&2,R>, +ranks: List<&2,Nat>, +acc: R) ->
    {term_sum(~R, ~add, rank_terms(~R, terms, ranks), acc) == term_sum(~R, ~add, terms, acc) : R}:
  match terms:
    case Nil{}: {==}
    case x <> rest:
      match ranks:
        case Nil{}: {==}
        case i <> next:
          +ranked = rank_terms(~R, rest, next)
          Equal.trans(R, term_sum(~R, ~add, insert_term(~R, i, x, ranked), acc),
            term_sum(~R, ~add, ranked, add(acc, x)), term_sum(~R, ~add, rest, add(acc, x)),
            term_sum_insert(~R, ~add, ~assoc, ~comm, i, acc, x, ranked),
            term_sum_rank(~R, ~add, ~assoc, ~comm, rest, next, add(acc, x)))

def tree_term_sum(~R: Data, ~add: R -> R -> R, ~zero: R,
                  ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
                  ~unit: @x: R -> {add(x, zero) == x : R},
                  +tree: SumTree<R>, +acc: R, +tail: List<&2,R>) ->
    {term_sum(~R, ~add, tree_terms(~R, tree, tail), acc) ==
     term_sum(~R, ~add, tail, add(acc, tree_value(~R, ~add, ~zero, tree))) : R}:
  match tree:
    case SumZero{}:
      Equal.cong(R, R, v => term_sum(~R, ~add, tail, v), acc, add(acc, zero),
        Equal.sym(R, add(acc, zero), acc, unit(acc)))
    case SumAtom{x}: {==}
    case SumPlus{x,y}:
      +left = tree_value(~R, ~add, ~zero, x)
      +right = tree_value(~R, ~add, ~zero, y)
      +rest = tree_terms(~R, y, tail)
      +partial = add(acc, left)
      +together = add(acc, add(left, right))
      Equal.trans(R, term_sum(~R, ~add, tree_terms(~R, x, rest), acc),
        term_sum(~R, ~add, rest, partial),
        term_sum(~R, ~add, tail, together),
        tree_term_sum(~R, ~add, ~zero, ~assoc, ~unit, x, acc, rest),
        Equal.trans(R, term_sum(~R, ~add, rest, partial),
          term_sum(~R, ~add, tail, add(partial, right)), term_sum(~R, ~add, tail, together),
          tree_term_sum(~R, ~add, ~zero, ~assoc, ~unit, y, partial, tail),
          Equal.cong(R, R, v => term_sum(~R, ~add, tail, v), add(partial, right), together,
            assoc(acc, left, right))))

def tree_sum(~R: Data, ~add: R -> R -> R, ~zero: R,
             ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
             ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
             ~unit: @x: R -> {add(x, zero) == x : R},
             +tree: SumTree<R>) ->
    {term_sum(~R, ~add, tree_terms(~R, tree, []), zero) == tree_value(~R, ~add, ~zero, tree) : R}:
  +value = tree_value(~R, ~add, ~zero, tree)
  Equal.trans(R, term_sum(~R, ~add, tree_terms(~R, tree, []), zero), add(zero, value), value,
    tree_term_sum(~R, ~add, ~zero, ~assoc, ~unit, tree, zero, []),
    zero_add(~R, ~add, ~zero, ~comm, ~unit, value))

def sum_permutation(~R: Data, ~add: R -> R -> R, ~zero: R,
                    ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R},
                    ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R},
                    ~unit: @x: R -> {add(x, zero) == x : R},
                    +source: SumTree<R>, +target: SumTree<R>, +ranks: List<&2,Nat>,
                    same: {rank_terms(~R, tree_terms(~R, source, []), ranks) ==
                           tree_terms(~R, target, []) : List<&2,R>}) ->
    {tree_value(~R, ~add, ~zero, source) == tree_value(~R, ~add, ~zero, target) : R}:
  +xs = tree_terms(~R, source, [])
  +ys = tree_terms(~R, target, [])
  +ranked = rank_terms(~R, xs, ranks)
  +left = tree_value(~R, ~add, ~zero, source)
  +right = tree_value(~R, ~add, ~zero, target)
  +xs_sum = term_sum(~R, ~add, xs, zero)
  +ys_sum = term_sum(~R, ~add, ys, zero)
  +ranked_sum = term_sum(~R, ~add, ranked, zero)
  Equal.trans(R, left, xs_sum, right,
    Equal.sym(R, xs_sum, left, tree_sum(~R, ~add, ~zero, ~assoc, ~comm, ~unit, source)),
    Equal.trans(R, xs_sum, ranked_sum, right,
      Equal.sym(R, ranked_sum, xs_sum, term_sum_rank(~R, ~add, ~assoc, ~comm, xs, ranks, zero)),
      Equal.trans(R, ranked_sum, ys_sum, right,
        Equal.cong(List<&2,R>, R, ts => term_sum(~R, ~add, ts, zero), ranked, ys, same),
        tree_sum(~R, ~add, ~zero, ~assoc, ~comm, ~unit, target))))

# -- Division with remainder is unique ---------------------------------------------------
# From the facts a claim states about one divisor b (`qr_b`: k is (k / b) b + k % b, and
# `ml_b`: k % b is below b), the quotient and remainder of c b + r, r below b, are c and r.
# A digit of a digit is then a digit of the whole index: (k % (a b)) / b is (k / b) % a,
# and (k % (a b)) % b is k % b.

def nat_pred(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+p: p

law succ_inj:
  for +x: Nat
  for +y: Nat
  for +e: {1n+x == 1n+y : Nat}
  {x == y : Nat}

def succ_inj(x, y, e):
  Equal.cong(Nat, Nat, nat_pred, 1n+x, 1n+y, e)

law add_cancel_l:
  for +b: Nat
  for +x: Nat
  for +y: Nat
  for +e: {Nat.add(b, x) == Nat.add(b, y) : Nat}
  {x == y : Nat}

def add_cancel_l(b, x, y, e):
  match b:
    case 0n: e
    case 1n+p: add_cancel_l(p, x, y, succ_inj(Nat.add(p, x), Nat.add(p, y), e))

law lt_add_self:
  for +b: Nat
  for +t: Nat
  {Nat.is_lt(Nat.add(b, t), b) == False{} : Bool}

def lt_add_self(b, t):
  match b:
    case 0n: lt_zero(t)
    case 1n+p: lt_add_self(p, t)

law lt_add_l:
  for +b: Nat
  for +x: Nat
  for +y: Nat
  for +a: {Nat.is_lt(x, y) == True{} : Bool}
  {Nat.is_lt(Nat.add(b, x), Nat.add(b, y)) == True{} : Bool}

def lt_add_l(b, x, y, a):
  match b:
    case 0n: a
    case 1n+p: lt_add_l(p, x, y, a)

law lt_add_r:
  for +r: Nat
  for +b: Nat
  for +d: Nat
  for +a: {Nat.is_lt(r, b) == True{} : Bool}
  {Nat.is_lt(r, Nat.add(b, d)) == True{} : Bool}

def lt_add_r(r, b, d, a):
  match r b:
    case 0n 0n: lt_never({Nat.is_lt(0n, Nat.add(0n, d)) == True{} : Bool}, a)
    case 0n 1n+q: {==}
    case 1n+s 0n: lt_never({Nat.is_lt(1n+s, Nat.add(0n, d)) == True{} : Bool}, a)
    case 1n+s 1n+q: lt_add_r(s, q, d, a)

# s below a, r below b: s b + r below a b.
law digit_lt:
  for +s: Nat
  for +r: Nat
  for +a: Nat
  for +b: Nat
  for +sa: {Nat.is_lt(s, a) == True{} : Bool}
  for +rb: {Nat.is_lt(r, b) == True{} : Bool}
  {Nat.is_lt(Nat.add(Nat.mul(s, b), r), Nat.mul(a, b)) == True{} : Bool}

def digit_lt(s, r, a, b, sa, rb):
  match s a:
    case 0n 0n: lt_never({Nat.is_lt(r, 0n) == True{} : Bool}, sa)
    case 0n 1n+a1: lt_add_r(r, b, Nat.mul(a1, b), rb)
    case 1n+s1 0n: lt_never({Nat.is_lt(Nat.add(Nat.add(b, Nat.mul(s1, b)), r), 0n) == True{} : Bool}, sa)
    case 1n+s1 1n+a1:
      +sb = Nat.mul(s1, b)
      %Equal.sym(Nat, Nat.add(Nat.add(b, sb), r), Nat.add(b, Nat.add(sb, r)), add_assoc_nat(b, sb, r)) : {Nat.is_lt(_, Nat.add(b, Nat.mul(a1, b))) == True{} : Bool}
      lt_add_l(b, Nat.add(sb, r), Nat.mul(a1, b), digit_lt(s1, r, a1, b, sa, rb))

# q b + s = c b + r with s, r below b: q = c.
law divmod_quot:
  for +b: Nat
  for +q: Nat
  for +c: Nat
  for +s: Nat
  for +r: Nat
  for +sb: {Nat.is_lt(s, b) == True{} : Bool}
  for +rb: {Nat.is_lt(r, b) == True{} : Bool}
  for +e: {Nat.add(Nat.mul(q, b), s) == Nat.add(Nat.mul(c, b), r) : Nat}
  {q == c : Nat}

def divmod_quot(b, q, c, s, r, sb, rb, e):
  match q c:
    case 0n 0n: {==}
    case 0n 1n+c1:
      +t = Nat.add(Nat.mul(c1, b), r)
      +big = Equal.trans(Nat, s, Nat.add(Nat.add(b, Nat.mul(c1, b)), r), Nat.add(b, t), e, add_assoc_nat(b, Nat.mul(c1, b), r))
      +no = lt_add_self(b, t)
      +yes = Equal.trans(Bool, Nat.is_lt(Nat.add(b, t), b), Nat.is_lt(s, b), True{}, Equal.cong(Nat, Bool, u => Nat.is_lt(u, b), Nat.add(b, t), s, Equal.sym(Nat, s, Nat.add(b, t), big)), sb)
      lt_never({0n == 1n+c1 : Nat}, Equal.trans(Bool, False{}, Nat.is_lt(Nat.add(b, t), b), True{}, Equal.sym(Bool, Nat.is_lt(Nat.add(b, t), b), False{}, no), yes))
    case 1n+q1 0n:
      +t = Nat.add(Nat.mul(q1, b), s)
      +big = Equal.trans(Nat, r, Nat.add(Nat.add(b, Nat.mul(q1, b)), s), Nat.add(b, t), Equal.sym(Nat, Nat.add(Nat.add(b, Nat.mul(q1, b)), s), r, e), add_assoc_nat(b, Nat.mul(q1, b), s))
      +no = lt_add_self(b, t)
      +yes = Equal.trans(Bool, Nat.is_lt(Nat.add(b, t), b), Nat.is_lt(r, b), True{}, Equal.cong(Nat, Bool, u => Nat.is_lt(u, b), Nat.add(b, t), r, Equal.sym(Nat, r, Nat.add(b, t), big)), rb)
      lt_never({1n+q1 == 0n : Nat}, Equal.trans(Bool, False{}, Nat.is_lt(Nat.add(b, t), b), True{}, Equal.sym(Bool, Nat.is_lt(Nat.add(b, t), b), False{}, no), yes))
    case 1n+q1 1n+c1:
      +qb = Nat.mul(q1, b)
      +cb = Nat.mul(c1, b)
      +left = Equal.sym(Nat, Nat.add(Nat.add(b, qb), s), Nat.add(b, Nat.add(qb, s)), add_assoc_nat(b, qb, s))
      +mid = Equal.trans(Nat, Nat.add(b, Nat.add(qb, s)), Nat.add(Nat.add(b, qb), s), Nat.add(Nat.add(b, cb), r), left, e)
      +both = Equal.trans(Nat, Nat.add(b, Nat.add(qb, s)), Nat.add(Nat.add(b, cb), r), Nat.add(b, Nat.add(cb, r)), mid, add_assoc_nat(b, cb, r))
      +inner = add_cancel_l(b, Nat.add(qb, s), Nat.add(cb, r), both)
      Equal.cong(Nat, Nat, x => 1n+x, q1, c1, divmod_quot(b, q1, c1, s, r, sb, rb, inner))

law divmod_rem:
  for +b: Nat
  for +q: Nat
  for +c: Nat
  for +s: Nat
  for +r: Nat
  for +sb: {Nat.is_lt(s, b) == True{} : Bool}
  for +rb: {Nat.is_lt(r, b) == True{} : Bool}
  for +e: {Nat.add(Nat.mul(q, b), s) == Nat.add(Nat.mul(c, b), r) : Nat}
  {s == r : Nat}

def divmod_rem(b, q, c, s, r, sb, rb, e):
  +same = divmod_quot(b, q, c, s, r, sb, rb, e)
  +moved = Equal.trans(Nat, Nat.add(Nat.mul(c, b), s), Nat.add(Nat.mul(q, b), s), Nat.add(Nat.mul(c, b), r), Equal.cong(Nat, Nat, u => Nat.add(Nat.mul(u, b), s), c, q, Equal.sym(Nat, q, c, same)), e)
  add_cancel_l(Nat.mul(c, b), s, r, moved)

# The quotient and the remainder of c b + r, r below b, by the facts stated about b.
law digit_quot:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~b: Nat
  for ~qr: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, b), b), io(1n, k, b)) == k : Nat}
  for ~ml: @y: Nat -> {Nat.is_lt(io(1n, y, b), b) == True{} : Bool}
  for +c: Nat
  for +r: Nat
  for +rb: {Nat.is_lt(r, b) == True{} : Bool}
  {io(0n, Nat.add(Nat.mul(c, b), r), b) == c : Nat}

def digit_quot(io, b, qr, ml, c, r, rb):
  +k = Nat.add(Nat.mul(c, b), r)
  divmod_quot(b, io(0n, k, b), c, io(1n, k, b), r, ml(k), rb, qr(k))

law digit_rem:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~b: Nat
  for ~qr: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, b), b), io(1n, k, b)) == k : Nat}
  for ~ml: @y: Nat -> {Nat.is_lt(io(1n, y, b), b) == True{} : Bool}
  for +c: Nat
  for +r: Nat
  for +rb: {Nat.is_lt(r, b) == True{} : Bool}
  {io(1n, Nat.add(Nat.mul(c, b), r), b) == r : Nat}

def digit_rem(io, b, qr, ml, c, r, rb):
  +k = Nat.add(Nat.mul(c, b), r)
  divmod_rem(b, io(0n, k, b), c, io(1n, k, b), r, ml(k), rb, qr(k))

# k % (a b) is (k / b) % a, then k % b, as digits: ((k / b) % a) b + k % b.
law mod_digits:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~a: Nat
  for ~b: Nat
  for ~ab: Nat
  for ~sz: {ab == Nat.mul(a, b) : Nat}
  for ~qra: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, a), a), io(1n, k, a)) == k : Nat}
  for ~qrb: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, b), b), io(1n, k, b)) == k : Nat}
  for ~qrab: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, ab), ab), io(1n, k, ab)) == k : Nat}
  for ~mla: @y: Nat -> {Nat.is_lt(io(1n, y, a), a) == True{} : Bool}
  for ~mlb: @y: Nat -> {Nat.is_lt(io(1n, y, b), b) == True{} : Bool}
  for ~mlab: @y: Nat -> {Nat.is_lt(io(1n, y, ab), ab) == True{} : Bool}
  for +k: Nat
  {io(1n, k, ab) == Nat.add(Nat.mul(io(1n, io(0n, k, b), a), b), io(1n, k, b)) : Nat}

def mod_digits(io, a, b, ab, sz, qra, qrb, qrab, mla, mlb, mlab, k):
  +q = io(0n, k, b)
  +r = io(1n, k, b)
  +qq = io(0n, q, a)
  +s = io(1n, q, a)
  +x = Nat.add(Nat.mul(s, b), r)
  +h1 = Equal.sym(Nat, Nat.add(Nat.mul(q, b), r), k, qrb(k))
  +h2 = Equal.sym(Nat, Nat.add(Nat.mul(qq, a), s), q, qra(q))
  +m1 = Equal.cong(Nat, Nat, u => Nat.mul(u, b), q, Nat.add(Nat.mul(qq, a), s), h2)
  +m2 = mul_distrib_r(Nat.mul(qq, a), s, b)
  +m3 = Equal.cong(Nat, Nat, u => Nat.add(u, Nat.mul(s, b)), Nat.mul(Nat.mul(qq, a), b), Nat.mul(qq, Nat.mul(a, b)), mul_assoc_nat(qq, a, b))
  +m4 = Equal.cong(Nat, Nat, u => Nat.add(Nat.mul(qq, u), Nat.mul(s, b)), Nat.mul(a, b), ab, Equal.sym(Nat, ab, Nat.mul(a, b), sz))
  +qb = Equal.trans(Nat, Nat.mul(q, b), Nat.mul(Nat.add(Nat.mul(qq, a), s), b), Nat.add(Nat.mul(qq, ab), Nat.mul(s, b)), m1,
    Equal.trans(Nat, Nat.mul(Nat.add(Nat.mul(qq, a), s), b), Nat.add(Nat.mul(Nat.mul(qq, a), b), Nat.mul(s, b)), Nat.add(Nat.mul(qq, ab), Nat.mul(s, b)), m2,
      Equal.trans(Nat, Nat.add(Nat.mul(Nat.mul(qq, a), b), Nat.mul(s, b)), Nat.add(Nat.mul(qq, Nat.mul(a, b)), Nat.mul(s, b)), Nat.add(Nat.mul(qq, ab), Nat.mul(s, b)), m3, m4)))
  +h3 = Equal.cong(Nat, Nat, u => Nat.add(u, r), Nat.mul(q, b), Nat.add(Nat.mul(qq, ab), Nat.mul(s, b)), qb)
  +h4 = Equal.trans(Nat, k, Nat.add(Nat.mul(q, b), r), Nat.add(Nat.add(Nat.mul(qq, ab), Nat.mul(s, b)), r), h1, h3)
  +h5 = Equal.trans(Nat, k, Nat.add(Nat.add(Nat.mul(qq, ab), Nat.mul(s, b)), r), Nat.add(Nat.mul(qq, ab), x), h4, add_assoc_nat(Nat.mul(qq, ab), Nat.mul(s, b), r))
  +lt0 = digit_lt(s, r, a, b, mla(q), mlb(k))
  +lt = Equal.trans(Bool, Nat.is_lt(x, ab), Nat.is_lt(x, Nat.mul(a, b)), True{}, Equal.cong(Nat, Bool, u => Nat.is_lt(x, u), ab, Nat.mul(a, b), sz), lt0)
  +at = Equal.cong(Nat, Nat, u => io(1n, u, ab), k, Nat.add(Nat.mul(qq, ab), x), h5)
  Equal.trans(Nat, io(1n, k, ab), io(1n, Nat.add(Nat.mul(qq, ab), x), ab), x, at, digit_rem(~io, ~ab, ~qrab, ~mlab, qq, x, lt))

law mod_quot_digit:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~a: Nat
  for ~b: Nat
  for ~ab: Nat
  for ~sz: {ab == Nat.mul(a, b) : Nat}
  for ~qra: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, a), a), io(1n, k, a)) == k : Nat}
  for ~qrb: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, b), b), io(1n, k, b)) == k : Nat}
  for ~qrab: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, ab), ab), io(1n, k, ab)) == k : Nat}
  for ~mla: @y: Nat -> {Nat.is_lt(io(1n, y, a), a) == True{} : Bool}
  for ~mlb: @y: Nat -> {Nat.is_lt(io(1n, y, b), b) == True{} : Bool}
  for ~mlab: @y: Nat -> {Nat.is_lt(io(1n, y, ab), ab) == True{} : Bool}
  for +k: Nat
  {io(0n, io(1n, k, ab), b) == io(1n, io(0n, k, b), a) : Nat}

def mod_quot_digit(io, a, b, ab, sz, qra, qrb, qrab, mla, mlb, mlab, k):
  +s = io(1n, io(0n, k, b), a)
  +x = Nat.add(Nat.mul(s, b), io(1n, k, b))
  Equal.trans(Nat, io(0n, io(1n, k, ab), b), io(0n, x, b), s,
    Equal.cong(Nat, Nat, u => io(0n, u, b), io(1n, k, ab), x, mod_digits(~io, ~a, ~b, ~ab, ~sz, ~qra, ~qrb, ~qrab, ~mla, ~mlb, ~mlab, k)),
    digit_quot(~io, ~b, ~qrb, ~mlb, s, io(1n, k, b), mlb(k)))

law mod_rem_digit:
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~a: Nat
  for ~b: Nat
  for ~ab: Nat
  for ~sz: {ab == Nat.mul(a, b) : Nat}
  for ~qra: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, a), a), io(1n, k, a)) == k : Nat}
  for ~qrb: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, b), b), io(1n, k, b)) == k : Nat}
  for ~qrab: @k: Nat -> {Nat.add(Nat.mul(io(0n, k, ab), ab), io(1n, k, ab)) == k : Nat}
  for ~mla: @y: Nat -> {Nat.is_lt(io(1n, y, a), a) == True{} : Bool}
  for ~mlb: @y: Nat -> {Nat.is_lt(io(1n, y, b), b) == True{} : Bool}
  for ~mlab: @y: Nat -> {Nat.is_lt(io(1n, y, ab), ab) == True{} : Bool}
  for +k: Nat
  {io(1n, io(1n, k, ab), b) == io(1n, k, b) : Nat}

def mod_rem_digit(io, a, b, ab, sz, qra, qrb, qrab, mla, mlb, mlab, k):
  +s = io(1n, io(0n, k, b), a)
  +x = Nat.add(Nat.mul(s, b), io(1n, k, b))
  Equal.trans(Nat, io(1n, io(1n, k, ab), b), io(1n, x, b), io(1n, k, b),
    Equal.cong(Nat, Nat, u => io(1n, u, b), io(1n, k, ab), x, mod_digits(~io, ~a, ~b, ~ab, ~sz, ~qra, ~qrb, ~qrab, ~mla, ~mlb, ~mlab, k)),
    digit_rem(~io, ~b, ~qrb, ~mlb, s, io(1n, k, b), mlb(k)))
