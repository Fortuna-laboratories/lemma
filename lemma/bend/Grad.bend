# The gradient rules, proved once for every expression.
#
# `tangent` is the definition of the derivative of one expression of the flat
# IR (Kernel.bend): the forward rules. It is trusted in the sense that it is
# what "derivative" means here: the derivative of a sum is the sum of the
# derivatives, of a product a'b + ab', of f(x) it is f'(x) x' with f' from
# `slope`, and a reduction or a choice is differentiated term by term.
# Nothing over an abstract ring can prove exp' = exp; relu'(0) = 0 is part of
# the table. `h` is the derivative of each input and `dlook` of each tensor
# defined earlier, both arbitrary.
#
# `back` is what `lemma/grad.py` computes: `adjoints(e, seed)` walks the
# expression pushing a seed down to every read, and the gradient a read
# receives is its pushed seed. `back` is the sum over the reads `adjoints`
# finds of pushed seed times the read's derivative, written with the same
# case analysis as `adjoints`, rule for rule.
#
# `reverse` is the theorem: for every expression, seed and index values,
#     seed * tangent(e)  ==  back(e, seed).
# Each case of its proof is one rule of `adjoints`. It is proved by induction
# on the expression, and it uses nothing but the commutative ring laws. It is
# about expressions without a maximum: lemma does not differentiate one
# (grad.py raises), and both `tangent` and `back` are zero there by fiat.
#
# `scatter` is the rule of `grad._contribution` for one axis: the gradient a
# read at index e(s) sends to element a is the sum over s of [e(s) == a] f(s),
# and pairing that with any tensor d gives the sum over s of f(s) d(e(s)). Its
# premise is that e(s) is inside the axis for every s, which a label lookup
# and a constant index satisfy.
#
# Not proved here, once for all: a read over several axes at a time, an index
# in bounds only while the loop variable is in range, and the composition
# over a program's definitions (the walk from the loss to the parameters and
# the adding up of several reads). `lemma/gradproof.py` derives those per
# loss, in the test suite.
import Base
import ./Prelude.bend as P
import ./Kernel.bend as K
import ./Lemmas.bend as Lem
import ./GradLemmas.bend as GL

# The derivative table: f'(x) for the function with this code.
# 0 exp, 1 log, 2 recip, 3 sqrt, 4 relu, 5 step. `half` is the constant 1/2.
def slope(~R: Data, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R, ~half: R, +code: Nat, +x: R) -> R:
  match code:
    case 0n: fn(0n, x)
    case 1n: fn(2n, x)
    case 2n: neg(mul(fn(2n, x), fn(2n, x)))
    case 3n: mul(half, fn(2n, fn(3n, x)))
    case 4n: fn(5n, x)
    case 5n+rest: c(0n)

# The forward rules. A maximum has no rule here: lemma does not differentiate one.
def tangent(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, ~half: R, ~look: Nat -> +List<Nat> -> R, ~dlook: Nat -> +List<Nat> -> R, ~h: Nat -> +List<Nat> -> R, +e: K.Exp, +env: +List<Nat>) -> R:
  match e:
    case K.Const{id}: c(0n)
    case K.Input{id, at}: h(id, K.indices(~ix, ~io, ~n, at, env))
    case K.Local{back, at}: dlook(back, K.indices(~ix, ~io, ~n, at, env))
    case K.Add{a, b}: add(tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env), tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, env))
    case K.Mul{a, b}:
      add(mul(tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env), K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, b, env)), mul(K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env), tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, env)))
    case K.Neg{a}: neg(tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env))
    case K.Fn{code, a}: mul(slope(~R, ~mul, ~neg, ~fn, ~c, ~half, code, K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env)), tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env))
    case K.Sum{size, init, body}:
      P.sum(~R, ~add, ~(tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, init, env)), ~(+v => tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, v <> env)), K.index(~ix, ~io, ~n, size, env))
    case K.Max{size, init, body}: c(0n)
    case K.Sel{i, j, a, b}:
      P.sel(~R, Nat.is_eq(K.index(~ix, ~io, ~n, i, env), K.index(~ix, ~io, ~n, j, env)), tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env), tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, env))

# The reverse rules of `grad.adjoints`, one case each.
def back(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R, ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, ~half: R, ~look: Nat -> +List<Nat> -> R, ~dlook: Nat -> +List<Nat> -> R, ~h: Nat -> +List<Nat> -> R, +e: K.Exp, +seed: R, +env: +List<Nat>) -> R:
  match e:
    case K.Const{id}: c(0n)
    case K.Input{id, at}: mul(seed, h(id, K.indices(~ix, ~io, ~n, at, env)))
    case K.Local{back, at}: mul(seed, dlook(back, K.indices(~ix, ~io, ~n, at, env)))
    case K.Add{a, b}: add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, seed, env), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, seed, env))
    case K.Mul{a, b}:
      add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, mul(seed, K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, b, env)), env), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, mul(seed, K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env)), env))
    case K.Neg{a}: back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, neg(seed), env)
    case K.Fn{code, a}: back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, mul(seed, slope(~R, ~mul, ~neg, ~fn, ~c, ~half, code, K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env))), env)
    case K.Sum{size, init, body}:
      add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, init, seed, env),
          P.sum(~R, ~add, ~(c(0n)), ~(+v => back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, seed, v <> env)), K.index(~ix, ~io, ~n, size, env)))
    case K.Max{size, init, body}: c(0n)
    case K.Sel{i, j, a, b}:
      add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, P.sel(~R, Nat.is_eq(K.index(~ix, ~io, ~n, i, env), K.index(~ix, ~io, ~n, j, env)), seed, c(0n)), env),
          back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, P.sel(~R, Nat.is_eq(K.index(~ix, ~io, ~n, i, env), K.index(~ix, ~io, ~n, j, env)), c(0n), seed), env))

law mul_swap:
  for ~R: Data
  for ~mul: R -> R -> R
  for ~assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for +s: R
  for +x: R
  for +y: R
  {mul(s, mul(x, y)) == mul(mul(s, y), x) : R}

def mul_swap(R, mul, assoc, comm, s, x, y):
  Equal.trans(R, mul(s, mul(x, y)), mul(s, mul(y, x)), mul(mul(s, y), x),
    Equal.cong(R, R, u => mul(s, u), mul(x, y), mul(y, x), comm(x, y)),
    Equal.sym(R, mul(mul(s, y), x), mul(s, mul(y, x)), assoc(s, y, x)))

law neg_swap:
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
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for +s: R
  for +x: R
  {mul(s, neg(x)) == mul(neg(s), x) : R}

def neg_swap(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, comm, s, x):
  Equal.trans(R, mul(s, neg(x)), neg(mul(s, x)), mul(neg(s), x),
    Lem.mul_neg(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~distrib, s, x),
    Equal.trans(R, neg(mul(s, x)), neg(mul(x, s)), mul(neg(s), x),
      Equal.cong(R, R, u => neg(u), mul(s, x), mul(x, s), comm(s, x)),
      Equal.trans(R, neg(mul(x, s)), mul(x, neg(s)), mul(neg(s), x),
        Equal.sym(R, mul(x, neg(s)), neg(mul(x, s)),
          Lem.mul_neg(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~distrib, x, s)),
        comm(x, neg(s)))))

# Two equalities, added.
law both:
  for ~R: Data
  for ~add: R -> R -> R
  for +a: R
  for +a2: R
  for +b: R
  for +b2: R
  for +p: {a == a2 : R}
  for +q: {b == b2 : R}
  {add(a, b) == add(a2, b2) : R}

def both(R, add, a, a2, b, b2, p, q):
  Equal.trans(R, add(a, b), add(a2, b), add(a2, b2),
    Equal.cong(R, R, u => add(u, b), a, a2, p),
    Equal.cong(R, R, u => add(a2, u), b, b2, q))

# The theorem: pushing a seed down an expression by the reverse rules gives
# the seed times the expression's derivative.
law reverse:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> +List<Nat> -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~half: R
  for ~look: Nat -> +List<Nat> -> R
  for ~dlook: Nat -> +List<Nat> -> R
  for ~h: Nat -> +List<Nat> -> R
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for +e: K.Exp
  for +seed: R
  for +env: +List<Nat>
  {mul(seed, tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, e, env)) == back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, e, seed, env) : R}

def reverse(R, add, mul, neg, fn, c, t, ix, io, n, half, look, dlook, h, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, distrib, e, seed, env):
  match e:
    case K.Const{id}:
      Lem.mul_zero(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib, seed)
    case K.Input{id, at}: {==}
    case K.Local{back, at}: {==}
    case K.Add{a, b}:
      +da = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env)
      +db = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, env)
      Equal.trans(R, mul(seed, add(da, db)), add(mul(seed, da), mul(seed, db)), add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, seed, env), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, seed, env)),
        distrib(seed, da, db),
        both(~R, ~add, mul(seed, da), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, seed, env), mul(seed, db), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, seed, env),
          reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, a, seed, env), reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, b, seed, env)))
    case K.Mul{a, b}:
      +xa = K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env)
      +xb = K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, b, env)
      +da = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env)
      +db = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, env)
      Equal.trans(R, mul(seed, add(mul(da, xb), mul(xa, db))), add(mul(seed, mul(da, xb)), mul(seed, mul(xa, db))),
          add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, mul(seed, xb), env), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, mul(seed, xa), env)),
        distrib(seed, mul(da, xb), mul(xa, db)),
        both(~R, ~add, mul(seed, mul(da, xb)), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, mul(seed, xb), env), mul(seed, mul(xa, db)), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, mul(seed, xa), env),
          Equal.trans(R, mul(seed, mul(da, xb)), mul(mul(seed, xb), da), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, mul(seed, xb), env),
            mul_swap(~R, ~mul, ~mul_assoc, ~mul_comm, seed, da, xb),
            reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, a, mul(seed, xb), env)),
          Equal.trans(R, mul(seed, mul(xa, db)), mul(mul(seed, xa), db), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, mul(seed, xa), env),
            Equal.sym(R, mul(mul(seed, xa), db), mul(seed, mul(xa, db)), mul_assoc(seed, xa, db)),
            reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, b, mul(seed, xa), env))))
    case K.Neg{a}:
      +da = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env)
      Equal.trans(R, mul(seed, neg(da)), mul(neg(seed), da), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, neg(seed), env),
        neg_swap(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~distrib, ~mul_comm, seed, da),
        reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, a, neg(seed), env))
    case K.Fn{code, a}:
      +da = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env)
      +sl = slope(~R, ~mul, ~neg, ~fn, ~c, ~half, code, K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env))
      Equal.trans(R, mul(seed, mul(sl, da)), mul(mul(seed, sl), da), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, mul(seed, sl), env),
        Equal.sym(R, mul(mul(seed, sl), da), mul(seed, mul(sl, da)), mul_assoc(seed, sl, da)),
        reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, a, mul(seed, sl), env))
    case K.Sum{size, init, body}:
      +di = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, init, env)
      +m = K.index(~ix, ~io, ~n, size, env)
      Equal.trans(R,
        mul(seed, P.sum(~R, ~add, ~di, ~(+v => tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, v <> env)), m)),
        add(mul(seed, di), P.sum(~R, ~add, ~(c(0n)), ~(+v => mul(seed, tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, v <> env))), m)),
        add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, init, seed, env), P.sum(~R, ~add, ~(c(0n)), ~(+v => back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, seed, v <> env)), m)),
        GL.scal_sum_init(~R, ~add, ~mul, ~(c(0n)), ~add_assoc, ~add_zero, ~distrib, ~seed, ~di,
          ~(+v => tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, v <> env)), m),
        both(~R, ~add, mul(seed, di), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, init, seed, env),
          P.sum(~R, ~add, ~(c(0n)), ~(+v => mul(seed, tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, v <> env))), m),
          P.sum(~R, ~add, ~(c(0n)), ~(+v => back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, seed, v <> env)), m),
          reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, init, seed, env),
          Lem.sum_cong(~R, ~add, ~(c(0n)), ~(+v => mul(seed, tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, v <> env))),
            ~(+v => back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, body, seed, v <> env)),
            ~(+v => reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, body, seed, v <> env)), m)))
    case K.Max{size, init, body}:
      Lem.mul_zero(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_zero, ~add_neg, ~distrib, seed)
    case K.Sel{i, j, a, b}:
      +da = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, env)
      +db = tangent(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, env)
      +hit = Nat.is_eq(K.index(~ix, ~io, ~n, i, env), K.index(~ix, ~io, ~n, j, env))
      Equal.trans(R, mul(seed, P.sel(~R, hit, da, db)),
        add(mul(P.sel(~R, hit, seed, c(0n)), da), mul(P.sel(~R, hit, c(0n), seed), db)),
        add(back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, P.sel(~R, hit, seed, c(0n)), env), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, P.sel(~R, hit, c(0n), seed), env)),
        GL.sel_split(~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~distrib, ~mul_comm,
          seed, da, db, hit),
        both(~R, ~add, mul(P.sel(~R, hit, seed, c(0n)), da), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, a, P.sel(~R, hit, seed, c(0n)), env),
          mul(P.sel(~R, hit, c(0n), seed), db), back(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, b, P.sel(~R, hit, c(0n), seed), env),
          reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, a, P.sel(~R, hit, seed, c(0n)), env), reverse(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~distrib, b, P.sel(~R, hit, c(0n), seed), env)))

# The scatter rule of `grad._contribution`, for one axis. A read at index e(s),
# weighted f(s), sends to element a the sum over s of [e(s) == a] f(s). Paired
# with any tensor d over that axis, this is the sum over s of f(s) d(e(s)): each
# read's weight meets exactly the element it read, when that element exists.
law scatter:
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
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~f: @+s: Nat -> R
  for ~e: @+s: Nat -> Nat
  for ~d: @+a: Nat -> R
  for ~n: Nat
  for ~inside: @+s: Nat -> {Nat.is_lt(e(s), n) == True{} : Bool}
  for +m: Nat
  {P.sum(~R, ~add, ~zero, ~(+a => mul(P.sum(~R, ~add, ~zero, ~(+s => P.sel(~R, Nat.is_eq(e(s), a), f(s), zero)), m), d(a))), n) == P.sum(~R, ~add, ~zero, ~(+s => mul(f(s), d(e(s)))), m) : R}

def scatter(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, mul_comm, f, e, d, n, inside, m):
  Equal.trans(R, P.sum(~R, ~add, ~zero, ~(+a => mul(P.sum(~R, ~add, ~zero, ~(+s => P.sel(~R, Nat.is_eq(e(s), a), f(s), zero)), m), d(a))), n), P.sum(~R, ~add, ~zero, ~(+a => P.sum(~R, ~add, ~zero, ~(+s => mul(P.sel(~R, Nat.is_eq(e(s), a), f(s), zero), d(a))), m)), n), P.sum(~R, ~add, ~zero, ~(+s => mul(f(s), d(e(s)))), m),
    Lem.sum_cong(~R, ~add, ~zero, ~(+a => mul(P.sum(~R, ~add, ~zero, ~(+s => P.sel(~R, Nat.is_eq(e(s), a), f(s), zero)), m), d(a))), ~(+a => P.sum(~R, ~add, ~zero, ~(+s => mul(P.sel(~R, Nat.is_eq(e(s), a), f(s), zero), d(a))), m)),
      ~(+a => GL.sum_scal(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_zero, ~add_neg, ~distrib, ~mul_comm, ~(d(a)), ~(+s => P.sel(~R, Nat.is_eq(e(s), a), f(s), zero)), m)), n),
    Equal.trans(R, P.sum(~R, ~add, ~zero, ~(+a => P.sum(~R, ~add, ~zero, ~(+s => mul(P.sel(~R, Nat.is_eq(e(s), a), f(s), zero), d(a))), m)), n), P.sum(~R, ~add, ~zero, ~(+a => P.sum(~R, ~add, ~zero, ~(+s => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)), m)), n), P.sum(~R, ~add, ~zero, ~(+s => mul(f(s), d(e(s)))), m),
      Lem.sum_cong(~R, ~add, ~zero, ~(+a => P.sum(~R, ~add, ~zero, ~(+s => mul(P.sel(~R, Nat.is_eq(e(s), a), f(s), zero), d(a))), m)),
        ~(+a => P.sum(~R, ~add, ~zero, ~(+s => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)), m)),
        ~(+a => Lem.sum_cong(~R, ~add, ~zero, ~(+s => mul(P.sel(~R, Nat.is_eq(e(s), a), f(s), zero), d(a))),
          ~(+s => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)),
          ~(+s => GL.sel_mul(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_zero, ~add_neg, ~distrib, ~mul_comm, f(s), d(a), Nat.is_eq(e(s), a))), m)), n),
      Equal.trans(R, P.sum(~R, ~add, ~zero, ~(+a => P.sum(~R, ~add, ~zero, ~(+s => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)), m)), n), P.sum(~R, ~add, ~zero, ~(+s => P.sum(~R, ~add, ~zero, ~(+a => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)), n)), m), P.sum(~R, ~add, ~zero, ~(+s => mul(f(s), d(e(s)))), m),
        Lem.sum_swap(~R, ~add, ~zero, ~add_assoc, ~add_comm, ~add_zero,
          ~(+a => +s => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)), n, m),
        Lem.sum_cong(~R, ~add, ~zero, ~(+s => P.sum(~R, ~add, ~zero, ~(+a => P.sel(~R, Nat.is_eq(e(s), a), mul(f(s), d(a)), zero)), n)),
          ~(+s => mul(f(s), d(e(s)))),
          ~(+s => GL.sum_pick(~R, ~add, ~zero, ~(+x => Lem.zero_add(~R, ~add, ~zero, ~add_comm, ~add_zero, x)), ~add_zero,
            ~(+a => mul(f(s), d(a))), e(s), n, inside(s))), m))))
