import Base
import ./Prelude.bend as P
import ./Lemmas.bend as Lem
import ./LAWS.bend as L

law mul_zero:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +x: R
  {mul(x, c(0n)) == c(0n) : R}

def mul_zero(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, x):
  %add_neg(mul(x, c(0n))) : {mul(x, c(0n)) == _ : R}
  %add_zero(c(0n)) : {mul(x, c(0n)) == add(mul(x, _), neg(mul(x, c(0n)))) : R}
  %Equal.sym(R, mul(x, add(c(0n), c(0n))), add(mul(x, c(0n)), mul(x, c(0n))), distrib(x, c(0n), c(0n))) : {mul(x, c(0n)) == add(_, neg(mul(x, c(0n)))) : R}
  %Equal.sym(R, add(add(mul(x, c(0n)), mul(x, c(0n))), neg(mul(x, c(0n)))), add(mul(x, c(0n)), add(mul(x, c(0n)), neg(mul(x, c(0n))))), add_assoc(mul(x, c(0n)), mul(x, c(0n)), neg(mul(x, c(0n))))) : {mul(x, c(0n)) == _ : R}
  %Equal.sym(R, add(mul(x, c(0n)), neg(mul(x, c(0n)))), c(0n), add_neg(mul(x, c(0n)))) : {mul(x, c(0n)) == add(mul(x, c(0n)), _) : R}
  %Equal.sym(R, add(mul(x, c(0n)), c(0n)), mul(x, c(0n)), add_zero(mul(x, c(0n)))) : {mul(x, c(0n)) == _ : R}
  {==}


law mul_neg:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +x: R
  for +y: R
  {mul(x, neg(y)) == neg(mul(x, y)) : R}

def mul_neg(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, x, y):
  %add_zero(neg(mul(x, y))) : {mul(x, neg(y)) == _ : R}
  %add_comm(c(0n), neg(mul(x, y))) : {mul(x, neg(y)) == _ : R}
  %mul_zero(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, x) : {mul(x, neg(y)) == add(_, neg(mul(x, y))) : R}
  %add_neg(y) : {mul(x, neg(y)) == add(mul(x, _), neg(mul(x, y))) : R}
  %Equal.sym(R, mul(x, add(y, neg(y))), add(mul(x, y), mul(x, neg(y))), distrib(x, y, neg(y))) : {mul(x, neg(y)) == add(_, neg(mul(x, y))) : R}
  %add_comm(mul(x, neg(y)), mul(x, y)) : {mul(x, neg(y)) == add(_, neg(mul(x, y))) : R}
  %Equal.sym(R, add(add(mul(x, neg(y)), mul(x, y)), neg(mul(x, y))), add(mul(x, neg(y)), add(mul(x, y), neg(mul(x, y)))), add_assoc(mul(x, neg(y)), mul(x, y), neg(mul(x, y)))) : {mul(x, neg(y)) == _ : R}
  %Equal.sym(R, add(mul(x, y), neg(mul(x, y))), c(0n), add_neg(mul(x, y))) : {mul(x, neg(y)) == add(mul(x, neg(y)), _) : R}
  %Equal.sym(R, add(mul(x, neg(y)), c(0n)), mul(x, neg(y)), add_zero(mul(x, neg(y)))) : {mul(x, neg(y)) == _ : R}
  {==}


law w_upd:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +w: R
  for +m: R
  for +r: R
  for +q: R
  for +l: R
  {add(w, neg(mul(mul(mul(m, r), q), l))) == add(w, mul(mul(m, neg(mul(r, l))), q)) : R}

def w_upd(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, w, m, r, q, l):
  %Equal.sym(R, mul(mul(mul(m, r), q), l), mul(mul(m, r), mul(q, l)), mul_assoc(mul(m, r), q, l)) : {add(w, neg(_)) == add(w, mul(mul(m, neg(mul(r, l))), q)) : R}
  %Equal.sym(R, mul(q, l), mul(l, q), mul_comm(q, l)) : {add(w, neg(mul(mul(m, r), _))) == add(w, mul(mul(m, neg(mul(r, l))), q)) : R}
  %mul_assoc(mul(m, r), l, q) : {add(w, neg(_)) == add(w, mul(mul(m, neg(mul(r, l))), q)) : R}
  %Equal.sym(R, mul(mul(m, r), l), mul(m, mul(r, l)), mul_assoc(m, r, l)) : {add(w, neg(mul(_, q))) == add(w, mul(mul(m, neg(mul(r, l))), q)) : R}
  %Equal.sym(R, mul(mul(m, mul(r, l)), q), mul(q, mul(m, mul(r, l))), mul_comm(mul(m, mul(r, l)), q)) : {add(w, neg(_)) == add(w, mul(mul(m, neg(mul(r, l))), q)) : R}
  %Equal.sym(R, mul(m, neg(mul(r, l))), neg(mul(m, mul(r, l))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, m, mul(r, l))) : {add(w, neg(mul(q, mul(m, mul(r, l))))) == add(w, mul(_, q)) : R}
  %Equal.sym(R, mul(neg(mul(m, mul(r, l))), q), mul(q, neg(mul(m, mul(r, l)))), mul_comm(neg(mul(m, mul(r, l))), q)) : {add(w, neg(mul(q, mul(m, mul(r, l))))) == add(w, _) : R}
  %Equal.sym(R, mul(q, neg(mul(m, mul(r, l)))), neg(mul(q, mul(m, mul(r, l)))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, q, mul(m, mul(r, l)))) : {add(w, neg(mul(q, mul(m, mul(r, l))))) == add(w, _) : R}
  {==}


law zero_add:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +x: R
  {add(c(0n), x) == x : R}

def zero_add(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, x):
  %Equal.sym(R, add(c(0n), x), add(x, c(0n)), add_comm(c(0n), x)) : {_ == x : R}
  %Equal.sym(R, add(x, c(0n)), x, add_zero(x)) : {_ == x : R}
  {==}


law zero_mul:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +x: R
  {mul(c(0n), x) == c(0n) : R}

def zero_mul(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, x):
  %Equal.sym(R, mul(c(0n), x), mul(x, c(0n)), mul_comm(c(0n), x)) : {_ == c(0n) : R}
  %Equal.sym(R, mul(x, c(0n)), c(0n), mul_zero(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, x)) : {_ == c(0n) : R}
  {==}


law one_mul:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +x: R
  {mul(c(1n), x) == x : R}

def one_mul(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, x):
  %Equal.sym(R, mul(c(1n), x), mul(x, c(1n)), mul_comm(c(1n), x)) : {_ == x : R}
  %Equal.sym(R, mul(x, c(1n)), x, mul_one(x)) : {_ == x : R}
  {==}


law sum_init:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for ~f: @+i: Nat -> R
  for +m: Nat
  for +z: R
  {P.sum(~R, ~add, ~(z), ~f, m) == add(P.sum(~R, ~add, ~(c(0n)), ~f, m), z) : R}

def sum_init(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, f, m, z):
  match m:
    case 0n:
      %Equal.sym(R, add(c(0n), z), z, zero_add(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, z)) : {z == _ : R}
      {==}
    case 1n+p:
      %Equal.sym(R, P.sum(~R, ~add, ~(z), ~f, p), add(P.sum(~R, ~add, ~(c(0n)), ~f, p), z), sum_init(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~f, p, z)) : {add(_, f(p)) == add(add(P.sum(~R, ~add, ~(c(0n)), ~f, p), f(p)), z) : R}
      %Equal.sym(R, add(add(P.sum(~R, ~add, ~(c(0n)), ~f, p), z), f(p)), add(P.sum(~R, ~add, ~(c(0n)), ~f, p), add(z, f(p))), add_assoc(P.sum(~R, ~add, ~(c(0n)), ~f, p), z, f(p))) : {_ == add(add(P.sum(~R, ~add, ~(c(0n)), ~f, p), f(p)), z) : R}
      %Equal.sym(R, add(z, f(p)), add(f(p), z), add_comm(z, f(p))) : {add(P.sum(~R, ~add, ~(c(0n)), ~f, p), _) == add(add(P.sum(~R, ~add, ~(c(0n)), ~f, p), f(p)), z) : R}
      %add_assoc(P.sum(~R, ~add, ~(c(0n)), ~f, p), f(p), z) : {_ == add(add(P.sum(~R, ~add, ~(c(0n)), ~f, p), f(p)), z) : R}
      {==}


law sum_cong:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~h: @+i: Nat -> {f(i) == g(i) : R}
  for +m: Nat
  for +z: R
  {P.sum(~R, ~add, ~(z), ~f, m) == P.sum(~R, ~add, ~(z), ~g, m) : R}

def sum_cong(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, f, g, h, m, z):
  match m:
    case 0n:
      {==}
    case 1n+p:
      %sum_cong(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~f, ~g, ~h, p, z) : {add(P.sum(~R, ~add, ~(z), ~f, p), f(p)) == add(_, g(p)) : R}
      %h(p) : {add(P.sum(~R, ~add, ~(z), ~f, p), f(p)) == add(P.sum(~R, ~add, ~(z), ~f, p), _) : R}
      {==}


law pos_sum:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for ~f: @+i: Nat -> R
  for ~hp: @+i: Nat -> Pos(f(i))
  for +p: Nat
  Pos(P.sum(~R, ~add, ~(c(0n)), ~f, 1n+p))

def pos_sum(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, f, hp, p):
  match p:
    case 0n:
      %Equal.sym(R, add(c(0n), f(0n)), f(0n), zero_add(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, f(0n))) : Pos(_)
      hp(0n)
    case 1n+q:
      pos_add(P.sum(~R, ~add, ~(c(0n)), ~f, 1n+q), f(1n+q), pos_sum(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~f, ~hp, q), hp(1n+q))


law lt_zero:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +y: Nat
  {Nat.is_lt(y, 0n) == False{} : Bool}

def lt_zero(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, y):
  match y:
    case 0n:
      {==}
    case 1n+q:
      {==}


law sel_step:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +y: Nat
  for +p: Nat
  for +k: R
  for +A: R
  {add(P.sel(~R, Nat.is_lt(y, p), mul(k, A), c(0n)), mul(P.sel(~R, Nat.is_eq(y, p), k, c(0n)), A)) == P.sel(~R, Nat.is_lt(y, 1n+p), mul(k, A), c(0n)) : R}

def sel_step(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, y, p, k, A):
  match y p:
    case 0n 0n:
      zero_add(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, mul(k, A))
    case 0n 1n+pp:
      %Equal.sym(R, mul(c(0n), A), c(0n), zero_mul(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, A)) : {add(mul(k, A), _) == mul(k, A) : R}
      %Equal.sym(R, add(mul(k, A), c(0n)), mul(k, A), add_zero(mul(k, A))) : {_ == mul(k, A) : R}
      {==}
    case 1n+yp 0n:
      %Equal.sym(Bool, Nat.is_lt(yp, 0n), False{}, lt_zero(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, yp)) : {add(c(0n), mul(c(0n), A)) == P.sel(~R, _, mul(k, A), c(0n)) : R}
      %Equal.sym(R, mul(c(0n), A), c(0n), zero_mul(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, A)) : {add(c(0n), _) == c(0n) : R}
      %Equal.sym(R, add(c(0n), c(0n)), c(0n), add_zero(c(0n))) : {_ == c(0n) : R}
      {==}
    case 1n+yp 1n+pp:
      sel_step(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, yp, pp, k, A)


law sum_sel:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +m: Nat
  for +y: Nat
  for +k: R
  for +A: R
  {P.sum(~R, ~add, ~(c(0n)), ~(+j => mul(P.sel(~R, Nat.is_eq(y, j), k, c(0n)), A)), m) == P.sel(~R, Nat.is_lt(y, m), mul(k, A), c(0n)) : R}

def sum_sel(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, m, y, k, A):
  match m:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(y, 0n), False{}, lt_zero(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, y)) : {c(0n) == P.sel(~R, _, mul(k, A), c(0n)) : R}
      {==}
    case 1n+p:
      %Equal.sym(R, P.sum(~R, ~add, ~(c(0n)), ~(+j => mul(P.sel(~R, Nat.is_eq(y, j), k, c(0n)), A)), p), P.sel(~R, Nat.is_lt(y, p), mul(k, A), c(0n)), sum_sel(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, p, y, k, A)) : {add(_, mul(P.sel(~R, Nat.is_eq(y, p), k, c(0n)), A)) == P.sel(~R, Nat.is_lt(y, 1n+p), mul(k, A), c(0n)) : R}
      sel_step(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, y, p, k, A)


law pos_Z:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +v0: Nat
  Pos(P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))

def pos_Z(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  %Equal.sym(Nat, n(1n), 1n+np(1n), n_succ(1n)) : Pos(P.sum(~R, ~add, ~(c(0n)), ~(+j => fn(0n, t(17n, v0, j, 0n, 0n))), _))
  pos_sum(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~(+j => fn(0n, t(17n, v0, j, 0n, 0n))), ~(+j => pos_exp(t(17n, v0, j, 0n, 0n))), np(1n))


law t19_term:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +s: R
  for +E: R
  for +Z: R
  for pe: Pos(E)
  for pz: Pos(Z)
  {mul(mul(s, fn(2n, mul(E, fn(2n, Z)))), mul(E, neg(mul(fn(2n, Z), fn(2n, Z))))) == mul(s, neg(fn(2n, Z))) : R}

def t19_term(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, s, E, Z, pe, pz):
  %Equal.sym(R, fn(2n, mul(E, fn(2n, Z))), mul(fn(2n, E), fn(2n, fn(2n, Z))), recip_mul(E, fn(2n, Z))) : {mul(mul(s, _), mul(E, neg(mul(fn(2n, Z), fn(2n, Z))))) == mul(s, neg(fn(2n, Z))) : R}
  %Equal.sym(R, fn(2n, fn(2n, Z)), Z, recip_recip(Z)) : {mul(mul(s, mul(fn(2n, E), _)), mul(E, neg(mul(fn(2n, Z), fn(2n, Z))))) == mul(s, neg(fn(2n, Z))) : R}
  %Equal.sym(R, mul(E, neg(mul(fn(2n, Z), fn(2n, Z)))), neg(mul(E, mul(fn(2n, Z), fn(2n, Z)))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, E, mul(fn(2n, Z), fn(2n, Z)))) : {mul(mul(s, mul(fn(2n, E), Z)), _) == mul(s, neg(fn(2n, Z))) : R}
  %Equal.sym(R, mul(mul(s, mul(fn(2n, E), Z)), neg(mul(E, mul(fn(2n, Z), fn(2n, Z))))), neg(mul(mul(s, mul(fn(2n, E), Z)), mul(E, mul(fn(2n, Z), fn(2n, Z))))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, mul(s, mul(fn(2n, E), Z)), mul(E, mul(fn(2n, Z), fn(2n, Z))))) : {_ == mul(s, neg(fn(2n, Z))) : R}
  %Equal.sym(R, mul(s, neg(fn(2n, Z))), neg(mul(s, fn(2n, Z))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, s, fn(2n, Z))) : {neg(mul(mul(s, mul(fn(2n, E), Z)), mul(E, mul(fn(2n, Z), fn(2n, Z))))) == _ : R}
  %Equal.sym(R, mul(mul(s, mul(fn(2n, E), Z)), mul(E, mul(fn(2n, Z), fn(2n, Z)))), mul(s, mul(mul(fn(2n, E), Z), mul(E, mul(fn(2n, Z), fn(2n, Z))))), mul_assoc(s, mul(fn(2n, E), Z), mul(E, mul(fn(2n, Z), fn(2n, Z))))) : {neg(_) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(fn(2n, E), Z), mul(Z, fn(2n, E)), mul_comm(fn(2n, E), Z)) : {neg(mul(s, mul(_, mul(E, mul(fn(2n, Z), fn(2n, Z)))))) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(mul(Z, fn(2n, E)), mul(E, mul(fn(2n, Z), fn(2n, Z)))), mul(Z, mul(fn(2n, E), mul(E, mul(fn(2n, Z), fn(2n, Z))))), mul_assoc(Z, fn(2n, E), mul(E, mul(fn(2n, Z), fn(2n, Z))))) : {neg(mul(s, _)) == neg(mul(s, fn(2n, Z))) : R}
  %mul_assoc(fn(2n, E), E, mul(fn(2n, Z), fn(2n, Z))) : {neg(mul(s, mul(Z, _))) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(fn(2n, E), E), mul(E, fn(2n, E)), mul_comm(fn(2n, E), E)) : {neg(mul(s, mul(Z, mul(_, mul(fn(2n, Z), fn(2n, Z)))))) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(E, fn(2n, E)), c(1n), recip_cancel(E, pe)) : {neg(mul(s, mul(Z, mul(_, mul(fn(2n, Z), fn(2n, Z)))))) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(c(1n), mul(fn(2n, Z), fn(2n, Z))), mul(fn(2n, Z), fn(2n, Z)), one_mul(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, mul(fn(2n, Z), fn(2n, Z)))) : {neg(mul(s, mul(Z, _))) == neg(mul(s, fn(2n, Z))) : R}
  %mul_assoc(Z, fn(2n, Z), fn(2n, Z)) : {neg(mul(s, _)) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(Z, fn(2n, Z)), c(1n), recip_cancel(Z, pz)) : {neg(mul(s, mul(_, fn(2n, Z)))) == neg(mul(s, fn(2n, Z))) : R}
  %Equal.sym(R, mul(c(1n), fn(2n, Z)), fn(2n, Z), one_mul(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, fn(2n, Z))) : {neg(mul(s, _)) == neg(mul(s, fn(2n, Z))) : R}
  {==}


law t23_fin:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +bb: Bool
  for +k: R
  for +E: R
  for +Z: R
  for pe: Pos(E)
  for pz: Pos(Z)
  {mul(add(mul(mul(P.sel(~R, bb, k, c(0n)), fn(2n, mul(E, fn(2n, Z)))), fn(2n, Z)), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(P.sel(~R, bb, c(1n), c(0n)), neg(mul(E, fn(2n, Z))))) : R}

def t23_fin(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, bb, k, E, Z, pe, pz):
  match bb:
    case True{}:
      %Equal.sym(R, fn(2n, mul(E, fn(2n, Z))), mul(fn(2n, E), fn(2n, fn(2n, Z))), recip_mul(E, fn(2n, Z))) : {mul(add(mul(mul(k, _), fn(2n, Z)), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, fn(2n, fn(2n, Z)), Z, recip_recip(Z)) : {mul(add(mul(mul(k, mul(fn(2n, E), _)), fn(2n, Z)), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(mul(k, mul(fn(2n, E), Z)), fn(2n, Z)), mul(k, mul(mul(fn(2n, E), Z), fn(2n, Z))), mul_assoc(k, mul(fn(2n, E), Z), fn(2n, Z))) : {mul(add(_, mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(mul(fn(2n, E), Z), fn(2n, Z)), mul(fn(2n, E), mul(Z, fn(2n, Z))), mul_assoc(fn(2n, E), Z, fn(2n, Z))) : {mul(add(mul(k, _), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(Z, fn(2n, Z)), c(1n), recip_cancel(Z, pz)) : {mul(add(mul(k, mul(fn(2n, E), _)), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(fn(2n, E), c(1n)), fn(2n, E), mul_one(fn(2n, E))) : {mul(add(mul(k, _), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %distrib(k, fn(2n, E), neg(fn(2n, Z))) : {mul(_, E) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(mul(k, add(fn(2n, E), neg(fn(2n, Z)))), E), mul(k, mul(add(fn(2n, E), neg(fn(2n, Z))), E)), mul_assoc(k, add(fn(2n, E), neg(fn(2n, Z))), E)) : {_ == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(add(fn(2n, E), neg(fn(2n, Z))), E), mul(E, add(fn(2n, E), neg(fn(2n, Z)))), mul_comm(add(fn(2n, E), neg(fn(2n, Z))), E)) : {mul(k, _) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(E, add(fn(2n, E), neg(fn(2n, Z)))), add(mul(E, fn(2n, E)), mul(E, neg(fn(2n, Z)))), distrib(E, fn(2n, E), neg(fn(2n, Z)))) : {mul(k, _) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(E, fn(2n, E)), c(1n), recip_cancel(E, pe)) : {mul(k, add(_, mul(E, neg(fn(2n, Z))))) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(E, neg(fn(2n, Z))), neg(mul(E, fn(2n, Z))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, E, fn(2n, Z))) : {mul(k, add(c(1n), _)) == mul(k, add(c(1n), neg(mul(E, fn(2n, Z))))) : R}
      {==}
    case False{}:
      %Equal.sym(R, mul(c(0n), fn(2n, mul(E, fn(2n, Z)))), c(0n), zero_mul(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, fn(2n, mul(E, fn(2n, Z))))) : {mul(add(mul(_, fn(2n, Z)), mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(0n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(c(0n), fn(2n, Z)), c(0n), zero_mul(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, fn(2n, Z))) : {mul(add(_, mul(k, neg(fn(2n, Z)))), E) == mul(k, add(c(0n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, add(c(0n), mul(k, neg(fn(2n, Z)))), mul(k, neg(fn(2n, Z))), zero_add(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, mul(k, neg(fn(2n, Z))))) : {mul(_, E) == mul(k, add(c(0n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(mul(k, neg(fn(2n, Z))), E), mul(k, mul(neg(fn(2n, Z)), E)), mul_assoc(k, neg(fn(2n, Z)), E)) : {_ == mul(k, add(c(0n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(neg(fn(2n, Z)), E), mul(E, neg(fn(2n, Z))), mul_comm(neg(fn(2n, Z)), E)) : {mul(k, _) == mul(k, add(c(0n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, mul(E, neg(fn(2n, Z))), neg(mul(E, fn(2n, Z))), mul_neg(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, E, fn(2n, Z))) : {mul(k, _) == mul(k, add(c(0n), neg(mul(E, fn(2n, Z))))) : R}
      %Equal.sym(R, add(c(0n), neg(mul(E, fn(2n, Z)))), neg(mul(E, fn(2n, Z))), zero_add(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, neg(mul(E, fn(2n, Z))))) : {mul(k, neg(mul(E, fn(2n, Z)))) == mul(k, _) : R}
      {==}


law t19_pt:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +v0: Nat
  for +j: Nat
  {mul(mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), fn(2n, mul(fn(0n, t(17n, v0, j, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), mul(fn(0n, t(17n, v0, j, 0n, 0n)), neg(mul(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))))) == mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))) : R}

def t19_pt(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, j):
  t19_term(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), fn(0n, t(17n, v0, j, 0n, 0n)), P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)), pos_exp(t(17n, v0, j, 0n, 0n)), pos_Z(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, v0))


law log_split:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +a: R
  for +Z: R
  for pz: Pos(Z)
  {fn(1n, mul(fn(0n, a), fn(2n, Z))) == add(a, fn(1n, fn(2n, Z))) : R}

def log_split(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, a, Z, pz):
  %Equal.sym(R, fn(1n, mul(fn(0n, a), fn(2n, Z))), add(fn(1n, fn(0n, a)), fn(1n, fn(2n, Z))), log_mul(fn(0n, a), fn(2n, Z), pos_exp(a), pos_recip(Z, pz))) : {_ == add(a, fn(1n, fn(2n, Z))) : R}
  %Equal.sym(R, fn(1n, fn(0n, a)), a, log_exp(a)) : {add(_, fn(1n, fn(2n, Z))) == add(a, fn(1n, fn(2n, Z))) : R}
  {==}


law ret_pt:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~fn: Nat -> R -> R
  for ~c: Nat -> R
  for ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~ix: Nat -> Nat -> Nat -> Nat
  for ~io: Nat -> Nat -> Nat -> Nat
  for ~n: Nat -> Nat
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, c(0n)) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == c(0n) : R}
  for ~mul_assoc: @x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}
  for ~mul_comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for ~mul_one: @x: R -> {mul(x, c(1n)) == x : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~exp_add: @x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}
  for ~log_exp: @x: R -> {fn(1n, fn(0n, x)) == x : R}
  for ~recip_mul: @x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}
  for ~recip_recip: @x: R -> {fn(2n, fn(2n, x)) == x : R}
  for ~relu_step: @x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}
  for ~Pos: R -> Type
  for ~pos_exp: @x: R -> Pos(fn(0n, x))
  for ~pos_add: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))
  for ~pos_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))
  for ~pos_recip: @x: R -> Pos(x) -> Pos(fn(2n, x))
  for ~recip_cancel: @x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}
  for ~log_mul: @x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}
  for ~np: Nat -> Nat
  for ~n_succ: @i: Nat -> {n(i) == 1n+np(i) : Nat}
  for ~lt_y: @i0: Nat -> @i1: Nat -> {Nat.is_lt(ix(0n, i0, i1), n(1n)) == True{} : Bool}
  for ~sz_784_28_28: {n(4n) == Nat.mul(n(2n), n(2n)) : Nat}
  for +j: Nat
  {fn(1n, mul(fn(0n, t(17n, j, ix(0n, j, 0n), 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+k74ea22 => fn(0n, t(17n, j, k74ea22, 0n, 0n))), n(1n))))) == add(t(17n, j, ix(0n, j, 0n), 0n, 0n), fn(1n, fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+ke16e49 => fn(0n, t(17n, j, ke16e49, 0n, 0n))), n(1n))))) : R}

def ret_pt(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, j):
  log_split(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, t(17n, j, ix(0n, j, 0n), 0n, 0n), P.sum(~R, ~add, ~(c(0n)), ~(+k74ea22 => fn(0n, t(17n, j, k74ea22, 0n, 0n))), n(1n)), pos_Z(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, j))


def L.eq_t2(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  Equal.sym(R, P.sum(~R, ~add, ~(t(2n, v1, 0n, 0n, 0n)), ~(+k0f1d00 => mul(t(4n, v0, 0n, io(0n, k0f1d00, n(2n)), io(1n, k0f1d00, n(2n))), t(3n, v1, k0f1d00, 0n, 0n))), n(4n)), add(P.sum(~R, ~add, ~(c(0n)), ~(+k0f1d00 => mul(t(4n, v0, 0n, io(0n, k0f1d00, n(2n)), io(1n, k0f1d00, n(2n))), t(3n, v1, k0f1d00, 0n, 0n))), n(4n)), t(2n, v1, 0n, 0n, 0n)), sum_init(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~(+j => mul(t(4n, v0, 0n, io(0n, j, n(2n)), io(1n, j, n(2n))), t(3n, v1, j, 0n, 0n))), n(4n), t(2n, v1, 0n, 0n, 0n)))

def L.eq_t5(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  Equal.sym(R, P.sum(~R, ~add, ~(t(0n, v1, 0n, 0n, 0n)), ~(+k4da527 => mul(t(16n, v0, k4da527, 0n, 0n), t(1n, v1, k4da527, 0n, 0n))), n(3n)), add(P.sum(~R, ~add, ~(c(0n)), ~(+k4da527 => mul(t(16n, v0, k4da527, 0n, 0n), t(1n, v1, k4da527, 0n, 0n))), n(3n)), t(0n, v1, 0n, 0n, 0n)), sum_init(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~(+j => mul(t(16n, v0, j, 0n, 0n), t(1n, v1, j, 0n, 0n))), n(3n), t(0n, v1, 0n, 0n, 0n)))

def L.eq_ret(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28):
  %Equal.sym(R, P.sum(~R, ~add, ~(c(0n)), ~(+kf7f9b8 => fn(1n, mul(fn(0n, t(17n, kf7f9b8, ix(0n, kf7f9b8, 0n), 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+k74ea22 => fn(0n, t(17n, kf7f9b8, k74ea22, 0n, 0n))), n(1n)))))), n(0n)), P.sum(~R, ~add, ~(c(0n)), ~(+k0f1876 => add(t(17n, k0f1876, ix(0n, k0f1876, 0n), 0n, 0n), fn(1n, fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+ke16e49 => fn(0n, t(17n, k0f1876, ke16e49, 0n, 0n))), n(1n)))))), n(0n)), sum_cong(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~(+j => fn(1n, mul(fn(0n, t(17n, j, ix(0n, j, 0n), 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+k74ea22 => fn(0n, t(17n, j, k74ea22, 0n, 0n))), n(1n)))))), ~(+j => add(t(17n, j, ix(0n, j, 0n), 0n, 0n), fn(1n, fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+ke16e49 => fn(0n, t(17n, j, ke16e49, 0n, 0n))), n(1n)))))), ~(+j => ret_pt(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, j)), n(0n), c(0n))) : {neg(mul(_, c(6n))) == neg(mul(P.sum(~R, ~add, ~(c(0n)), ~(+k0f1876 => add(t(17n, k0f1876, ix(0n, k0f1876, 0n), 0n, 0n), fn(1n, fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+ke16e49 => fn(0n, t(17n, k0f1876, ke16e49, 0n, 0n))), n(1n)))))), n(0n)), c(6n))) : R}
  {==}

def L.eq_t23(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  %Equal.sym(R, P.sum(~R, ~add, ~(c(0n)), ~(+k87f412 => mul(mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), k87f412), mul(c(2n), c(6n)), c(0n)), fn(2n, mul(fn(0n, t(17n, v0, k87f412, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), mul(fn(0n, t(17n, v0, k87f412, 0n, 0n)), neg(mul(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))))), n(1n)), P.sum(~R, ~add, ~(c(0n)), ~(+j => mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), n(1n)), sum_cong(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, ~(+j => mul(mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), fn(2n, mul(fn(0n, t(17n, v0, j, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), mul(fn(0n, t(17n, v0, j, 0n, 0n)), neg(mul(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))))), ~(+j => mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), ~(+j => t19_pt(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, v0, j)), n(1n), c(0n))) : {mul(add(mul(mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), v1), mul(c(2n), c(6n)), c(0n)), fn(2n, mul(fn(0n, t(17n, v0, v1, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))), _), fn(0n, t(17n, v0, v1, 0n, 0n))) == mul(mul(c(2n), c(6n)), add(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), v1), c(1n), c(0n)), neg(mul(fn(0n, t(17n, v0, v1, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))))) : R}
  %Equal.sym(R, P.sum(~R, ~add, ~(c(0n)), ~(+j => mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), j), mul(c(2n), c(6n)), c(0n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), n(1n)), P.sel(~R, Nat.is_lt(ix(0n, v0, 0n), n(1n)), mul(mul(c(2n), c(6n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))), c(0n)), sum_sel(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, n(1n), ix(0n, v0, 0n), mul(c(2n), c(6n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))) : {mul(add(mul(mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), v1), mul(c(2n), c(6n)), c(0n)), fn(2n, mul(fn(0n, t(17n, v0, v1, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))), _), fn(0n, t(17n, v0, v1, 0n, 0n))) == mul(mul(c(2n), c(6n)), add(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), v1), c(1n), c(0n)), neg(mul(fn(0n, t(17n, v0, v1, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))))) : R}
  %Equal.sym(Bool, Nat.is_lt(ix(0n, v0, 0n), n(1n)), True{}, lt_y(v0, 0n)) : {mul(add(mul(mul(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), v1), mul(c(2n), c(6n)), c(0n)), fn(2n, mul(fn(0n, t(17n, v0, v1, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))))), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)))), P.sel(~R, _, mul(mul(c(2n), c(6n)), neg(fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))), c(0n))), fn(0n, t(17n, v0, v1, 0n, 0n))) == mul(mul(c(2n), c(6n)), add(P.sel(~R, Nat.is_eq(ix(0n, v0, 0n), v1), c(1n), c(0n)), neg(mul(fn(0n, t(17n, v0, v1, 0n, 0n)), fn(2n, P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n))))))) : R}
  t23_fin(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, Nat.is_eq(ix(0n, v0, 0n), v1), mul(c(2n), c(6n)), fn(0n, t(17n, v0, v1, 0n, 0n)), P.sum(~R, ~add, ~(c(0n)), ~(+kc4ab7e => fn(0n, t(17n, v0, kc4ab7e, 0n, 0n))), n(1n)), pos_exp(t(17n, v0, v1, 0n, 0n)), pos_Z(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, v0))

def L.eq_t26(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_t28(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_t56(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_opt_v_0_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_opt_m_0_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_model_l1_weight_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  w_upd(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, t(3n, v0, v1, 0n, 0n), t(28n, v0, v1, 0n, 0n), fn(2n, add(c(1n), neg(t(26n, 0n, 0n, 0n, 0n)))), fn(2n, add(fn(3n, mul(t(27n, v0, v1, 0n, 0n), fn(2n, add(c(1n), neg(t(25n, 0n, 0n, 0n, 0n)))))), c(3n))), c(4n))

def L.eq_opt_v_1_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  {==}

def L.eq_opt_m_1_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  {==}

def L.eq_model_l1_bias_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  w_upd(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, t(2n, v0, 0n, 0n, 0n), t(31n, v0, 0n, 0n, 0n), fn(2n, add(c(1n), neg(t(26n, 0n, 0n, 0n, 0n)))), fn(2n, add(fn(3n, mul(t(30n, v0, 0n, 0n, 0n), fn(2n, add(c(1n), neg(t(25n, 0n, 0n, 0n, 0n)))))), c(3n))), c(4n))

def L.eq_opt_v_2_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_opt_m_2_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  {==}

def L.eq_model_l2_weight_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0, v1):
  w_upd(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, t(1n, v0, v1, 0n, 0n), t(34n, v0, v1, 0n, 0n), fn(2n, add(c(1n), neg(t(26n, 0n, 0n, 0n, 0n)))), fn(2n, add(fn(3n, mul(t(33n, v0, v1, 0n, 0n), fn(2n, add(c(1n), neg(t(25n, 0n, 0n, 0n, 0n)))))), c(3n))), c(4n))

def L.eq_opt_v_3_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  {==}

def L.eq_opt_m_3_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  {==}

def L.eq_model_l2_bias_new(R, add, mul, neg, fn, c, t, ix, io, n, add_assoc, add_comm, add_zero, add_neg, mul_assoc, mul_comm, mul_one, distrib, exp_add, log_exp, recip_mul, recip_recip, relu_step, Pos, pos_exp, pos_add, pos_mul, pos_recip, recip_cancel, log_mul, np, n_succ, lt_y, sz_784_28_28, v0):
  w_upd(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~add_assoc, ~add_comm, ~add_zero, ~add_neg, ~mul_assoc, ~mul_comm, ~mul_one, ~distrib, ~exp_add, ~log_exp, ~recip_mul, ~recip_recip, ~relu_step, ~Pos, ~pos_exp, ~pos_add, ~pos_mul, ~pos_recip, ~recip_cancel, ~log_mul, ~np, ~n_succ, ~lt_y, ~sz_784_28_28, t(0n, v0, 0n, 0n, 0n), t(37n, v0, 0n, 0n, 0n), fn(2n, add(c(1n), neg(t(26n, 0n, 0n, 0n, 0n)))), fn(2n, add(fn(3n, mul(t(36n, v0, 0n, 0n, 0n), fn(2n, add(c(1n), neg(t(25n, 0n, 0n, 0n, 0n)))))), c(3n))), c(4n))
