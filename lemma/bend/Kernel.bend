# The flat tensor IR, as data, and what a program means.
#
# Trusted: the datatypes, `index`, `eval`, `value` and `Holds`. They are the
# definition of the claim the flat gate makes. The laws below them are proved
# here once, for every program.
#
# A program is a stack of definitions, newest first. `Local{back, ..}` reads
# the definition `back` places below the one being evaluated, so a program
# is a DAG in topological order by construction: there is no way to write a
# cycle or a forward reference. `Input{id, ..}` reads a real input tensor.
import Base
import ./Prelude.bend as P

type IExp is Data:
  IVar{k: Nat}                          # index variable: position in the environment
  IZero{}
  ISize{id: Nat}                        # the size n(id)
  IAdd{a: IExp, b: IExp}
  IMul{a: IExp, b: IExp}
  IOp{code: Nat, a: IExp, b: IExp}      # io(code, a, b): 0n is //, 1n is %
  IRead{id: Nat, i0: IExp, i1: IExp}    # an element of an index input

type Exp is Data:
  Const{id: Nat}
  Input{id: Nat, i0: IExp, i1: IExp, i2: IExp, i3: IExp}
  Local{back: Nat, i0: IExp, i1: IExp, i2: IExp, i3: IExp}
  Add{a: Exp, b: Exp}
  Mul{a: Exp, b: Exp}
  Neg{a: Exp}
  Fn{code: Nat, a: Exp}
  Sum{size: IExp, init: Exp, body: Exp}  # binds one index variable in body
  Max{size: IExp, init: Exp, body: Exp}
  Sel{i: IExp, j: IExp, a: Exp, b: Exp}

type Defs is Data:
  End{}
  Def{body: Exp, before: Defs}

def get(env: +List<Nat>, k: Nat) -> Nat:
  match env k:
    case Nil{} k: 0n
    case Con{h, t} 0n: h
    case Con{h, t} 1n+p: get(t, p)

def index(~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          e: IExp, +env: +List<Nat>) -> Nat:
  match e:
    case IVar{k}: get(env, k)
    case IZero{}: 0n
    case ISize{id}: n(id)
    case IAdd{a, b}: Nat.add(index(~ix, ~io, ~n, a, env), index(~ix, ~io, ~n, b, env))
    case IMul{a, b}: Nat.mul(index(~ix, ~io, ~n, a, env), index(~ix, ~io, ~n, b, env))
    case IOp{code, a, b}: io(code, index(~ix, ~io, ~n, a, env), index(~ix, ~io, ~n, b, env))
    case IRead{id, i0, i1}: ix(id, index(~ix, ~io, ~n, i0, env), index(~ix, ~io, ~n, i1, env))

# One element of one definition. `look(back, i0, i1, i2, i3)` is the value of
# the tensor `back` places below. Every other symbol is the abstract real
# model the proofs are stated over.
def eval(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
         ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R, ~ix: Nat -> Nat -> Nat -> Nat,
         ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
         ~look: Nat -> Nat -> Nat -> Nat -> Nat -> R, e: Exp, +env: +List<Nat>) -> R:
  match e:
    case Const{id}: c(id)
    case Input{id, i0, i1, i2, i3}:
      t(id, index(~ix, ~io, ~n, i0, env), index(~ix, ~io, ~n, i1, env),
            index(~ix, ~io, ~n, i2, env), index(~ix, ~io, ~n, i3, env))
    case Local{back, i0, i1, i2, i3}:
      look(back, index(~ix, ~io, ~n, i0, env), index(~ix, ~io, ~n, i1, env),
                 index(~ix, ~io, ~n, i2, env), index(~ix, ~io, ~n, i3, env))
    case Add{a, b}:
      add(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env),
          eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, b, env))
    case Mul{a, b}:
      mul(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env),
          eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, b, env))
    case Neg{a}: neg(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env))
    case Fn{code, a}: fn(code, eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env))
    case Sum{size, init, body}:
      P.sum(~R, ~add, ~(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, init, env)),
            ~(+v => eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, body, v <> env)),
            index(~ix, ~io, ~n, size, env))
    case Max{size, init, body}:
      P.sum(~R, ~(+x => +y => add(y, fn(4n, add(x, neg(y))))),
            ~(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, init, env)),
            ~(+v => eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, body, v <> env)),
            index(~ix, ~io, ~n, size, env))
    case Sel{i, j, a, b}:
      P.sel(~R, Nat.is_eq(index(~ix, ~io, ~n, i, env), index(~ix, ~io, ~n, j, env)),
            eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, a, env),
            eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, b, env))

# What a program computes: element [i0, i1, i2, i3] of the tensor `back`
# places below the top. Each definition is evaluated over the ones before it.
def value(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
          ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R, ~ix: Nat -> Nat -> Nat -> Nat,
          ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          +defs: Defs, back: Nat, +i0: Nat, +i1: Nat, +i2: Nat, +i3: Nat) -> R:
  match defs back:
    case End{} back: c(0n)
    case Def{body, rest} 0n:
      eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n,
           ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, j, a0, a1, a2, a3)),
           body, [i0, i1, i2, i3])
    case Def{body, rest} 1n+j:
      value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, j, i0, i1, i2, i3)

# off + j, by moving successors across.
def shift(off: Nat, j: Nat) -> Nat:
  match off:
    case 0n: j
    case 1n+p: shift(p, 1n+j)

# "The family of tensors d satisfies equation k of the program": d at that
# place equals the definition's body, read over d. `off` counts the
# definitions already passed, so d is indexed from the top of the program.
def Holds(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
          ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R, ~ix: Nat -> Nat -> Nat -> Nat,
          ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          ~d: Nat -> Nat -> Nat -> Nat -> Nat -> R, defs: Defs, k: Nat, +off: Nat) -> Type:
  match defs k:
    case End{} k: Unit
    case Def{body, rest} 0n:
      @+i0: Nat -> @+i1: Nat -> @+i2: Nat -> @+i3: Nat ->
        {d(shift(off, 0n), i0, i1, i2, i3) ==
         eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n,
              ~(+j => +a0 => +a1 => +a2 => +a3 => d(shift(off, 1n+j), a0, a1, a2, a3)),
              body, [i0, i1, i2, i3]) : R}
    case Def{body, rest} 1n+j:
      Holds(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~d, rest, j, 1n+off)

# ---------------------------------------------------------------------------
# Laws. Each is proved below, once, for every program and every real model.
# ---------------------------------------------------------------------------

# A reduction depends only on its start value and its terms.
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

# Law 1, extensionality. An expression's value depends only on the values of
# the tensors it reads: two environments that agree everywhere give the same
# result. This is what lets one tensor stand for another once they are equal.
law ext:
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
  for ~f: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~g: Nat -> Nat -> Nat -> Nat -> Nat -> R
  for ~same: @+j: Nat -> @+a0: Nat -> @+a1: Nat -> @+a2: Nat -> @+a3: Nat ->
      {f(j, a0, a1, a2, a3) == g(j, a0, a1, a2, a3) : R}
  for +e: Exp
  for +env: +List<Nat>
  {eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, e, env) == eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, e, env) : R}

def ext(R, add, mul, neg, fn, c, t, ix, io, n, f, g, same, e, env):
  match e:
    case Const{id}: {==}
    case Input{id, i0, i1, i2, i3}: {==}
    case Local{back, i0, i1, i2, i3}:
      same(back, index(~ix, ~io, ~n, i0, env), index(~ix, ~io, ~n, i1, env), index(~ix, ~io, ~n, i2, env), index(~ix, ~io, ~n, i3, env))
    case Add{a, b}:
      +xa = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, a, env)
      +ya = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, a, env)
      +xb = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, b, env)
      +yb = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, b, env)
      Equal.trans(R, add(xa, xb), add(ya, xb), add(ya, yb),
        Equal.cong(R, R, u => add(u, xb), xa, ya, ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, a, env)),
        Equal.cong(R, R, u => add(ya, u), xb, yb, ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, b, env)))
    case Mul{a, b}:
      +xa = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, a, env)
      +ya = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, a, env)
      +xb = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, b, env)
      +yb = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, b, env)
      Equal.trans(R, mul(xa, xb), mul(ya, xb), mul(ya, yb),
        Equal.cong(R, R, u => mul(u, xb), xa, ya, ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, a, env)),
        Equal.cong(R, R, u => mul(ya, u), xb, yb, ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, b, env)))
    case Neg{a}:
      Equal.cong(R, R, u => neg(u), eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, a, env), eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, a, env), ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, a, env))
    case Fn{code, a}:
      Equal.cong(R, R, u => fn(code, u), eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, a, env), eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, a, env), ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, a, env))
    case Sum{size, init, body}:
      sum_ext(~R, ~add,
              ~(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, init, env)), ~(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, init, env)),
              ~(+v => eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, body, v <> env)), ~(+v => eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, body, v <> env)),
              ~(ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, init, env)), ~(+v => ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, body, v <> env)),
              index(~ix, ~io, ~n, size, env))
    case Max{size, init, body}:
      sum_ext(~R, ~(+x => +y => add(y, fn(4n, add(x, neg(y))))),
              ~(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, init, env)), ~(eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, init, env)),
              ~(+v => eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, body, v <> env)), ~(+v => eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, body, v <> env)),
              ~(ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, init, env)), ~(+v => ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, body, v <> env)),
              index(~ix, ~io, ~n, size, env))
    case Sel{i, j, a, b}:
      +same_index = Nat.is_eq(index(~ix, ~io, ~n, i, env), index(~ix, ~io, ~n, j, env))
      +xa = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, a, env)
      +ya = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, a, env)
      +xb = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, b, env)
      +yb = eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~g, b, env)
      Equal.trans(R, P.sel(~R, same_index, xa, xb), P.sel(~R, same_index, ya, xb), P.sel(~R, same_index, ya, yb),
        Equal.cong(R, R, u => P.sel(~R, same_index, u, xb), xa, ya, ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, a, env)),
        Equal.cong(R, R, u => P.sel(~R, same_index, ya, u), xb, yb, ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~f, ~g, ~same, b, env)))

# Put the definitions of `newer` (nearest first) back on top of `older`.
def rebuild(newer: Defs, older: Defs) -> Defs:
  match newer:
    case End{}: older
    case Def{body, rest}: rebuild(rest, Def{body, older})

def count(defs: Defs) -> Nat:
  match defs:
    case End{}: 0n
    case Def{body, rest}: 1n+count(rest)

# Law 2, prefix independence. Definitions stacked on top of a program do not
# change what the program below them computes. Later code cannot reach back.
law climb:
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
  for +newer: Defs
  for +older: Defs
  for +j: Nat
  for +i0: Nat
  for +i1: Nat
  for +i2: Nat
  for +i3: Nat
  {value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rebuild(newer, older), shift(count(newer), j), i0, i1, i2, i3) ==
   value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, older, j, i0, i1, i2, i3) : R}

def climb(R, add, mul, neg, fn, c, t, ix, io, n, newer, older, j, i0, i1, i2, i3):
  match newer:
    case End{}: {==}
    case Def{body, rest}:
      climb(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, Def{body, older}, 1n+j, i0, i1, i2, i3)

# Equation k of `older` holds for the values of the whole program, where
# `newer` holds the definitions above `older`.
def below(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~fn: Nat -> R -> R, ~c: Nat -> R,
          ~t: Nat -> Nat -> Nat -> Nat -> Nat -> R, ~ix: Nat -> Nat -> Nat -> Nat,
          ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          +older: Defs, +k: Nat, +newer: Defs) ->
    Holds(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n,
          ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rebuild(newer, older), j, a0, a1, a2, a3)),
          older, k, count(newer)):
  match older k:
    case End{} k: Unit{}
    case Def{body, rest} 0n:
      +i0 => +i1 => +i2 => +i3 =>
        Equal.trans(R,
          value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rebuild(newer, Def{body, rest}), shift(count(newer), 0n), i0, i1, i2, i3),
          eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, j, a0, a1, a2, a3)), body, [i0, i1, i2, i3]),
          eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rebuild(newer, Def{body, rest}), shift(count(newer), 1n+j), a0, a1, a2, a3)), body, [i0, i1, i2, i3]),
          climb(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, newer, Def{body, rest}, 0n, i0, i1, i2, i3),
          ext(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n,
              ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, j, a0, a1, a2, a3)),
              ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rebuild(newer, Def{body, rest}), shift(count(newer), 1n+j), a0, a1, a2, a3)),
              ~(+j => +a0 => +a1 => +a2 => +a3 =>
                  Equal.sym(R, value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rebuild(newer, Def{body, rest}), shift(count(newer), 1n+j), a0, a1, a2, a3),
                            value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, j, a0, a1, a2, a3),
                            climb(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, newer, Def{body, rest}, 1n+j, a0, a1, a2, a3))),
              body, [i0, i1, i2, i3]))
    case Def{body, rest} 1n+j:
      below(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, rest, j, Def{body, newer})

# Law 3, the DAG theorem. Evaluating a program's definitions in order solves
# its equation system: the computed tensors satisfy every definition's
# equation. So "the tensors satisfy the equations" is never an empty
# assumption, and anything proved about all solutions is true of the program.
law solves:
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
  for +defs: Defs
  for +k: Nat
  Holds(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n,
        ~(+j => +a0 => +a1 => +a2 => +a3 => value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, defs, j, a0, a1, a2, a3)),
        defs, k, 0n)

def solves(R, add, mul, neg, fn, c, t, ix, io, n, defs, k):
  below(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, defs, k, End{})
