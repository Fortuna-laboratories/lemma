# The row-loop language, as data, and what a program means.
#
# Trusted: the datatypes and `plus`, `pred`, `back`, `at`, `interval`, `pick`, `val`,
# `rows`, `eval`, `guard`, `exec`, `loop`, `trips` and `run`. They are the
# definition of the claim the structured gate makes. `align`, below them, is
# proved here once, for every pair of loop bodies.
#
# The model. The public input x is a real tensor [B, N, C]. V stands for the
# real tensors of shape [B, C], `row(i)` for x[:, i], `add`, `neg` and `zero`
# for elementwise addition, negation and the zero tensor, and n for N. A
# program has value semantics: a local is a tensor or an append-only history
# of tensors, there are no references, and every operation is total. What
# Python could reject (an index out of range, an unbound local, a name used
# as both a tensor and a history) is refused by the printer, not modelled.
import Base

type Hist<-V: Data> is Data:
  Empty{}
  Snoc{before: Hist<V>, last: V}

# The locals, newest write first. Tensor slots and history slots are numbered apart.
type State<-V: Data> is Data:
  Init{}
  Val{slot: Nat, value: V, before: State<V>}
  Rows{slot: Nat, rows: Hist<V>, before: State<V>}

# A position along the sequence axis. j is the loop variable.
type Idx is Data:
  At{c: Nat}                            # c
  Up{c: Nat}                            # j + c
  Down{c: Nat}                          # j - c, where the printer has shown j >= c

type Exp is Data:
  Get{slot: Nat}                        # a tensor local
  Row{i: Idx}                           # x[:, i]
  Win{lo: Idx, width: Nat}              # x[:, lo:lo+width].sum(1), in range
  Add{a: Exp, b: Exp}
  Sub{a: Exp, b: Exp}
  Neg{a: Exp}

type Block is Data:
  Stop{}
  New{slot: Nat, rest: Block}                           # history = []
  Let{slot: Nat, e: Exp, rest: Block}                   # tensor = e
  Clamp{slot: Nat, lo: Nat, hi: Nat, rest: Block}       # tensor = x[:, lo:hi].sum(1), clamped to N as Python slices are
  Push{slot: Nat, e: Exp, rest: Block}                  # history.append(e)
  If{code: Nat, k: Nat, yes: Block, no: Block, rest: Block}   # if N <code> k: yes, else: no

# One function: a prologue, then `for j in range(lo, N + plus - minus): body`,
# then return tuple(history `out`).
type Prog is Data:
  Prog{pre: Block, lo: Nat, plus: Nat, minus: Nat, body: Block, out: Nat}

def plus(c: Nat, j: Nat) -> Nat:
  match c:
    case 0n: j
    case 1n+p: 1n+plus(p, j)

def pred(i: Nat) -> Nat:
  match i:
    case 0n: 0n
    case 1n+p: p

def back(c: Nat, j: Nat) -> Nat:
  match c:
    case 0n: j
    case 1n+p: back(p, pred(j))

def at(i: Idx, j: Nat) -> Nat:
  match i:
    case At{c}: c
    case Up{c}: plus(c, j)
    case Down{c}: back(c, j)

# row(start) + ... + row(start + width - 1), from zero, associated to the left.
def interval(~V: Data, ~add: V -> V -> V, ~zero: V, ~row: Nat -> V, +start: Nat, +width: Nat) -> V:
  match width:
    case 0n: zero
    case 1n+p: add(interval(~V, ~add, ~zero, ~row, start, p), row(plus(p, start)))

def pick(~T: Data, b: Bool, x: T, y: T) -> T:
  match b:
    case True{}: x
    case False{}: y

def val(~V: Data, ~zero: V, s: State<V>, +slot: Nat) -> V:
  match s:
    case Init{}: zero
    case Val{k, v, rest}: pick(~V, Nat.is_eq(k, slot), v, val(~V, ~zero, rest, slot))
    case Rows{k, h, rest}: val(~V, ~zero, rest, slot)

def rows(~V: Data, s: State<V>, +slot: Nat) -> Hist<V>:
  match s:
    case Init{}: Empty{}
    case Val{k, v, rest}: rows(~V, rest, slot)
    case Rows{k, h, rest}: pick(~Hist<V>, Nat.is_eq(k, slot), h, rows(~V, rest, slot))

def eval(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V, ~row: Nat -> V,
         e: Exp, +j: Nat, +s: State<V>) -> V:
  match e:
    case Get{slot}: val(~V, ~zero, s, slot)
    case Row{i}: row(at(i, j))
    case Win{lo, width}: interval(~V, ~add, ~zero, ~row, at(lo, j), width)
    case Add{a, b}: add(eval(~V, ~add, ~neg, ~zero, ~row, a, j, s), eval(~V, ~add, ~neg, ~zero, ~row, b, j, s))
    case Sub{a, b}: add(eval(~V, ~add, ~neg, ~zero, ~row, a, j, s), neg(eval(~V, ~add, ~neg, ~zero, ~row, b, j, s)))
    case Neg{a}: neg(eval(~V, ~add, ~neg, ~zero, ~row, a, j, s))

# N <code> k, for code 0n..5n = gt ge lt le eq ne.
def guard(code: Nat, +k: Nat, +n: Nat) -> Bool:
  match code:
    case 0n: Nat.is_lt(k, n)
    case 1n: Nat.is_le(k, n)
    case 2n: Nat.is_lt(n, k)
    case 3n: Nat.is_le(n, k)
    case 4n: Nat.is_eq(n, k)
    case 5n+rest: Nat.is_ne(n, k)

def exec(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V, ~row: Nat -> V,
         b: Block, +n: Nat, +j: Nat, +s: State<V>) -> State<V>:
  match b:
    case Stop{}: s
    case New{slot, rest}:
      exec(~V, ~add, ~neg, ~zero, ~row, rest, n, j, Rows{slot, Empty{}, s})
    case Let{slot, e, rest}:
      exec(~V, ~add, ~neg, ~zero, ~row, rest, n, j, Val{slot, eval(~V, ~add, ~neg, ~zero, ~row, e, j, s), s})
    case Clamp{slot, +lo, hi, rest}:
      exec(~V, ~add, ~neg, ~zero, ~row, rest, n, j,
           Val{slot, interval(~V, ~add, ~zero, ~row, Nat.min(lo, n), Nat.sub(Nat.min(hi, n), Nat.min(lo, n))), s})
    case Push{+slot, e, rest}:
      exec(~V, ~add, ~neg, ~zero, ~row, rest, n, j,
           Rows{slot, Snoc{rows(~V, s, slot), eval(~V, ~add, ~neg, ~zero, ~row, e, j, s)}, s})
    case If{code, k, yes, no, rest}:
      exec(~V, ~add, ~neg, ~zero, ~row, rest, n, j,
           pick(~State<V>, guard(code, k, n),
                exec(~V, ~add, ~neg, ~zero, ~row, yes, n, j, s),
                exec(~V, ~add, ~neg, ~zero, ~row, no, n, j, s)))

# `count` iterations of the body, the loop variable starting at j.
def loop(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V, ~row: Nat -> V,
         +body: Block, +n: Nat, count: Nat, +j: Nat, s: State<V>) -> State<V>:
  match count:
    case 0n: s
    case 1n+p:
      loop(~V, ~add, ~neg, ~zero, ~row, body, n, p, 1n+j, exec(~V, ~add, ~neg, ~zero, ~row, body, n, j, s))

# len(range(lo, n + plus - minus)): max(0, n + plus - minus - lo).
def trips(lo: Nat, plus: Nat, minus: Nat, n: Nat) -> Nat:
  back(lo, back(minus, Nat.add(plus, n)))

# What a program returns on an input of length n: the rows of its output history.
def run(~V: Data, ~add: V -> V -> V, ~neg: V -> V, ~zero: V, ~row: Nat -> V, p: Prog, +n: Nat) -> Hist<V>:
  match p:
    case Prog{pre, +lo, up, down, body, out}:
      rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, body, n, trips(lo, up, down, n), lo,
                    exec(~V, ~add, ~neg, ~zero, ~row, pre, n, 0n, Init{})), out)

# ---------------------------------------------------------------------------
# The law. Proved below, once, for every pair of bodies and every model.
# ---------------------------------------------------------------------------

# Loop induction for two programs. If a relation between the two states holds
# now, one iteration of each body keeps it, and it implies equal outputs, then
# any number of iterations of both loops ends with equal outputs. ja(t) and
# jb(t) are the two loop variables after t joint iterations.
law align:
  for ~V: Data
  for ~add: V -> V -> V
  for ~neg: V -> V
  for ~zero: V
  for ~row: Nat -> V
  for ~n: Nat
  for ~pa: Block
  for ~pb: Block
  for ~ja: @+t: Nat -> Nat
  for ~jb: @+t: Nat -> Nat
  for ~ja_next: @+t: Nat -> {ja(1n+t) == 1n+ja(t) : Nat}
  for ~jb_next: @+t: Nat -> {jb(1n+t) == 1n+jb(t) : Nat}
  for ~oa: Nat
  for ~ob: Nat
  for ~inv: @+t: Nat -> State<V> -> State<V> -> Type
  for ~keep: @+t: Nat -> @+a: State<V> -> @+b: State<V> -> inv(t, a, b) ->
      inv(1n+t, exec(~V, ~add, ~neg, ~zero, ~row, pa, n, ja(t), a), exec(~V, ~add, ~neg, ~zero, ~row, pb, n, jb(t), b))
  for ~exit: @+t: Nat -> @+a: State<V> -> @+b: State<V> -> inv(t, a, b) ->
      {rows(~V, a, oa) == rows(~V, b, ob) : Hist<V>}
  for +count: Nat
  for +t: Nat
  for +a: State<V>
  for +b: State<V>
  for h: inv(t, a, b)
  {rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, pa, n, count, ja(t), a), oa) ==
   rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, pb, n, count, jb(t), b), ob) : Hist<V>}

def align(V, add, neg, zero, row, n, pa, pb, ja, jb, ja_next, jb_next, oa, ob, inv, keep, exit, count, t, a, b, h):
  match count:
    case 0n: exit(t, a, b, h)
    case 1n+p:
      +a2 = exec(~V, ~add, ~neg, ~zero, ~row, pa, n, ja(t), a)
      +b2 = exec(~V, ~add, ~neg, ~zero, ~row, pb, n, jb(t), b)
      %ja_next(t) : {rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, pa, n, p, _, a2), oa) ==
                     rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, pb, n, p, 1n+jb(t), b2), ob) : Hist<V>}
      %jb_next(t) : {rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, pa, n, p, ja(1n+t), a2), oa) ==
                     rows(~V, loop(~V, ~add, ~neg, ~zero, ~row, pb, n, p, _, b2), ob) : Hist<V>}
      align(~V, ~add, ~neg, ~zero, ~row, ~n, ~pa, ~pb, ~ja, ~jb, ~ja_next, ~jb_next, ~oa, ~ob, ~inv, ~keep, ~exit,
            p, 1n+t, a2, b2, keep(t, a, b, h))
