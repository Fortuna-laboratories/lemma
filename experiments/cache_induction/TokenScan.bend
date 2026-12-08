# A scan of a traced token program. Each row packs all returned tensors,
# including any state the next step reads. A trace contains every row and seed.
import Base

type Trace<-R: Data> is Data:
  Seed{initial: List<&2,R>}
  Tick{before: Trace<R>, row: List<&2,R>}

def last(~R: Data, +s: Trace<R>) -> List<&2,R>:
  match s:
    case Seed{row}: row
    case Tick{before, row}: row

def push(~R: Data, ~step: Nat -> +List<&2,R> -> List<&2,R>, +i: Nat, +s: Trace<R>) -> Trace<R>:
  Tick{s, step(i, last(~R, s))}

def run(~R: Data, ~step: Nat -> +List<&2,R> -> List<&2,R>, +initial: List<&2,R>, +time: Nat) -> Trace<R>:
  match time:
    case 0n: Seed{initial}
    case 1n+i: push(~R, ~step, i, run(~R, ~step, initial, i))

def induction(~R: Data, ~f: Nat -> +List<&2,R> -> List<&2,R>, ~g: Nat -> +List<&2,R> -> List<&2,R>,
              ~step: @+i: Nat -> @+old: List<&2,R> -> {f(i, old) == g(i, old) : List<&2,R>},
              +initial: List<&2,R>, +time: Nat) ->
    {run(~R, ~f, initial, time) == run(~R, ~g, initial, time) : Trace<R>}:
  match time:
    case 0n: {==}
    case 1n+i:
      a = run(~R, ~f, initial, i)
      b = run(~R, ~g, initial, i)
      ih = induction(~R, ~f, ~g, ~step, initial, i)
      Equal.trans(Trace<R>, push(~R, ~f, i, a), push(~R, ~f, i, b), push(~R, ~g, i, b),
        Equal.cong(Trace<R>, Trace<R>, s => push(~R, ~f, i, s), a, b, ih),
        Equal.cong(List<&2,R>, Trace<R>, row => Tick{b, row}, f(i, last(~R, b)), g(i, last(~R, b)), step(i, last(~R, b))))

def pack(~R: Data, ~read: Nat -> R, +count: Nat, +from: Nat) -> List<&2,R>:
  match count:
    case 0n: []
    case 1n+k: read(from) <> pack(~R, ~read, k, 1n+from)

def pack_equal(~R: Data, ~f: Nat -> R, ~g: Nat -> R, ~same: @+i: Nat -> {f(i) == g(i) : R},
               +count: Nat, +from: Nat) -> {pack(~R, ~f, count, from) == pack(~R, ~g, count, from) : List<&2,R>}:
  match count:
    case 0n: {==}
    case 1n+k:
      a = pack(~R, ~f, k, 1n+from)
      b = pack(~R, ~g, k, 1n+from)
      Equal.trans(List<&2,R>, f(from) <> a, g(from) <> a, g(from) <> b,
        Equal.cong(R, List<&2,R>, x => x <> a, f(from), g(from), same(from)),
        Equal.cong(List<&2,R>, List<&2,R>, xs => g(from) <> xs, a, b, pack_equal(~R, ~f, ~g, ~same, k, 1n+from)))

def get(~R: Data, ~zero: R, +row: List<&2,R>, +i: Nat) -> R:
  match row:
    case []: zero
    case x <> xs:
      match i:
        case 0n: x
        case 1n+k: get(~R, ~zero, xs, k)

def place(+candidate: Bool, +a: Nat, +b: Nat) -> Nat:
  match candidate:
    case False{}: a
    case True{}: b
