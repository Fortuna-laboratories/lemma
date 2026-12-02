# The denotation of a parenthesized concatenation under every assignment of
# finite sequences to its leaves. Empty is the sequence of zero rows.
import Base

type Parts is Data:
  NoRows{}
  Rows{id: Nat}
  Join{left: Parts, right: Parts}

def append_right(~A: Data, +xs: List<&2,A>) ->
    {List.append(&2, A, xs, []) == xs : List<&2,A>}:
  match xs:
    case Nil{}: {==}
    case x <> rest:
      Equal.cong(List<&2,A>, List<&2,A>, tail => x <> tail,
        List.append(&2, A, rest, []), rest, append_right(~A, rest))

def assoc(~A: Data, +xs: List<&2,A>, +ys: List<&2,A>, +zs: List<&2,A>) ->
    {List.append(&2, A, List.append(&2, A, xs, ys), zs) ==
     List.append(&2, A, xs, List.append(&2, A, ys, zs)) : List<&2,A>}:
  match xs:
    case Nil{}: {==}
    case x <> rest:
      Equal.cong(List<&2,A>, List<&2,A>, tail => x <> tail,
        List.append(&2, A, List.append(&2, A, rest, ys), zs),
        List.append(&2, A, rest, List.append(&2, A, ys, zs)),
        assoc(~A, rest, ys, zs))

def length_append(~A: Data, +xs: List<&2,A>, +ys: List<&2,A>) ->
    {List.length(&2, A, List.append(&2, A, xs, ys)) ==
     Nat.add(List.length(&2, A, xs), List.length(&2, A, ys)) : Nat}:
  match xs:
    case Nil{}: {==}
    case x <> rest:
      Equal.cong(Nat, Nat, n => 1n+n, List.length(&2, A, List.append(&2, A, rest, ys)),
        Nat.add(List.length(&2, A, rest), List.length(&2, A, ys)), length_append(~A, rest, ys))

def leaves(s: Parts, rest: List<&2,Nat>) -> List<&2,Nat>:
  match s:
    case NoRows{}: rest
    case Rows{i}: i <> rest
    case Join{a,b}: leaves(a, leaves(b, rest))

def run(~A: Data, ~rows: Nat -> List<&2,A>, s: Parts) -> List<&2,A>:
  match s:
    case NoRows{}: []
    case Rows{i}: rows(i)
    case Join{a,b}: List.append(&2, A, run(~A, ~rows, a), run(~A, ~rows, b))

def collect(~A: Data, ~rows: Nat -> List<&2,A>, s: List<&2,Nat>) -> List<&2,A>:
  match s:
    case Nil{}: []
    case i <> rest: List.append(&2, A, rows(i), collect(~A, ~rows, rest))

def flatten(~A: Data, ~rows: Nat -> List<&2,A>, +s: Parts, +tail: List<&2,Nat>) ->
    {collect(~A, ~rows, leaves(s, tail)) ==
     List.append(&2, A, run(~A, ~rows, s), collect(~A, ~rows, tail)) : List<&2,A>}:
  match s:
    case NoRows{}: {==}
    case Rows{i}: {==}
    case Join{a,b}:
      +x = run(~A, ~rows, a)
      +y = run(~A, ~rows, b)
      +z = collect(~A, ~rows, tail)
      +yz = collect(~A, ~rows, leaves(b, tail))
      p = flatten(~A, ~rows, a, leaves(b, tail))
      q = Equal.cong(List<&2,A>, List<&2,A>, ys => List.append(&2, A, x, ys), yz,
                     List.append(&2, A, y, z), flatten(~A, ~rows, b, tail))
      r = Equal.trans(List<&2,A>, collect(~A, ~rows, leaves(a, leaves(b, tail))),
                      List.append(&2, A, x, yz), List.append(&2, A, x, List.append(&2, A, y, z)), p, q)
      back = Equal.sym(List<&2,A>, List.append(&2, A, List.append(&2, A, x, y), z),
                       List.append(&2, A, x, List.append(&2, A, y, z)), assoc(~A, x,y,z))
      Equal.trans(List<&2,A>, collect(~A, ~rows, leaves(a, leaves(b, tail))),
                  List.append(&2, A, x, List.append(&2, A, y, z)), List.append(&2, A, List.append(&2, A, x, y), z), r, back)

def flattened(~A: Data, ~rows: Nat -> List<&2,A>, +s: Parts) ->
    {collect(~A, ~rows, leaves(s, [])) == run(~A, ~rows, s) : List<&2,A>}:
  ys = run(~A, ~rows, s)
  Equal.trans(List<&2,A>, collect(~A, ~rows, leaves(s, [])), List.append(&2, A, ys, []), ys,
              flatten(~A, ~rows, s, []), append_right(~A, ys))

def equal(~A: Data, ~rows: Nat -> List<&2,A>, +a: Parts, +b: Parts,
          h: {leaves(a, []) == leaves(b, []) : List<&2,Nat>}) ->
    {run(~A, ~rows, a) == run(~A, ~rows, b) : List<&2,A>}:
  %flattened(~A, ~rows, a) : {_ == run(~A, ~rows, b) : List<&2,A>}
  %flattened(~A, ~rows, b) : {collect(~A, ~rows, leaves(a, [])) == _ : List<&2,A>}
  Equal.cong(List<&2,Nat>, List<&2,A>, ids => collect(~A, ~rows, ids),
             leaves(a, []), leaves(b, []), h)
