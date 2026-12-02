import Base
import ./Sequence.bend as S
import ./SequenceOrder.bend as O

def read_left(~A: Data, +i: Nat, +xs: List<&2,A>, +ys: List<&2,A>,
              bound: O.Le(1n+i, List.length(&2, A, xs))) ->
    {S.read(~A, i, List.append(&2, A, xs, ys)) == S.read(~A, i, xs) : Maybe<&2,A>}:
  match i xs:
    case 0n Nil{}:
      O.absurd({S.read(~A, 0n, ys) == None{} : Maybe<&2,A>}, bound)
    case 0n x <> rest: {==}
    case 1n+p Nil{}:
      O.absurd({S.read(~A, 1n+p, ys) == None{} : Maybe<&2,A>}, bound)
    case 1n+p x <> rest: read_left(~A, p, rest, ys, bound)

def take_left(~A: Data, +n: Nat, +xs: List<&2,A>, +ys: List<&2,A>,
              bound: O.Le(n, List.length(&2, A, xs))) ->
    {S.take(~A, n, List.append(&2, A, xs, ys)) == S.take(~A, n, xs) : List<&2,A>}:
  match n xs:
    case 0n Nil{}: {==}
    case 0n x <> rest: {==}
    case 1n+p Nil{}: O.absurd({S.take(~A, 1n+p, ys) == [] : List<&2,A>}, bound)
    case 1n+p x <> rest:
      Equal.cong(List<&2,A>, List<&2,A>, r => x <> r, S.take(~A, p, List.append(&2,A,rest,ys)),
                 S.take(~A, p, rest), take_left(~A, p, rest, ys, bound))

def take_all(~A: Data, +n: Nat, +xs: List<&2,A>,
             bound: O.Le(List.length(&2, A, xs), n)) -> {S.take(~A, n, xs) == xs : List<&2,A>}:
  match n xs:
    case 0n Nil{}: {==}
    case 0n x <> rest: O.absurd({[] == x <> rest : List<&2,A>}, bound)
    case 1n+p Nil{}: {==}
    case 1n+p x <> rest:
      Equal.cong(List<&2,A>, List<&2,A>, r => x <> r, S.take(~A, p, rest), rest,
                 take_all(~A, p, rest, bound))

def read_one(~A: Data, +i: Nat, +x: A, bound: O.Le(i, 0n)) ->
    {S.read(~A, i, [x]) == Some{x} : Maybe<&2,A>}:
  match i:
    case 0n: {==}
    case 1n+p: O.absurd({S.read(~A, 1n+p, [x]) == Some{x} : Maybe<&2,A>}, bound)
