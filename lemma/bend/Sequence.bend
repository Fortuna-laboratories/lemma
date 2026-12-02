# Finite token sequences. A failed indexed read has the explicit value None.
import Base

# Index reached after count steps starting at start.
def offset(count: Nat, start: Nat) -> Nat:
  match count:
    case 0n: start
    case 1n+p: offset(p, 1n+start)

def tabulate(~A: Data, ~f: @+i: Nat -> A, n: Nat, +start: Nat) -> List<&2,A>:
  match n:
    case 0n: []
    case 1n+p: f(start) <> tabulate(~A, ~f, p, 1n+start)

def read(~A: Data, i: Nat, xs: List<&2,A>) -> Maybe<&2,A>:
  match i xs:
    case _ Nil{}: None{}
    case 0n x <> rest: Some{x}
    case 1n+p x <> rest: read(~A, p, rest)

def take(~A: Data, n: Nat, xs: List<&2,A>) -> List<&2,A>:
  match n xs:
    case 0n _: []
    case 1n+p Nil{}: []
    case 1n+p x <> rest: x <> take(~A, p, rest)

def pointwise(~A: Data, ~B: Data, ~op: A -> B, xs: List<&2,A>) -> List<&2,B>:
  match xs:
    case Nil{}: []
    case x <> rest: op(x) <> pointwise(~A, ~B, ~op, rest)

def when_in_bounds(~A: Data, b: Bool, x: A) -> Maybe<&2,A>:
  match b:
    case True{}: Some{x}
    case False{}: None{}

def read_tabulate(~A: Data, ~f: @+i: Nat -> A, +i: Nat, +n: Nat, +start: Nat) ->
    {read(~A, i, tabulate(~A, ~f, n, start)) ==
     when_in_bounds(~A, Nat.is_lt(i, n), f(offset(i, start))) : Maybe<&2,A>}:
  match i n:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+j 0n: {==}
    case 1n+j 1n+p: read_tabulate(~A, ~f, j, p, 1n+start)

def offset_succ(+n: Nat, +start: Nat) ->
    {offset(n, 1n+start) == 1n+offset(n, start) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p: offset_succ(p, 1n+start)

def offset_zero(+n: Nat) -> {offset(n, 0n) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      right = Equal.cong(Nat, Nat, x => 1n+x, offset(p, 0n), p, offset_zero(p))
      Equal.trans(Nat, offset(p, 1n), 1n+offset(p, 0n), 1n+p, offset_succ(p, 0n), right)

def read_inside(~A: Data, ~f: @+i: Nat -> A, +i: Nat, +n: Nat,
                bound: {Nat.is_lt(i, n) == True{} : Bool}) ->
    {read(~A, i, tabulate(~A, ~f, n, 0n)) == Some{f(i)} : Maybe<&2,A>}:
  %bound : {read(~A, i, tabulate(~A, ~f, n, 0n)) == when_in_bounds(~A, _, f(i)) : Maybe<&2,A>}
  %offset_zero(i) : {read(~A, i, tabulate(~A, ~f, n, 0n)) == when_in_bounds(~A, Nat.is_lt(i, n), f(_)) : Maybe<&2,A>}
  read_tabulate(~A, ~f, i, n, 0n)

def length_tabulate(~A: Data, ~f: @+i: Nat -> A, +n: Nat, +start: Nat) ->
    {List.length(&2, A, tabulate(~A, ~f, n, start)) == n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.cong(Nat, Nat, k => 1n+k, List.length(&2, A, tabulate(~A, ~f, p, 1n+start)), p,
                 length_tabulate(~A, ~f, p, 1n+start))

def take_tabulate(~A: Data, ~f: @+i: Nat -> A, +k: Nat, +n: Nat, +start: Nat) ->
    {take(~A, k, tabulate(~A, ~f, n, start)) == tabulate(~A, ~f, Nat.min(k, n), start) : List<&2,A>}:
  match k n:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+j 0n: {==}
    case 1n+j 1n+p:
      Equal.cong(List<&2,A>, List<&2,A>, xs => f(start) <> xs,
        take(~A, j, tabulate(~A, ~f, p, 1n+start)),
        tabulate(~A, ~f, Nat.min(j, p), 1n+start),
        take_tabulate(~A, ~f, j, p, 1n+start))

def extend_tabulate(~A: Data, ~f: @+i: Nat -> A, +n: Nat, +start: Nat) ->
    {List.append(&2, A, tabulate(~A, ~f, n, start), [f(offset(n, start))]) ==
     tabulate(~A, ~f, 1n+n, start) : List<&2,A>}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.cong(List<&2,A>, List<&2,A>, xs => f(start) <> xs,
        List.append(&2, A, tabulate(~A, ~f, p, 1n+start), [f(offset(p, 1n+start))]),
        tabulate(~A, ~f, 1n+p, 1n+start),
        extend_tabulate(~A, ~f, p, 1n+start))

def map_tabulate(~A: Data, ~B: Data, ~op: A -> B, ~f: @+i: Nat -> A, +n: Nat, +start: Nat) ->
    {pointwise(~A, ~B, ~op, tabulate(~A, ~f, n, start)) ==
     tabulate(~B, ~(+i => op(f(i))), n, start) : List<&2,B>}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.cong(List<&2,B>, List<&2,B>, xs => op(f(start)) <> xs,
        pointwise(~A, ~B, ~op, tabulate(~A, ~f, p, 1n+start)),
        tabulate(~B, ~(+i => op(f(i))), p, 1n+start),
        map_tabulate(~A, ~B, ~op, ~f, p, 1n+start))

def extend(~A: Data, ~f: @+i: Nat -> A, +n: Nat) ->
    {List.append(&2, A, tabulate(~A, ~f, n, 0n), [f(n)]) ==
     tabulate(~A, ~f, 1n+n, 0n) : List<&2,A>}:
  %offset_zero(n) : {List.append(&2, A, tabulate(~A, ~f, n, 0n), [f(_)]) ==
                      tabulate(~A, ~f, 1n+n, 0n) : List<&2,A>}
  extend_tabulate(~A, ~f, n, 0n)

def pointwise2(~A: Data, ~B: Data, ~C: Data, ~op: A -> B -> C,
               xs: List<&2,A>, ys: List<&2,B>) -> List<&2,C>:
  match xs ys:
    case x <> rest y <> more: op(x, y) <> pointwise2(~A, ~B, ~C, ~op, rest, more)
    case _ _: []

def map2_tabulate(~A: Data, ~B: Data, ~C: Data, ~op: A -> B -> C,
                  ~f: @+i: Nat -> A, ~g: @+i: Nat -> B, +n: Nat, +start: Nat) ->
    {pointwise2(~A, ~B, ~C, ~op, tabulate(~A, ~f, n, start), tabulate(~B, ~g, n, start)) ==
     tabulate(~C, ~(+i => op(f(i), g(i))), n, start) : List<&2,C>}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.cong(List<&2,C>, List<&2,C>, xs => op(f(start), g(start)) <> xs,
        pointwise2(~A, ~B, ~C, ~op, tabulate(~A, ~f, p, 1n+start), tabulate(~B, ~g, p, 1n+start)),
        tabulate(~C, ~(+i => op(f(i), g(i))), p, 1n+start),
        map2_tabulate(~A, ~B, ~C, ~op, ~f, ~g, p, 1n+start))
