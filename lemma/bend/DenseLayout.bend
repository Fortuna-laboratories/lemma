# The coordinate calculation for flatten(1). The source recovers the digits
# of a linear coordinate: singleton axes have digit zero, the most significant
# non-singleton digit is the quotient by its stride, and subsequent digits take
# that quotient modulo their extent. DenseShape checks strides and total width.
# The compiler builds index expressions over the output's row and column.
import Base
import ./DenseSyntax.bend as S

type Expr is Data:
  Row{}
  Col{}
  UnitIndex{}
  Quot{n: Nat}
  Mod{a: Expr, n: Nat}

def divide(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, s: S.Extent, +j: Nat) -> Nat:
  match s:
    case S.One{}: j
    case S.Size{id}: io(0n,j,n(id))

def digit(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, outer: Bool, +width: Nat, +q: Nat) -> Nat:
  match outer:
    case True{}: q
    case False{}: io(1n,q,n(width))

def decode(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, tail: S.Axes, +outer: Bool, +j: Nat) -> +List<Nat>:
  match tail:
    case S.NoAxes{}: []
    case S.Axis{S.One{},s,rest}: 0n <> decode(~io,~n,rest,outer,j)
    case S.Axis{S.Size{w},s,rest}: digit(~io,~n,outer,w,divide(~io,~n,s,j)) <> decode(~io,~n,rest,False{},j)

def quotient(s: S.Extent) -> Expr:
  match s:
    case S.One{}: Col{}
    case S.Size{id}: Quot{id}

def take_digit(outer: Bool, +width: Nat, +q: Expr) -> Expr:
  match outer:
    case True{}: q
    case False{}: Mod{q,width}

def lower(tail: S.Axes, +outer: Bool) -> +List<Expr>:
  match tail:
    case S.NoAxes{}: []
    case S.Axis{S.One{},s,rest}: UnitIndex{} <> lower(rest,outer)
    case S.Axis{S.Size{w},s,rest}: take_digit(outer,w,quotient(s)) <> lower(rest,False{})

def eval(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, e: Expr, +i: Nat, +j: Nat) -> Nat:
  match e:
    case Row{}: i
    case Col{}: j
    case UnitIndex{}: 0n
    case Quot{id}: io(0n,j,n(id))
    case Mod{q,id}: io(1n,eval(~io,~n,q,i,j),n(id))

def indices(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, es: +List<Expr>, +i: Nat, +j: Nat) -> +List<Nat>:
  match es:
    case Nil{}: []
    case Con{e,rest}: eval(~io,~n,e,i,j) <> indices(~io,~n,rest,i,j)

def quotient_ok(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, +s: S.Extent, +i: Nat, +j: Nat) ->
    {eval(~io,~n,quotient(s),i,j) == divide(~io,~n,s,j) : Nat}:
  match s:
    case S.One{}: {==}
    case S.Size{id}: {==}

def digit_ok(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, +outer: Bool, +w: Nat, +s: S.Extent, +i: Nat, +j: Nat) ->
    {eval(~io,~n,take_digit(outer,w,quotient(s)),i,j) == digit(~io,~n,outer,w,divide(~io,~n,s,j)) : Nat}:
  match outer:
    case True{}: quotient_ok(~io,~n,s,i,j)
    case False{}: Equal.cong(Nat,Nat,x => io(1n,x,n(w)),eval(~io,~n,quotient(s),i,j),divide(~io,~n,s,j),
                             quotient_ok(~io,~n,s,i,j))

def sound(~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat, +tail: S.Axes, +outer: Bool, +i: Nat, +j: Nat) ->
    {indices(~io,~n,lower(tail,outer),i,j) == decode(~io,~n,tail,outer,j) : +List<Nat>}:
  match tail:
    case S.NoAxes{}: {==}
    case S.Axis{S.One{},s,rest}:
      Equal.cong(+List<Nat>,+List<Nat>,xs => 0n <> xs,indices(~io,~n,lower(rest,outer),i,j),
                 decode(~io,~n,rest,outer,j),sound(~io,~n,rest,outer,i,j))
    case S.Axis{S.Size{w},s,rest}:
      +q = eval(~io,~n,take_digit(outer,w,quotient(s)),i,j)
      +qs = indices(~io,~n,lower(rest,False{}),i,j)
      %sound(~io,~n,rest,False{},i,j) : {q <> qs == digit(~io,~n,outer,w,divide(~io,~n,s,j)) <> _ : +List<Nat>}
      Equal.cong(Nat,+List<Nat>,x => x <> qs,q,digit(~io,~n,outer,w,divide(~io,~n,s,j)),digit_ok(~io,~n,outer,w,s,i,j))
