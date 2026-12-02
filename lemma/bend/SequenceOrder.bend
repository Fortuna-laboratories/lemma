# Natural bounds used by finite indexing and prefix selection.
import Base

def Le(+a: Nat, +b: Nat) -> Data:
  {Nat.is_le(a, b) == True{} : Bool}

def zero_le(+b: Nat) -> Le(0n, b):
  match b:
    case 0n: {==}
    case 1n+p: {==}

def refl(+n: Nat) -> Le(n, n):
  match n:
    case 0n: {==}
    case 1n+p: refl(p)

def Holds(flag: Bool) -> Type:
  match flag:
    case True{}: Unit
    case False{}: Empty

def impossible(-T: Type, void: Empty) -> T:
  match void:

def absurd(-T: Type, wrong: {False{} == True{} : Bool}) -> T:
  no = Equal.sym(Bool, False{}, True{}, wrong)
  impossible(T, %no : Holds(_); Unit{})

def weaken(+a: Nat, +b: Nat, p: Le(a, b)) -> Le(a, 1n+b):
  match a b:
    case 0n _: {==}
    case 1n+j 0n: absurd(Le(1n+j, 1n), p)
    case 1n+j 1n+k: weaken(j, k, p)

def weaken_by(+k: Nat, +a: Nat, +b: Nat, p: Le(a,b)) -> Le(a, Nat.add(k, b)):
  match k:
    case 0n: p
    case 1n+j: weaken(a, Nat.add(j, b), weaken_by(j, a, b, p))

def trans(+a: Nat, +b: Nat, +c: Nat, ab: Le(a, b), bc: Le(b, c)) -> Le(a, c):
  match a b c:
    case 0n _ _: zero_le(c)
    case 1n+j 0n _: absurd(Le(1n+j, c), ab)
    case 1n+j 1n+k 0n: bc
    case 1n+j 1n+k 1n+l: trans(j, k, l, ab, bc)

def transport(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
              ac: {a == c : Nat}, bd: {b == d : Nat}, p: Le(a,b)) -> Le(c,d):
  %ac : Le(_, d)
  %bd : Le(a, _)
  p

def plus_zero(+x: Nat) -> {Nat.add(x, 0n) == x : Nat}:
  match x:
    case 0n: {==}
    case 1n+p: Equal.cong(Nat, Nat, n => 1n+n, Nat.add(p, 0n), p, plus_zero(p))

def plus_succ(+x: Nat, +y: Nat) -> {Nat.add(x, 1n+y) == 1n+Nat.add(x, y) : Nat}:
  match x:
    case 0n: {==}
    case 1n+p:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.add(p, 1n+y), 1n+Nat.add(p, y), plus_succ(p, y))

def plus_comm(+x: Nat, +y: Nat) -> {Nat.add(x, y) == Nat.add(y, x) : Nat}:
  match x:
    case 0n: Equal.sym(Nat, Nat.add(y, 0n), y, plus_zero(y))
    case 1n+p:
      a = Equal.cong(Nat, Nat, n => 1n+n, Nat.add(p, y), Nat.add(y, p), plus_comm(p, y))
      b = Equal.sym(Nat, Nat.add(y, 1n+p), 1n+Nat.add(y, p), plus_succ(y, p))
      Equal.trans(Nat, 1n+Nat.add(p, y), 1n+Nat.add(y, p), Nat.add(y, 1n+p), a, b)

# Terms outside the displacement fragment are independent natural parameters.
# Keeping right-hand addition in value checks the conversion to left addition
# used in the path certificates.
type Index is Data:
  Param{id: Nat}
  Number{n: Nat}
  PlusLeft{k: Nat, x: Index}
  PlusRight{x: Index, k: Nat}

def value(~env: Nat -> Nat, x: Index) -> Nat:
  match x:
    case Param{i}: env(i)
    case Number{n}: n
    case PlusLeft{k, a}: Nat.add(k, value(~env, a))
    case PlusRight{a, k}: Nat.add(value(~env, a), k)

def canonical(~env: Nat -> Nat, x: Index) -> Nat:
  match x:
    case Param{i}: env(i)
    case Number{n}: n
    case PlusLeft{k, a}: Nat.add(k, canonical(~env, a))
    case PlusRight{a, k}: Nat.add(k, canonical(~env, a))

def canonical_ok(~env: Nat -> Nat, +x: Index) ->
    {value(~env, x) == canonical(~env, x) : Nat}:
  match x:
    case Param{i}: {==}
    case Number{n}: {==}
    case PlusLeft{k, a}:
      Equal.cong(Nat, Nat, n => Nat.add(k, n), value(~env, a), canonical(~env, a), canonical_ok(~env, a))
    case PlusRight{a, k}:
      middle = Nat.add(k, value(~env, a))
      p = Equal.cong(Nat, Nat, n => Nat.add(k, n), value(~env, a), canonical(~env, a), canonical_ok(~env, a))
      Equal.trans(Nat, Nat.add(value(~env, a), k), middle, Nat.add(k, canonical(~env, a)), plus_comm(value(~env, a), k), p)

def canonical_le(~env: Nat -> Nat, +a: Index, +b: Index, p: Le(value(~env, a), value(~env, b))) ->
    Le(canonical(~env, a), canonical(~env, b)):
  transport(value(~env, a), value(~env, b), canonical(~env, a), canonical(~env, b),
            canonical_ok(~env, a), canonical_ok(~env, b), p)

def from_canonical(~env: Nat -> Nat, +a: Index, +b: Index, p: Le(canonical(~env, a), canonical(~env, b))) ->
    Le(value(~env, a), value(~env, b)):
  transport(canonical(~env, a), canonical(~env, b), value(~env, a), value(~env, b),
            Equal.sym(Nat, value(~env, a), canonical(~env, a), canonical_ok(~env, a)),
            Equal.sym(Nat, value(~env, b), canonical(~env, b), canonical_ok(~env, b)), p)

def min_left(+a: Nat, +b: Nat, le: {Nat.is_le(a, b) == True{} : Bool}) ->
    {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: {==}
    case 1n+j 0n:
      absurd({Nat.min(1n+j, 0n) == 1n+j : Nat}, le)
    case 1n+j 1n+p:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.min(j, p), j, min_left(j, p, le))

def min_right(+a: Nat, +b: Nat, le: Le(b, a)) -> {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+p: absurd({Nat.min(0n, 1n+p) == 1n+p : Nat}, le)
    case 1n+j 0n: {==}
    case 1n+j 1n+p:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.min(j, p), p, min_right(j, p, le))

def strict(+a: Nat, +b: Nat, le: Le(1n+a, b)) -> {Nat.is_lt(a, b) == True{} : Bool}:
  match a b:
    case 0n 0n: le
    case 0n 1n+p: {==}
    case 1n+j 0n: le
    case 1n+j 1n+p: strict(j, p, le)
