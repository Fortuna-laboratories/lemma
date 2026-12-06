# Concrete natural-number arithmetic for row-major indexing.
import Base
import ./NativeIndex.bend as I
import ./SequenceOrder.bend as O

def index_op(code: Nat, +a: Nat, +b: Nat) -> Nat:
  match code:
    case 0n: Nat.div(a,b)
    case 1n+p: Nat.mod(a,b)

def le_lt(+x: Nat, +k: Nat, h: O.Le(x,k)) -> {Nat.is_lt(x,1n+k) == True{} : Bool}:
  match x k:
    case 0n _: {==}
    case 1n+j 0n: O.absurd({Nat.is_lt(1n+j,1n) == True{} : Bool},h)
    case 1n+j 1n+l: le_lt(j,l,h)

def lt_le(+x: Nat, +k: Nat, h: {Nat.is_lt(x,1n+k) == True{} : Bool}) -> O.Le(x,k):
  match x k:
    case 0n _: O.zero_le(k)
    case 1n 0n: O.absurd(O.Le(1n,0n),h)
    case 2n+j 0n: O.absurd(O.Le(2n+j,0n),h)
    case 1n+j 1n+l: lt_le(j,l,h)

def mod_bound(+value: Nat, +width: Nat) -> {Nat.is_lt(Nat.mod(value,1n+width),1n+width) == True{} : Bool}:
  le_lt(Nat.mod(value,1n+width),width,I.modulo(value,width))

def div_bound(+value: Nat, +max_col: Nat, +stride: Nat, +width: Nat,
              h: {Nat.is_lt(value,1n+max_col) == True{} : Bool},
              limit: O.Le(Nat.div(max_col,1n+stride),width)) ->
              {Nat.is_lt(Nat.div(value,1n+stride),1n+width) == True{} : Bool}:
  le_lt(Nat.div(value,1n+stride),width,
        O.trans(Nat.div(value,1n+stride),Nat.div(max_col,1n+stride),width,
                I.divide(value,max_col,stride,lt_le(value,max_col,h)),limit))
