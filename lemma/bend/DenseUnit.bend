# Normalizing a length-one sum removes the left additive identity.
import Base
import ./Prelude.bend as P

def zero_add(~R: Data, ~add: R -> R -> R, ~zero: R,
             ~comm: @x: R -> @y: R -> {add(x,y) == add(y,x) : R},
             ~unit: @x: R -> {add(x,zero) == x : R}, +x: R) -> {x == add(zero,x) : R}:
  Equal.sym(R,add(zero,x),x,Equal.trans(R,add(zero,x),add(x,zero),x,comm(zero,x),unit(x)))

def below_one(+i: Nat, h: {Nat.is_lt(i,1n) == True{} : Bool}) -> {0n == i : Nat}:
  match i:
    case 0n: {==}
    case 1n: Empty.absurd({0n == 1n : Nat}, %Equal.sym(Bool,False{},True{},h) : Bool.pick(Type,_,Unit,Empty); Unit{})
    case 2n+k: Empty.absurd({0n == 2n+k : Nat}, %Equal.sym(Bool,False{},True{},h) : Bool.pick(Type,_,Unit,Empty); Unit{})

# Retain a symbolic extent everywhere else in the surrounding graph. Only this
# one reduction needs its concrete extent, witnessed by the specialization.
def sum_once(~R: Data, ~add: R -> R -> R, ~zero: R, ~f: @+i: Nat -> R,
             ~comm: @x: R -> @y: R -> {add(x,y) == add(y,x) : R},
             ~unit: @x: R -> {add(x,zero) == x : R}, +size: Nat, h: {size == 1n : Nat}) ->
    {f(0n) == P.sum(~R,~add,~zero,~f,size) : R}:
  %Equal.sym(Nat,size,1n,h) : {f(0n) == P.sum(~R,~add,~zero,~f,_) : R}
  zero_add(~R,~add,~zero,~comm,~unit,f(0n))
