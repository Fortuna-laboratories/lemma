# The packed tensor ABI is row-major. The two definitions below are its
# forward Horner address and its logical coordinate at a given trailing stride.
import Base
import ./SequenceOrder.bend as O
import ./NativeIndex.bend as I

type Axes is Data:
  Scalar{}
  Axis{width: Nat, coordinate: Nat, inner: Axes}

def address(axes: Axes, base: Nat) -> Nat:
  match axes:
    case Scalar{}: base
    case Axis{w,x,t}: address(t, Nat.add(Nat.mul(base,w), x))

def coordinate(flat: Nat, width: Nat, stride: Nat) -> Nat:
  Nat.mod(Nat.div(flat,stride),width)

def step(+w: Nat, +base: Nat, +x: Nat) -> Nat:
  match w:
    case 0n: Nat.add(Nat.mul(base,0n), x)
    case 1n+p:
      match p:
        case 0n: Nat.add(base,x)
        case 1n+q: Nat.add(Nat.mul(base,2n+q),x)

def packed(axes: Axes, base: Nat) -> Nat:
  match axes:
    case Scalar{}: base
    case Axis{w,x,t}: packed(t, step(w,base,x))

def times_one(+x: Nat) -> {Nat.mul(x,1n) == x : Nat}:
  match x:
    case 0n: {==}
    case 1n+p: Equal.cong(Nat,Nat,z => 1n+z,Nat.mul(p,1n),p,times_one(p))

def step_ok(+w: Nat, +base: Nat, +x: Nat) -> {step(w,base,x) == Nat.add(Nat.mul(base,w),x) : Nat}:
  match w:
    case 0n: {==}
    case 1n+p:
      match p:
        case 0n: Equal.cong(Nat,Nat,z => Nat.add(z,x),base,Nat.mul(base,1n),Equal.sym(Nat,Nat.mul(base,1n),base,times_one(base)))
        case 1n+q: {==}

def packed_ok(+axes: Axes, +base: Nat) -> {packed(axes,base) == address(axes,base) : Nat}:
  match axes:
    case Scalar{}: {==}
    case Axis{w,x,t}:
      %step_ok(w,base,x) : {packed(t,step(w,base,x)) == address(t,_) : Nat}
      packed_ok(t,step(w,base,x))

def div_unit_go(+n: Nat, +d: Nat) -> {I.quotient(n,0n,d,0n) == Nat.add(n,d) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.trans(Nat,I.quotient(p,0n,1n+d,0n),Nat.add(p,1n+d),1n+Nat.add(p,d),
                  div_unit_go(p,1n+d), O.plus_succ(p,d))

def div_one(+i: Nat) -> {Nat.div(i,1n) == i : Nat}:
  Equal.trans(Nat,Nat.div(i,1n),Nat.add(i,0n),i,div_unit_go(i,0n),O.plus_zero(i))

def zero_value(+x: Nat, p: O.Le(x,0n)) -> {x == 0n : Nat}:
  match x:
    case 0n: {==}
    case 1n+s: O.absurd({1n+s == 0n : Nat},p)

def unit_axis(+i: Nat, +stride: Nat) -> {0n == coordinate(i,1n,stride) : Nat}:
  +q = Nat.div(i,stride)
  Equal.sym(Nat,Nat.mod(q,1n),0n,zero_value(Nat.mod(q,1n),I.modulo(q,0n)))

def unsplit(+x: Nat, +k: Nat, p: O.Le(x,k)) -> {x == Nat.mod(x,1n+k) : Nat}:
  eq = Equal.trans(Nat,Nat.mod(x,1n+k),Nat.add(x,0n),x,I.before_wrap(x,k,0n,0n,p),O.plus_zero(x))
  Equal.sym(Nat,Nat.mod(x,1n+k),x,eq)
