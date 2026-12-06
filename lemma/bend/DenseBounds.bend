# Inspect read coordinates in the actual flat IR terms.
import Base
import ./Kernel.bend as K

# Exact rank and a strict bound on every coordinate.
def Within(shape: +List<Nat>, at: +List<Nat>) -> Type:
  match shape at:
    case Nil{} Nil{}: Unit
    case Con{n,ns} Con{i,js}: {Nat.is_lt(i,n) == True{} : Bool} & Within(ns,js)
    case _ _: Empty

def Safe(~dims: Nat -> +List<Nat>, ~locals: Nat -> +List<Nat>,
         ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
         e: K.Exp, +at: +List<Nat>) -> Type:
  match e:
    case K.Const{id}: Unit
    case K.Input{id,pos}: Within(dims(id),K.indices(~ix,~io,~n,pos,at))
    case K.Local{id,pos}: Within(locals(id),K.indices(~ix,~io,~n,pos,at))
    case K.Add{a,b}: Safe(~dims,~locals,~ix,~io,~n,a,at) & Safe(~dims,~locals,~ix,~io,~n,b,at)
    case K.Mul{a,b}: Safe(~dims,~locals,~ix,~io,~n,a,at) & Safe(~dims,~locals,~ix,~io,~n,b,at)
    case K.Neg{a}: Safe(~dims,~locals,~ix,~io,~n,a,at)
    case K.Fn{code,a}: Safe(~dims,~locals,~ix,~io,~n,a,at)
    case K.Sum{size,init,body}:
      Safe(~dims,~locals,~ix,~io,~n,init,at) &
      (@+k: Nat -> @+hk: {Nat.is_lt(k,K.index(~ix,~io,~n,size,at)) == True{} : Bool} ->
        Safe(~dims,~locals,~ix,~io,~n,body,k <> at))
    case _: Empty

# Extract the read coordinates from the certified body of a flatten operation.
def read_positions(e: K.Exp) -> K.IList:
  match e:
    case K.Input{id,pos}: pos
    case K.Local{id,pos}: pos
    case _: K.INil{}
