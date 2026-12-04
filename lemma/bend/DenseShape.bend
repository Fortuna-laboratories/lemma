# Specialization typing for reified tensor operations, checked by the independent kernel.
import Base
import ./DenseSyntax.bend as D

def at_shape(shapes: +List<+List<Nat>>, id: Nat) -> +List<Nat>:
  match shapes id:
    case Nil{} _: []
    case Con{shape,ss} 0n: shape
    case Con{shape,ss} 1n+p: at_shape(ss,p)

def ref_shape(~dims: Nat -> +List<Nat>, +locals: +List<+List<Nat>>, r: D.Ref) -> +List<Nat>:
  match r:
    case D.Arg{id}: dims(id)
    case D.Var{id}: at_shape(locals,id)

def OperandShape(~dims: Nat -> +List<Nat>, +locals: +List<+List<Nat>>, a: D.Operand,
                 +shape: +List<Nat>, +cols: Nat) -> Type:
  match a:
    case D.Vector{r}: {ref_shape(~dims,locals,r) == [cols] : +List<Nat>}
    case D.Matrix{r}: {ref_shape(~dims,locals,r) == shape : +List<Nat>}

def vector(a: D.Operand) -> Bool:
  match a:
    case D.Vector{r}: True{}
    case D.Matrix{r}: False{}

def binary_vector(a: D.Operand, +b: D.Operand) -> Bool:
  match a:
    case D.Vector{r}: vector(b)
    case D.Matrix{r}: False{}

def Rank(want: Bool, got: Bool, premise: Type) -> Type:
  match want got:
    case True{} True{}: premise
    case False{} False{}: premise
    case True{} False{}: Empty
    case False{} True{}: Empty

def BinaryShape(~dims: Nat -> +List<Nat>, +locals: +List<+List<Nat>>, +v: Bool,
                +shape: +List<Nat>, +cols: Nat, +a: D.Operand, +b: D.Operand) -> Type:
  Rank(v,binary_vector(a,b),(OperandShape(~dims,locals,a,shape,cols) & OperandShape(~dims,locals,b,shape,cols)))

def UnaryShape(~dims: Nat -> +List<Nat>, +locals: +List<+List<Nat>>, +v: Bool,
               +shape: +List<Nat>, +cols: Nat, +a: D.Operand) -> Type:
  Rank(v,vector(a),(OperandShape(~dims,locals,a,shape,cols)))

def OpShape(~dims: Nat -> +List<Nat>, ~n: Nat -> Nat, +locals: +List<+List<Nat>>,
            +v: Bool, +shape: +List<Nat>, +rows: Nat, +cols: Nat, op: D.Op) -> Type:
  match op:
    case D.Plus{a,b}: BinaryShape(~dims,locals,v,shape,cols,a,b)
    case D.Times{a,b}: BinaryShape(~dims,locals,v,shape,cols,a,b)
    case D.Minus{a}: UnaryShape(~dims,locals,v,shape,cols,a)
    case D.Relu{a}: UnaryShape(~dims,locals,v,shape,cols,a)
    case D.Matmul{s,a,b}:
      Rank(False{},v,({ref_shape(~dims,locals,a) == [rows,n(s)] : +List<Nat>} &
                       {ref_shape(~dims,locals,b) == [n(s),cols] : +List<Nat>}))

def LineShape(~dims: Nat -> +List<Nat>, ~n: Nat -> Nat, +locals: +List<+List<Nat>>,
              v: Bool, +op: D.Op, +shape: +List<Nat>) -> Type:
  match v shape:
    case True{} Con{cols,Nil{}}: OpShape(~dims,~n,locals,True{},[cols],0n,cols,op)
    case False{} Con{rows,Con{cols,Nil{}}}: OpShape(~dims,~n,locals,False{},[rows,cols],rows,cols,op)
    case _ _: Empty

def Well(~dims: Nat -> +List<Nat>, ~n: Nat -> Nat, block: D.Block, +shapes: +List<+List<Nat>>) -> Type:
  match block shapes:
    case D.Empty{} Nil{}: Unit
    case D.Line{v,op,rest} Con{head,tail}:
      LineShape(~dims,~n,tail,v,op,head) & Well(~dims,~n,rest,tail)
    case _ _: Empty

# Read the concrete specialization's table of reduction sizes.
def get(xs: +List<Nat>, i: Nat) -> Nat:
  match xs i:
    case Nil{} _: 0n
    case Con{x,rest} 0n: x
    case Con{x,rest} 1n+j: get(rest,j)
