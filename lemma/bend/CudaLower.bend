# The lowering pass from a reified typed CUDA body to one vector definition.
# The binding table is the kernel's parameter order in the launch plan.
import Base
import ./CudaSyntax.bend as S
import ./CudaPointwise.bend as C
import ./Kernel.bend as K

type Binding is Data:
  Input{id: Nat}
  Output{}

def binding(params: +List<Binding>, slot: Nat) -> Maybe<&2,Binding>:
  match params slot:
    case Nil{} _: None{}
    case Con{b,bs} 0n: Some{b}
    case Con{b,bs} 1n+p: binding(bs,p)

# Determine whether the integer expression always denotes this thread's lane.
# A local is in scope only after a checked initializer. Exact widening or
# narrowing between int and unsigned preserves all admissible lane values.
def is_lane(i: S.Index, +alias: Maybe<&2,Nat>) -> Bool:
  match i:
    case S.Lane{}: True{}
    case S.Var{id}:
      match alias:
        case None{}: False{}
        case Some{key}: Nat.is_eq(key,id)
    case S.Cast{x}: is_lane(x,alias)
    case S.Number{n}: False{}

def binary(~make: C.Expr -> C.Expr -> C.Expr, left: Maybe<&2,C.Expr>, right: Maybe<&2,C.Expr>) -> Maybe<&2,C.Expr>:
  match left right:
    case Some{a} Some{b}: Some{make(a,b)}
    case _ _: None{}

def load(b: Maybe<&2,Binding>, lane: Bool) -> Maybe<&2,C.Expr>:
  match b lane:
    case Some{Input{id}} True{}: Some{C.Load{id}}
    case _ _: None{}

def expr(e: S.Expr, +params: +List<Binding>, +alias: Maybe<&2,Nat>) -> Maybe<&2,C.Expr>:
  match e:
    case S.Read{slot,i}:
      load(binding(params,slot),is_lane(i,alias))
    case S.Plus{a,b}: binary(~(x => y => C.Plus{x,y}),expr(a,params,alias),expr(b,params,alias))
    case S.Minus{a,b}: binary(~(x => y => C.Minus{x,y}),expr(a,params,alias),expr(b,params,alias))
    case S.Times{a,b}: binary(~(x => y => C.Times{x,y}),expr(a,params,alias),expr(b,params,alias))
    case S.Negative{a}: Maybe.map(&2,C.Expr,C.Expr,x => C.Negative{x},expr(a,params,alias))

def is_output(b: Maybe<&2,Binding>) -> Bool:
  match b:
    case Some{Output{}}: True{}
    case _: False{}

def gate(b: Bool, rhs: Maybe<&2,C.Expr>) -> Maybe<&2,C.Expr>:
  match b:
    case True{}: rhs
    case False{}: None{}

def store(slot: Nat, i: S.Index, rhs: S.Expr, +params: +List<Binding>, +alias: Maybe<&2,Nat>) -> Maybe<&2,C.Expr>:
  gate(is_output(binding(params,slot)),gate(is_lane(i,alias),expr(rhs,params,alias)))

def compile(body: S.Body, +params: +List<Binding>) -> Maybe<&2,C.Expr>:
  match body:
    case S.Direct{p,i,e}: store(p,i,e,params,None{})
    case S.Declare{local,x,p,i,e}:
      gate(is_lane(x,None{}),store(p,i,e,params,Some{local}))

def ir(body: S.Body, params: +List<Binding>) -> Maybe<&2,K.Defs>:
  Maybe.map(&2,C.Expr,K.Defs,e => C.compile(e),compile(body,params))
