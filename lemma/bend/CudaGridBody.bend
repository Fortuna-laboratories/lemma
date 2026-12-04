# The per-thread CUDA statement before physical grid coordinates are lowered.
import Base
import ./CudaGrid.bend as G
import ./CudaSyntax.bend as S

type Expr is Data:
  Read{param: Nat, index: G.Index}
  Plus{a: Expr, b: Expr}
  Minus{a: Expr, b: Expr}
  Times{a: Expr, b: Expr}
  Negative{a: Expr}

type Body is Data:
  Direct{dest: Nat, index: G.Index, rhs: Expr}
  Declare{local: Nat, init: G.Index, dest: Nat, index: G.Index, rhs: Expr}

def binary(~make: S.Expr -> S.Expr -> S.Expr, a: Maybe<&2,S.Expr>, b: Maybe<&2,S.Expr>) -> Maybe<&2,S.Expr>:
  match a b:
    case Some{x} Some{y}: Some{make(x,y)}
    case _ _: None{}

def expr(e: Expr, +single: Bool) -> Maybe<&2,S.Expr>:
  match e:
    case Read{p,i}: Maybe.map(&2,S.Index,S.Expr,x => S.Read{p,x},G.lower_index(i,single))
    case Plus{a,b}: binary(~(x => y => S.Plus{x,y}),expr(a,single),expr(b,single))
    case Minus{a,b}: binary(~(x => y => S.Minus{x,y}),expr(a,single),expr(b,single))
    case Times{a,b}: binary(~(x => y => S.Times{x,y}),expr(a,single),expr(b,single))
    case Negative{a}: Maybe.map(&2,S.Expr,S.Expr,x => S.Negative{x},expr(a,single))

def direct(p: Nat, i: Maybe<&2,S.Index>, e: Maybe<&2,S.Expr>) -> Maybe<&2,S.Body>:
  match i e:
    case Some{x} Some{y}: Some{S.Direct{p,x,y}}
    case _ _: None{}

def declared(k: Nat, init: Maybe<&2,S.Index>, p: Nat, i: Maybe<&2,S.Index>, e: Maybe<&2,S.Expr>) -> Maybe<&2,S.Body>:
  match init i e:
    case Some{v} Some{x} Some{y}: Some{S.Declare{k,v,p,x,y}}
    case _ _ _: None{}

def lower(body: Body, +single: Bool) -> Maybe<&2,S.Body>:
  match body:
    case Direct{p,i,e}: direct(p,G.lower_index(i,single),expr(e,single))
    case Declare{k,v,p,i,e}: declared(k,G.lower_index(v,single),p,G.lower_index(i,single),expr(e,single))

# Source execution addresses memory with blockIdx.x, blockDim.x and
# threadIdx.x. No flattened lane is used to evaluate a physical expression.
def evaluate(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
             e: Expr, +block: Nat, +width: Nat, +thread: Nat, +frame: S.Locals) -> R:
  match e:
    case Read{p,i}: input(p,G.eval(i,block,width,thread,frame))
    case Plus{a,b}: add(evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
                        evaluate(~R,~add,~mul,~neg,~input,b,block,width,thread,frame))
    case Minus{a,b}: add(evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
                         neg(evaluate(~R,~add,~mul,~neg,~input,b,block,width,thread,frame)))
    case Times{a,b}: mul(evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame),
                         evaluate(~R,~add,~mul,~neg,~input,b,block,width,thread,frame))
    case Negative{a}: neg(evaluate(~R,~add,~mul,~neg,~input,a,block,width,thread,frame))

def dest(body: Body) -> Nat:
  match body:
    case Direct{p,i,e}: p
    case Declare{k,x,p,i,e}: p

def address(body: Body, +block: Nat, +width: Nat, +thread: Nat) -> Nat:
  match body:
    case Direct{p,i,e}: G.eval(i,block,width,thread,S.EmptyFrame{})
    case Declare{k,x,p,i,e}: G.eval(i,block,width,thread,S.Bound{k,G.eval(x,block,width,thread,S.EmptyFrame{})})

def result(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~input: Nat -> Nat -> R,
           body: Body, +block: Nat, +width: Nat, +thread: Nat) -> R:
  match body:
    case Direct{p,i,e}: evaluate(~R,~add,~mul,~neg,~input,e,block,width,thread,S.EmptyFrame{})
    case Declare{k,x,p,i,e}: evaluate(~R,~add,~mul,~neg,~input,e,block,width,thread,
                                      S.Bound{k,G.eval(x,block,width,thread,S.EmptyFrame{})})
