# The typed clang syntax consumed by the pointwise CUDA frontend. A body
# describes one thread executing one store. Parameter and local IDs denote
# resolved declarations; a Read parameter is an immutable float buffer.
import Base

type Index is Data:
  Lane{}
  Var{id: Nat}
  Cast{value: Index}
  Number{n: Nat}

type Expr is Data:
  Read{param: Nat, index: Index}
  Plus{a: Expr, b: Expr}
  Minus{a: Expr, b: Expr}
  Times{a: Expr, b: Expr}
  Negative{a: Expr}

type Body is Data:
  Direct{dest: Nat, index: Index, rhs: Expr}
  Declare{local: Nat, init: Index, dest: Nat, index: Index, rhs: Expr}

type Locals is Data:
  EmptyFrame{}
  Bound{id: Nat, value: Nat}

# The reader restricts variables to initialized locals in scope. The zero
# cases merely make lookup total on malformed syntax. Integers and casts
# admitted by the reader are exact on the reachable range of threadIdx.x.
def lookup(frame: Locals, id: Nat) -> Nat:
  match frame:
    case EmptyFrame{}: 0n
    case Bound{key,value}: Bool.pick(Nat,Nat.is_eq(key,id),value,0n)

def index_value(e: Index, +lane: Nat, +frame: Locals) -> Nat:
  match e:
    case Lane{}: lane
    case Var{id}: lookup(frame,id)
    case Cast{x}: index_value(x,lane,frame)
    case Number{n}: n

# Input memory is addressed by parameter ordinal and the evaluated CUDA
# subscript. Arithmetic follows Lemma's abstract scalar interpretation.
def evaluate(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
             ~input: Nat -> Nat -> R, e: Expr, +lane: Nat, +frame: Locals) -> R:
  match e:
    case Read{param,i}: input(param,index_value(i,lane,frame))
    case Plus{a,b}: add(evaluate(~R,~add,~mul,~neg,~input,a,lane,frame),
                        evaluate(~R,~add,~mul,~neg,~input,b,lane,frame))
    case Minus{a,b}: add(evaluate(~R,~add,~mul,~neg,~input,a,lane,frame),
                         neg(evaluate(~R,~add,~mul,~neg,~input,b,lane,frame)))
    case Times{a,b}: mul(evaluate(~R,~add,~mul,~neg,~input,a,lane,frame),
                         evaluate(~R,~add,~mul,~neg,~input,b,lane,frame))
    case Negative{a}: neg(evaluate(~R,~add,~mul,~neg,~input,a,lane,frame))

def dest(body: Body) -> Nat:
  match body:
    case Direct{p,i,e}: p
    case Declare{k,x,p,i,e}: p

def address(body: Body, +lane: Nat) -> Nat:
  match body:
    case Direct{p,i,e}: index_value(i,lane,EmptyFrame{})
    case Declare{k,x,p,i,e}: index_value(i,lane,Bound{k,index_value(x,lane,EmptyFrame{})})

def result(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
           ~input: Nat -> Nat -> R, body: Body, +lane: Nat) -> R:
  match body:
    case Direct{p,i,e}: evaluate(~R,~add,~mul,~neg,~input,e,lane,EmptyFrame{})
    case Declare{k,x,p,i,e}:
      evaluate(~R,~add,~mul,~neg,~input,e,lane,Bound{k,index_value(x,lane,EmptyFrame{})})
