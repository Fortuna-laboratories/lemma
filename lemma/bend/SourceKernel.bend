# The pointwise fragment of the flat IR. A program defines one real output
# tensor. PythonKernelBridge embeds it into the general flat kernel and proves
# that interpreting the embedding yields the same value.
import Base

type IExp is Data:
  IVar{k: Nat}
  IZero{}

type IList is Data:
  INil{}
  ICons{head: IExp, tail: IList}

type Exp is Data:
  Input{id: Nat, at: IList}
  Add{a: Exp, b: Exp}
  Mul{a: Exp, b: Exp}
  Neg{a: Exp}

type Defs is Data:
  One{body: Exp}

def get(env: +List<Nat>, k: Nat) -> Nat:
  match env k:
    case Nil{} _: 0n
    case Con{h,t} 0n: h
    case Con{h,t} 1n+p: get(t,p)

def index(e: IExp, +at: +List<Nat>) -> Nat:
  match e:
    case IZero{}: 0n
    case IVar{k}: get(at,k)

def indices(es: IList, +at: +List<Nat>) -> +List<Nat>:
  match es:
    case INil{}: []
    case ICons{h,t}: index(h,at) <> indices(t,at)

def eval(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
         ~t: Nat -> +List<Nat> -> R, e: Exp, +at: +List<Nat>) -> R:
  match e:
    case Input{id,pos}: t(id,indices(pos,at))
    case Add{a,b}: add(eval(~R,~add,~mul,~neg,~t,a,at),eval(~R,~add,~mul,~neg,~t,b,at))
    case Mul{a,b}: mul(eval(~R,~add,~mul,~neg,~t,a,at),eval(~R,~add,~mul,~neg,~t,b,at))
    case Neg{x}: neg(eval(~R,~add,~mul,~neg,~t,x,at))

def value(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~t: Nat -> +List<Nat> -> R, program: Defs, +at: +List<Nat>) -> R:
  match program:
    case One{e}: eval(~R,~add,~mul,~neg,~t,e,at)
