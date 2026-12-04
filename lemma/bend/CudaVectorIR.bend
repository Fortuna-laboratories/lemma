# The pointwise fragment of Kernel.Defs. Constructor names and fields match
# Kernel.bend so both checkers consume the very same materialized IR term.
# Its evaluation needs no parameterized lookups of earlier definitions.
import Base

type IExp is Data:
  IVar{k: Nat}

type IList is Data:
  INil{}
  ICons{head: IExp, tail: IList}

type Exp is Data:
  Input{id: Nat, at: IList}
  Add{a: Exp, b: Exp}
  Mul{a: Exp, b: Exp}
  Neg{a: Exp}

type Defs is Data:
  End{}
  Def{body: Exp, before: Defs}

def get(env: +List<Nat>, k: Nat) -> Nat:
  match env k:
    case Nil{} _: 0n
    case Con{h,t} 0n: h
    case Con{h,t} 1n+p: get(t,p)

def index(e: IExp, env: +List<Nat>) -> Nat:
  match e:
    case IVar{k}: get(env,k)

def indices(es: IList, +env: +List<Nat>) -> +List<Nat>:
  match es:
    case INil{}: []
    case ICons{head,tail}: index(head,env) <> indices(tail,env)

def eval(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~t: Nat -> +List<Nat> -> R,
         e: Exp, +env: +List<Nat>) -> R:
  match e:
    case Input{id,at}: t(id,indices(at,env))
    case Add{a,b}: add(eval(~R,~add,~mul,~neg,~t,a,env),eval(~R,~add,~mul,~neg,~t,b,env))
    case Mul{a,b}: mul(eval(~R,~add,~mul,~neg,~t,a,env),eval(~R,~add,~mul,~neg,~t,b,env))
    case Neg{a}: neg(eval(~R,~add,~mul,~neg,~t,a,env))

def value(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R, ~c: Nat -> R,
          ~t: Nat -> +List<Nat> -> R, +defs: Defs, back: Nat, +at: +List<Nat>) -> R:
  match defs back:
    case End{} _: c(0n)
    case Def{body, rest} 0n: eval(~R,~add,~mul,~neg,~t,body,at)
    case Def{body, rest} 1n+j: value(~R,~add,~mul,~neg,~c,~t,rest,j,at)
