# A CUDA scalar expression at one lane. Its inputs are immutable float
# vectors. The frontend binds a Load ID to the corresponding kernel argument.
import Base
import ./Kernel.bend as K

type Expr is Data:
  Load{id: Nat}
  Plus{a: Expr, b: Expr}
  Minus{a: Expr, b: Expr}
  Times{a: Expr, b: Expr}
  Negative{a: Expr}

# Meaning of the source AST over Lemma's scalar arithmetic model.
def denote(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
           ~t: Nat -> +List<Nat> -> R, e: Expr, +lane: Nat) -> R:
  match e:
    case Load{id}: t(id, [lane])
    case Plus{a,b}: add(denote(~R,~add,~mul,~neg,~t,a,lane), denote(~R,~add,~mul,~neg,~t,b,lane))
    case Minus{a,b}: add(denote(~R,~add,~mul,~neg,~t,a,lane), neg(denote(~R,~add,~mul,~neg,~t,b,lane)))
    case Times{a,b}: mul(denote(~R,~add,~mul,~neg,~t,a,lane), denote(~R,~add,~mul,~neg,~t,b,lane))
    case Negative{a}: neg(denote(~R,~add,~mul,~neg,~t,a,lane))

def lower(e: Expr) -> K.Exp:
  match e:
    case Load{id}: K.Input{id, K.ICons{K.IVar{0n}, K.INil{}}}
    case Plus{a,b}: K.Add{lower(a), lower(b)}
    case Minus{a,b}: K.Add{lower(a), K.Neg{lower(b)}}
    case Times{a,b}: K.Mul{lower(a), lower(b)}
    case Negative{a}: K.Neg{lower(a)}

def compile(e: Expr) -> K.Defs:
  K.Def{lower(e), K.End{}}

# Binary congruence lets each operator reuse both induction hypotheses.
def cong2(~R: Data, ~op: R -> R -> R, +a: R, +b: R, +x: R, +y: R,
          ha: {a == x : R}, hb: {b == y : R}) -> {op(a,b) == op(x,y) : R}:
  %hb : {op(a,b) == op(x,_) : R}
  Equal.cong(R,R,z => op(z,b),a,x,ha)

# Every lane's compiled expression evaluates to its source value, for all
# input contents and arithmetic interpretations. The unused IR interpretations
# are universally quantified too.
def sound(~R: Data, ~add: R -> R -> R, ~mul: R -> R -> R, ~neg: R -> R,
          ~fn: Nat -> R -> R, ~c: Nat -> R, ~t: Nat -> +List<Nat> -> R,
          ~ix: Nat -> Nat -> Nat -> Nat, ~io: Nat -> Nat -> Nat -> Nat, ~n: Nat -> Nat,
          +e: Expr, +lane: Nat) ->
    {K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(e),0n,[lane]) ==
     denote(~R,~add,~mul,~neg,~t,e,lane) : R}:
  match e:
    case Load{id}: {==}
    case Plus{a,b}:
      cong2(~R,~add,
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(a),0n,[lane]),
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(b),0n,[lane]),
        denote(~R,~add,~mul,~neg,~t,a,lane), denote(~R,~add,~mul,~neg,~t,b,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,a,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,b,lane))
    case Minus{a,b}:
      cong2(~R,~(+x => +y => add(x,neg(y))),
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(a),0n,[lane]),
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(b),0n,[lane]),
        denote(~R,~add,~mul,~neg,~t,a,lane), denote(~R,~add,~mul,~neg,~t,b,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,a,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,b,lane))
    case Times{a,b}:
      cong2(~R,~mul,
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(a),0n,[lane]),
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(b),0n,[lane]),
        denote(~R,~add,~mul,~neg,~t,a,lane), denote(~R,~add,~mul,~neg,~t,b,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,a,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,b,lane))
    case Negative{a}:
      Equal.cong(R,R,neg,
        K.value(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,compile(a),0n,[lane]),
        denote(~R,~add,~mul,~neg,~t,a,lane),
        sound(~R,~add,~mul,~neg,~fn,~c,~t,~ix,~io,~n,a,lane))
