# The only binding position in rt.Term is the body of tabulate. Other
# constructors and their typed metadata are represented as free algebra.
import Base

type Expr is Data:
  Atom{label: Nat}
  Free{name: Nat}
  Bound{index: Nat}
  ApplyTerm{left: Expr, right: Expr}
  Tab{size: Expr, body: Expr}

type Replacement<-V: Data> is Data:
  Keep{}
  Replace{name: Nat, value: V}

def choose(~V: Data, flag: Bool, yes: V, no: V) -> V:
  match flag:
    case True{}: yes
    case False{}: no

def free_value(~V: Data, ~free: Nat -> V, +i: Nat, change: Replacement<V>) -> V:
  match change:
    case Keep{}: free(i)
    case Replace{name, value}: choose(~V, Nat.is_eq(i, name), value, free(i))

def lookup(~V: Data, ~outer: Nat -> V, +i: Nat, env: List<&2,V>) -> V:
  match i env:
    case 0n Nil{}: outer(0n)
    case 0n x <> rest: x
    case 1n+p Nil{}: outer(1n+p)
    case 1n+p x <> rest: lookup(~V, ~outer, p, rest)

# Evaluate both sides of each substitution in the same arbitrary algebra and
# environment. A tabulation introduces a fresh Bend binder for its body.
def eval(~V: Data, ~atom: Nat -> V, ~free: Nat -> V, ~outer: Nat -> V,
         ~app: V -> V -> V, ~tab: V -> (@+x: V -> V) -> V,
         term: Expr, +env: List<&2,V>, +change: Replacement<V>) -> V:
  match term:
    case Atom{label}: atom(label)
    case Free{name}: free_value(~V, ~free, name, change)
    case Bound{index}: lookup(~V, ~outer, index, env)
    case ApplyTerm{a, b}: app(eval(~V, ~atom, ~free, ~outer, ~app, ~tab, a, env, change),
                        eval(~V, ~atom, ~free, ~outer, ~app, ~tab, b, env, change))
    case Tab{n, body}:
      size = eval(~V, ~atom, ~free, ~outer, ~app, ~tab, n, env, change)
      tab(size, +x => eval(~V, ~atom, ~free, ~outer, ~app, ~tab, body, x <> env, change))
