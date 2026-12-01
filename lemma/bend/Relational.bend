# A witness prefix records the initial slots and one new row per slot per step.
# Symbols represent normalized tensor expressions. Their tags and argument
# trees in the generated problem are shared across both sides.
import Base

type Term is Data:
  Empty{}
  Op{tag: Nat, args: Term}
  Time{t: Nat}
  Pair{left: Term, right: Term}

def prefix(~row: @+t: Nat -> Term, +initial: Term, +n: Nat) -> Term:
  match n:
    case 0n: initial
    case 1n+p: Pair{prefix(~row, initial, p), row(p)}

def pair_eq(+a: Term, +b: Term, +c: Term, +d: Term,
            ab: {a == b : Term}, cd: {c == d : Term}) ->
    {Pair{a, c} == Pair{b, d} : Term}:
  left = Equal.cong(Term, Term, x => Pair{x, c}, a, b, ab)
  right = Equal.cong(Term, Term, x => Pair{b, x}, c, d, cd)
  Equal.trans(Term, Pair{a, c}, Pair{b, c}, Pair{b, d}, left, right)

# The generated base equality and per-step row equality are checked
# definitions. No invariant, tensor equality, or program equivalence is an axiom.
def prefix_eq(~f: @+t: Nat -> Term, ~g: @+t: Nat -> Term,
              ~step: @+t: Nat -> {f(t) == g(t) : Term},
              +a: Term, +b: Term, +base: {a == b : Term}, +n: Nat) ->
    {prefix(~f, a, n) == prefix(~g, b, n) : Term}:
  match n:
    case 0n: base
    case 1n+p:
      before = prefix_eq(~f, ~g, ~step, a, b, base, p)
      pair_eq(prefix(~f, a, p), prefix(~g, b, p), f(p), g(p), before, step(p))
