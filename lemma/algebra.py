"""Generate Bend rewrites for scalar ring expressions.

Both sides are normalized by associating and sorting sums and products. Only
try distribution if that first pass cannot close the goal. Reads, reductions,
and scalar functions are atoms. Each elementary step names its axiom or a
checked library lemma and the precise occurrence being rewritten.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .core import Add, Expr, Mul, Neg, ONE, ZERO


@dataclass
class _Step:
    path: tuple[int, ...]
    result: Expr
    # Bend's rewrite takes evidence that result equals the original subterm.
    evidence: str


def _context(expr, path, replacement, render):
    """Plug replacement into the selected occurrence, as a term or Bend text."""
    if not path:
        return replacement
    arg, rest = path[0], path[1:]
    new = _context(expr.a if arg == 0 else expr.b, rest, replacement, render)
    if isinstance(expr, Neg):
        return "neg(" + new + ")" if render else Neg(new)
    a = new if arg == 0 else (render(expr.a) if render else expr.a)
    b = new if arg == 1 else (render(expr.b) if render else expr.b)
    if render:
        op = "add" if isinstance(expr, Add) else "mul"
        return f"{op}({a}, {b})"
    return type(expr)(a, b)


_RING_ARGS = "~R, ~add, ~mul, ~neg, ~(c(0n)), ~add_assoc"
_ZERO_ARGS = _RING_ARGS + ", ~add_zero, ~add_neg, ~distrib"
_NEG_ARGS = _RING_ARGS + ", ~add_comm, ~add_zero, ~add_neg, ~distrib"


def _next(expr, path, expand, render):
    if not isinstance(expr, (Add, Mul, Neg)):
        return []
    children = (expr.a,) if isinstance(expr, Neg) else (expr.a, expr.b)
    for i, child in enumerate(children):
        steps = _next(child, path + (i,), expand, render)
        if steps:
            return steps
    if isinstance(expr, Neg):
        # -(-x) is x; with `expand`, -(x + y) is -x + -y: what 1 - (1 - b) and (1 - c) * (b - a)
        # need to meet their other spellings. Each is a checked library lemma.
        inner = expr.a
        if isinstance(inner, Neg):
            dest, evidence = inner.a, f"Lem.neg_neg({_NEG_ARGS}, {render(inner.a)})"
        elif expand and isinstance(inner, Add):
            dest = Add(Neg(inner.a), Neg(inner.b))
            evidence = f"Lem.neg_add({_NEG_ARGS}, {render(inner.a)}, {render(inner.b)})"
        else:
            return []
        return [_Step(path, dest, f"Equal.sym(R, {render(expr)}, {render(dest)}, {evidence})")]

    op, a, b = type(expr), expr.a, expr.b
    name = "add" if op is Add else "mul"

    def rule(here, before, after, lemma, *args, backward=False):
        call = f"{lemma}({', '.join(render(x) for x in args)})"
        if not backward:
            call = f"Equal.sym(R, {render(before)}, {render(after)}, {call})"
        return _Step(here, after, call)

    def local(after, lemma, *args):
        return [rule(path, expr, after, lemma, *args)]

    def commute():
        return local(op(b, a), name + "_comm", a, b)

    identity = ZERO if op is Add else ONE
    if b == identity:
        return local(a, "add_zero" if op is Add else "mul_one", a)
    if a == identity:
        return commute()

    if op is Mul:
        if b == ZERO or isinstance(b, Neg):
            if b == ZERO:
                dest = ZERO
                evidence = f"Lem.mul_zero({_ZERO_ARGS}, {render(a)})"
            else:
                dest = Neg(Mul(a, b.a))
                evidence = f"Lem.mul_neg({_NEG_ARGS}, {render(a)}, {render(b.a)})"
            return [_Step(path, dest, f"Equal.sym(R, {render(expr)}, {render(dest)}, {evidence})")]
        if a == ZERO or isinstance(a, Neg):
            return commute()
        if expand:
            if isinstance(b, Add):
                return local(Add(Mul(a, b.a), Mul(a, b.b)), "distrib", a, b.a, b.b)
            if isinstance(a, Add):
                return commute()
    elif b == Neg(a):
        return local(ZERO, "add_neg", a)
    elif a == Neg(b):
        return commute()
    elif isinstance(b, Add) and b.a == Neg(a):
        # x + (-x + r): the pair is (x + -x) + r, which is 0 + r
        first = Add(Add(a, b.a), b.b)
        return [rule(path, expr, first, "add_assoc", a, b.a, b.b, backward=True),
                rule(path + (0,), first.a, ZERO, "add_neg", a)]

    if isinstance(a, op):
        return local(op(a.a, op(a.b, b)), name + "_assoc", a.a, a.b, b)
    # Right-associated chains are sorted by adjacent transpositions. Expose
    # the first two operands as a pair, swap them, then restore association.
    def key(x):
        """Sums are sorted with a negation next to what it negates, so the two cancel."""
        if op is Add and isinstance(x, Neg):
            return (render(x.a), 1)
        return (render(x), 0)

    if isinstance(b, op):
        if key(a) > key(b.a):
            first = op(op(a, b.a), b.b)
            second = op(op(b.a, a), b.b)
            return [
                rule(path, expr, first, name + "_assoc", a, b.a, b.b, backward=True),
                rule(path + (0,), first.a, second.a, name + "_comm", a, b.a),
                rule(path, second, op(b.a, op(a, b.b)), name + "_assoc", b.a, a, b.b),
            ]
    elif key(a) > key(b):
        return commute()
    return []


def normal(expr: Expr, render: Callable[[Expr], str], expand: bool = False) -> Expr:
    """Where `proof` takes one side when nothing stops it early: associated,
    sorted, and with `expand` also distributed."""
    for mode in (False, True) if expand else (False,):
        budget = 100_000
        while budget:
            steps = _next(expr, (), mode, render)
            if not steps:
                break
            for step in steps:
                expr = _context(expr, step.path, step.result, None)
            budget -= 1
    return expr


def proof(left: Expr, right: Expr, render: Callable[[Expr], str]) -> str | None:
    """Return a Bend proof body, or None when this bounded tactic finds none."""
    lines = []
    size = 0
    sides = [left, right]
    for expand in (False, True):
        for side in (0, 1):
            while sides[0] != sides[1]:
                steps = _next(sides[side], (), expand, render)
                if not steps:
                    break
                for step in steps:
                    current = sides[side]
                    hole = _context(current, step.path, "_", render)
                    other = render(sides[1 - side])
                    lhs, rhs = (hole, other) if side == 0 else (other, hole)
                    line = f"%{step.evidence} : {{{lhs} == {rhs} : R}}"
                    size += len(line)
                    # Distribution may expand exponentially. Failure leaves
                    # the original equation for another tactic or the caller.
                    if size > 2_000_000:
                        return None
                    lines.append(line)
                    sides[side] = _context(current, step.path, step.result, None)
        if sides[0] == sides[1]:
            return "\n  ".join([*lines, "{==}"])
    return None
