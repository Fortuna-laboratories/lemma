"""Index arithmetic as polynomials over the natural numbers.

An index expression is brought to a sum of monomials with positive
coefficients. A monomial is a product of atoms: variables, elements of index
tensors, and the quotients and remainders that do not simplify. `expr` prints
a polynomial back in one fixed order, so two index expressions that are the
same polynomial become the same text.

Every rewrite here holds for all natural numbers (among them: a quotient
times its divisor plus the remainder is the number, and two neighbouring
digits of a number are one digit of the larger base), with the exceptions
that need `hi`, an upper bound for each atom: a remainder below the divisor is
its own remainder, and its quotient is zero; and in a mixed-radix number the
digits below a unit do not reach the next one, so floor((S * d + T) / (c * d))
is floor(S / c) when T stays below d. Those are only used where the values are
known to stay in range (the CUDA front-end's layout reasoning).
"""
from __future__ import annotations

from math import gcd
import re

from .core import IBin, IConst, IExpr, IRead, IVar

Poly = dict  # monomial (a sorted tuple of atoms) -> positive coefficient


def _natural(name: str) -> tuple:
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in re.split(r"(\d+)", name) if part)


def _key(atom: IExpr) -> tuple:
    if isinstance(atom, IVar):
        return (0, _natural(atom.name), "")
    return (1, (), repr(atom))


def _mono(atoms) -> tuple:
    return tuple(sorted(atoms, key=_key))


def const(value: int) -> Poly:
    return {(): value} if value else {}


def add(p: Poly, q: Poly) -> Poly:
    out = dict(p)
    for m, c in q.items():
        out[m] = out.get(m, 0) + c
    return out


def mul(p: Poly, q: Poly) -> Poly:
    out: Poly = {}
    for m, c in p.items():
        for n, d in q.items():
            k = _mono(m + n)
            out[k] = out.get(k, 0) + c * d
    return out


def upper(p: Poly, hi) -> int:
    """The largest value `p` can take, given the largest value `hi(atom)` of each atom."""
    total = 0
    for m, c in p.items():
        for atom in m:
            c *= hi(atom)
        total += c
    return total


def divide(p: Poly, c: int, hi=None) -> tuple[Poly, Poly]:
    """Quotient and remainder of `p` by the positive constant `c`.

    Each coefficient q * c + r sends q to the quotient and leaves r behind:
    floor((Q * c + R) / c) = Q + floor(R / c) for natural numbers. With `hi`,
    a rest that stays below c is the remainder and adds nothing to the quotient."""
    quotient, rest = {}, {}
    for m, k in p.items():
        if k // c:
            quotient[m] = k // c
        if k % c:
            rest[m] = k % c
    if not rest or (hi is not None and upper(rest, hi) < c):
        return quotient, rest
    if hi is not None:
        # Mixed radix. Let d divide c and the coefficients of the terms S, and let the
        # other terms T stay below d. T / d is then a fraction below one beside the whole
        # number S / d, so floor((S + T) / c) = floor((S / d) / (c / d)), and what is left
        # is d * ((S / d) % (c / d)) + T.
        for d in sorted({gcd(c, k) for k in rest.values()} - {1, c}, reverse=True):
            high = {m: k // d for m, k in rest.items() if k % d == 0}
            low = {m: k for m, k in rest.items() if k % d}
            if high and upper(low, hi) < d:
                above, left = divide(high, c // d, hi)
                return add(quotient, above), add(mul(left, const(d)), low)
    inner = expr(rest)
    if isinstance(inner, IBin) and inner.op == "//" and isinstance(inner.b, IConst):
        # floor(floor(a / b) / c) = floor(a / (b * c))
        whole = IBin("//", inner.a, IConst(inner.b.value * c))
    else:
        whole = IBin("//", inner, IConst(c))
    return add(quotient, {(whole,): 1}), {(IBin("%", inner, IConst(c)),): 1}


def _quotient(y: IExpr, m: int) -> IExpr:
    """The atom for floor(y / m), with floor(floor(x / k) / m) written floor(x / (k * m))."""
    if isinstance(y, IBin) and y.op == "//" and isinstance(y.b, IConst):
        return IBin("//", y.a, IConst(y.b.value * m))
    return IBin("//", y, IConst(m))


def _digit_above(p: Poly, quotient: IExpr, rest: tuple, weight: int):
    """The monomial of `p` that holds `quotient % n`, for some n, beside the factors `rest`
    with the coefficient `weight`, and that n."""
    for mono, c in p.items():
        if c != weight or len(mono) != len(rest) + 1:
            continue
        for k, atom in enumerate(mono):
            if (isinstance(atom, IBin) and atom.op == "%" and isinstance(atom.b, IConst) and atom.a == quotient
                    and mono[:k] + mono[k + 1:] == rest):
                return mono, atom.b.value
    return None


def recompose(p: Poly) -> Poly:
    """A number from its quotient and remainder: floor(y / m) * m + y % m is y.
    Where a remainder `y % m` and the matching quotient appear with
    coefficients c and c * m beside the same factors, they become c * y.

    Two neighbouring digits likewise: (floor(y / m) % n) * m + y % m is y % (m * n),
    because y = (q' * n + s) * m + r with s < n and r < m, and s * m + r < m * n."""
    changed = True
    while changed:
        changed = False
        for mono, c in list(p.items()):
            for k, atom in enumerate(mono):
                if not (isinstance(atom, IBin) and atom.op == "%" and isinstance(atom.b, IConst)):
                    continue
                m, rest = atom.b.value, mono[:k] + mono[k + 1:]
                twin = _mono(rest + (_quotient(atom.a, m),))
                if p.get(twin) == c * m:         # only whole: a part of a digit is better left alone
                    out = {key: value for key, value in p.items() if key not in (mono, twin)}
                    p = add(out, mul(poly(atom.a), {rest: c}))
                    changed = True
                    break
                above = _digit_above(p, _quotient(atom.a, m), rest, c * m)
                if above is not None and above[0] != mono:
                    out = {key: value for key, value in p.items() if key not in (mono, above[0])}
                    p = add(out, mul(poly(IBin("%", atom.a, IConst(m * above[1]))), {rest: c}))
                    changed = True
                    break
            if changed:
                break
    return p


def poly(e: IExpr, hi=None) -> Poly:
    if isinstance(e, IVar):
        return {(e,): 1}
    if isinstance(e, IConst):
        return const(e.value)
    if isinstance(e, IRead):
        return {(IRead(e.tensor, tuple(canon(x, hi) for x in e.idx)),): 1}
    if isinstance(e, IBin):
        a, b = poly(e.a, hi), poly(e.b, hi)
        if e.op == "+":
            return recompose(add(a, b))
        if e.op == "*":
            return mul(a, b)
        if e.op in ("//", "%"):
            if set(b) == {()} and b[()] >= 1:
                quotient, rest = divide(a, b[()], hi)
                return quotient if e.op == "//" else rest
            if not a:
                return {}
            return {(IBin(e.op, expr(a), expr(b)),): 1}
    raise TypeError(e)


def expr(p: Poly) -> IExpr:
    """Print a polynomial: monomials in a fixed order, the constant last,
    each as `atom * atom * coefficient`."""
    out: IExpr | None = None
    for m in sorted((m for m in p if m), key=lambda m: tuple(_key(a) for a in m)) + ([()] if () in p else []):
        term: IExpr | None = None
        for atom in m:
            term = atom if term is None else IBin("*", term, atom)
        if term is None:
            term = IConst(p[m])
        elif p[m] != 1:
            term = IBin("*", term, IConst(p[m]))
        out = term if out is None else IBin("+", out, term)
    return IConst(0) if out is None else out


def canon(e: IExpr, hi=None) -> IExpr:
    return expr(poly(e, hi))
