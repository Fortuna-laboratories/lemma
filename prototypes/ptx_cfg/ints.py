"""Integers as polynomials over bounded atoms, with floor division and remainder atoms.

The verifier's integer arithmetic: a value is a polynomial with integer coefficients
over atoms (a thread index, a loop's iteration number, a size parameter, `p // c` and
`p % c` of a polynomial p). Every atom has an interval. Bitwise instructions become
arithmetic only where the interval shows it is the same number (`x & 15` is `x % 16`
for x >= 0; `a | b` is `a + b` when a is a multiple of 2^k and 0 <= b < 2^k).
"""
from __future__ import annotations

from dataclasses import dataclass


class Unknown(Exception):
    """The arithmetic could not be shown to be exact (it may wrap, or a bitwise op has no
    arithmetic reading under the known intervals)."""


@dataclass(frozen=True)
class Atom:
    kind: str            # 'var', 'div', 'mod'
    name: str = ""
    arg: "Poly | None" = None
    c: int = 0

    def __repr__(self):
        if self.kind == "var":
            return self.name
        return f"({self.arg} {'//' if self.kind == 'div' else '%'} {self.c})"


@dataclass(frozen=True)
class Poly:
    terms: tuple           # ((monomial: tuple[Atom,...] sorted by repr, coeff), ...)

    @staticmethod
    def of(d):
        return Poly(tuple(sorted(((m, c) for m, c in d.items() if c), key=lambda t: repr(t[0]))))

    def d(self):
        return dict(self.terms)

    def __add__(self, o):
        r = self.d()
        for m, c in o.terms:
            r[m] = r.get(m, 0) + c
        return Poly.of(r)

    def __neg__(self):
        return Poly.of({m: -c for m, c in self.terms})

    def __sub__(self, o):
        return self + (-o)

    def __mul__(self, o):
        r = {}
        for m1, c1 in self.terms:
            for m2, c2 in o.terms:
                m = tuple(sorted(m1 + m2, key=repr))
                r[m] = r.get(m, 0) + c1 * c2
        return Poly.of(r)

    def const(self):
        if not self.terms:
            return 0
        if len(self.terms) == 1 and self.terms[0][0] == ():
            return self.terms[0][1]
        return None

    def __repr__(self):
        if not self.terms:
            return "0"
        return " + ".join((f"{c}" if not m else (f"{c}*" if c != 1 else "") + "*".join(map(repr, m)))
                          for m, c in self.terms)


def const(v):
    return Poly.of({(): v})


def var(name):
    return Poly.of({(Atom("var", name),): 1})


class Ranges:
    """Intervals of the variables; division and remainder atoms derive theirs."""

    def __init__(self, ranges: dict[str, tuple[int, int]]):
        self.r = dict(ranges)        # inclusive bounds
        # Data atoms: a variable that stands for one element of an integer index tensor,
        # `name -> (tensor, element Poly)`. Its interval is the tensor's spec bound.
        self.data = {}
        self._data_names = {}
        self._data_ranges = {}       # every data atom's interval, shared with narrowed copies

    def narrowed(self, ranges: dict) -> "Ranges":
        """These intervals with some replaced (a box of the threads), sharing the data atoms."""
        out = Ranges({**self.r, **ranges})
        out.data, out._data_names, out._data_ranges = self.data, self._data_names, self._data_ranges
        return out

    def data_var(self, tensor: str, element: "Poly", bound: int) -> "Poly":
        """The value of `tensor` at linear `element`, a natural below `bound` (the spec's
        `index[...] < bound`). One name per (tensor, element): the same load is the same
        atom on every path."""
        key = (tensor, element)
        name = self._data_names.get(key)
        if name is None:
            name = f"${tensor}{len(self.data)}"
            if name in self.r:
                raise Unknown(f"data atom {name} collides with a variable")
            self.data[name] = key
            self._data_names[key] = name
            self._data_ranges[name] = (0, bound - 1)
        self.r.setdefault(name, self._data_ranges[name])
        return var(name)

    def data_atoms(self, p: "Poly") -> set:
        """The data atoms `p` mentions, inside division and remainder atoms too."""
        out = set()
        for mono, _ in p.terms:
            for a in mono:
                if a.kind == "var":
                    if a.name in self.data:
                        out.add(a.name)
                else:
                    out |= self.data_atoms(a.arg)
        return out

    def atom(self, a: Atom):
        if a.kind == "var":
            return self.r[a.name] if a.name in self.r else self._data_ranges[a.name]
        lo, hi = self.of(a.arg)
        if a.kind == "div":
            return lo // a.c, hi // a.c
        return (0, a.c - 1) if lo < 0 or hi - lo + 1 >= a.c or lo % a.c > hi % a.c else (lo % a.c, hi % a.c)

    def of(self, p: Poly):
        lo = hi = 0
        for m, c in p.terms:
            mlo = mhi = 1
            for a in m:
                alo, ahi = self.atom(a)
                cands = [mlo * alo, mlo * ahi, mhi * alo, mhi * ahi]
                mlo, mhi = min(cands), max(cands)
            lo += min(c * mlo, c * mhi)
            hi += max(c * mlo, c * mhi)
        return lo, hi


def divides(c: int, p: Poly) -> bool:
    return all(k % c == 0 for _, k in p.terms)


def _gcd_out(p: Poly, c: int):
    """p = g * p' and c = g * c' for the largest g dividing c and every coefficient."""
    from math import gcd
    g = c
    for _, k in p.terms:
        g = gcd(g, k)
    if g <= 1:
        return p, c, 1
    return Poly.of({m: k // g for m, k in p.terms}), c // g, g


def _quotient(p: Poly, c: int) -> Poly:
    """The part of p that is c times a polynomial: every coefficient that c divides, and
    of a positive coefficient k the multiple c (k // c). Then p = c q + rest with rest's
    coefficients those c does not divide (a positive one reduced below c), so that
    p // c = q + rest // c and p % c = rest % c over the integers."""
    return Poly.of({m: k // c for m, k in p.terms if k % c == 0 or k > 0})


def div(p: Poly, c: int, R: Ranges) -> Poly:
    """floor(p / c) for p >= 0."""
    p, c, _ = _gcd_out(p, c)
    if c == 1:
        return p
    q = _quotient(p, c)
    rest = p - q * const(c)
    lo, hi = R.of(rest)
    if 0 <= lo and hi < c:
        return q
    if lo < 0:
        raise Unknown(f"({p}) // {c} of a value that may be negative")
    k = q.const()
    if not rest.terms:
        return q
    return q + Poly.of({(Atom("div", arg=rest, c=c),): 1})


def mod(p: Poly, c: int, R: Ranges) -> Poly:
    p, c, g = _gcd_out(p, c)
    if g > 1:
        return mod(p, c, R) * const(g)
    if c == 1:
        return const(0)
    q = _quotient(p, c)
    rest = p - q * const(c)
    lo, hi = R.of(rest)
    if 0 <= lo and hi < c:
        return rest
    if lo < 0:
        raise Unknown(f"({p}) % {c} of a value that may be negative")
    return Poly.of({(Atom("mod", arg=rest, c=c),): 1})


def to_iexpr(p: Poly):
    """The polynomial as a Lemma index expression (natural numbers: no negative coefficients)."""
    from lemma.core import IBin, IConst, IVar

    def atom(a):
        if a.kind == "var":
            return IVar(a.name)
        return IBin("//" if a.kind == "div" else "%", to_iexpr(a.arg), IConst(a.c))

    out = None
    for m, c in sorted(p.terms, key=lambda t: t[0] == ()):        # the constant last: 8 * m + 1
        if c < 0:
            raise Unknown(f"negative coefficient in {p}")
        t = IConst(c)
        for a in m:
            t = atom(a) if t == IConst(1) else IBin("*", t, atom(a))
        if out is not None and m == () and 1 < c <= 16:     # 8 * m + 3 as ((8 * m + 1) + 1) + 1:
            for _ in range(c):                              # each step is one term of a running sum
                out = IBin("+", out, IConst(1))
            continue
        out = t if out is None else IBin("+", out, t)
    return out if out is not None else IConst(0)


def from_iexpr(e, R: Ranges) -> Poly:
    from lemma.core import IBin, IConst, IVar
    if isinstance(e, int):
        return const(e)
    if isinstance(e, IConst):
        return const(e.value)
    if isinstance(e, IVar):
        return var(e.name)
    if isinstance(e, IBin):
        a, b = from_iexpr(e.a, R), from_iexpr(e.b, R)
        if e.op == "+": return a + b
        if e.op == "*": return a * b
        if e.op == "//" and b.const(): return div(a, b.const(), R)
        if e.op == "%" and b.const(): return mod(a, b.const(), R)
    raise Unknown(f"index {e}")


def canonical(expr, R: Ranges):
    """Every index expression and sum bound of a Lemma expression in this module's normal form."""
    from lemma import core
    return core.map_index(expr, lambda x: to_iexpr(from_iexpr(x, R)))
