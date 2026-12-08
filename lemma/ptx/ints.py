"""Integers as polynomials over bounded atoms, with floor division and remainder atoms.

The verifier's integer arithmetic: a value is a polynomial with integer coefficients
over atoms (a thread index, a loop's iteration number, a size parameter, `p // c` and
`p % c` of a polynomial p). Every atom has an interval. Bitwise instructions become
arithmetic only where the interval shows it is the same number (`x & 15` is `x % 16`
for x >= 0; `a | b` is `a + b` when a is a multiple of 2^k and 0 <= b < 2^k).
"""
from __future__ import annotations

from dataclasses import dataclass


DEVICE_VAR = "u0"            # the rank of a launch on several GPUs (vc.Devices)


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


def _unnest(p: "Poly"):
    """(a A + y, a) when p = A + y // a, with that quotient atom's coefficient 1 and the
    only such one: A + y // a = (a A + y) // a for integer A, so (A + y // a) // c is
    (a A + y) // (a c) (f_divdiv in schemas.py), or None."""
    ones = [m for m, k in p.terms if k == 1 and len(m) == 1 and m[0].kind == "div"]
    if len(ones) != 1:
        return None
    at = ones[0][0]
    rest = {m: k for m, k in p.terms if m != ones[0]}
    if any(at in m for m in rest):
        return None
    return Poly.of({m: k * at.c for m, k in rest.items()}) + at.arg, at.c


def _quotient_atom(x: "Poly", c: int):
    """The atom div() makes of `x // c` beside the remainder atom `x % c`, where that
    quotient is one atom (no whole part split off), or None. Mirrors div's steps."""
    arg = x
    while True:                    # as div() normalizes: the gcd out, then one quotient
        arg, c, _ = _gcd_out(arg, c)
        un = _unnest(arg) if c > 1 else None
        if un is None:
            break
        arg, c = un[0], un[1] * c
    if c == 1 or _quotient(arg, c).terms:
        return None
    return Atom("div", arg=arg, c=c)


def _rejoin(d: dict) -> dict:
    """k c (x // c) + k (x % c) is k x (x >= 0, as every atom's argument is)."""
    again = True
    while again:
        again = False
        for mono, k in list(d.items()):
            if not k or len(mono) != 1 or mono[0].kind != "mod":
                continue
            m = mono[0]
            q = _quotient_atom(m.arg, m.c)
            if q is not None and d.get((q,), 0) == k * m.c:
                q = (q,)
                del d[mono], d[q]
                for xm, xc in m.arg.terms:
                    d[xm] = d.get(xm, 0) + k * xc
                again = True
                break
    return d


def normal(p: Poly, R: Ranges) -> Poly:
    """p in the literal domain's normal form (literal.LitTerms keeps every integer in it, and
    bitproof.check_symbolic reads Bend's arithmetic through it): every atom rebuilt by
    div and mod, and a quotient and its remainder rejoined, k c (x // c) + k (x % c) = k x
    (f_qr), so a store index nvcc splits and joins again (step's `(i // 3584) 3584 +
    ((i // 28) % 128) 28 + i % 28`) is `i`. An identity of the naturals, which every atom's
    argument is; sums elsewhere keep their terms (vc._rejoin rejoins those it needs).
    Trusted: test_int_parity.py checks it by evaluation."""
    out = {}
    for mono, k in p.terms:
        t = const(k)
        for a in mono:
            if a.kind == "var":
                f = Poly.of({(a,): 1})
            else:
                arg = normal(a.arg, R)
                f = div(arg, a.c, R) if a.kind == "div" else mod(arg, a.c, R)
            t = t * f
        for m, c in t.terms:
            out[m] = out.get(m, 0) + c
    return Poly.of(_rejoin(out))


def split_negative(p: Poly, R: Ranges):
    """p with no negative coefficient, or None. A term -k (x // c) is cancelled where p
    holds a x for a = ceil(k / c): a x = a c (x // c) + a (x % c) (f_qr, f_divdiv: true
    of every natural x), so p = (a c - k) (x // c) + a (x % c) + the rest. nvcc's `4 i - 23 (i // 6)`
    (a mad by -23) is `i // 6 + 12 ((i // 3) % 2) + 4 (i % 3)`, x % c written as its
    digits(c); the add-back `tx - tx // 7` is
    `6 (tx // 7) + tx % 7`. Any other negative term (a negative constant, a variable)
    refuses. Mirrored by bitproof.Writer._difference, which proves the same rewrite in
    Bend; test_int_parity.py checks both by evaluation."""
    d = dict(p.d())
    for _ in range(8):
        neg = sorted(((m, k) for m, k in d.items() if k < 0), key=lambda t: repr(t[0]))
        if not neg:
            return Poly.of(d)
        mono, k = neg[0]
        if len(mono) != 1 or mono[0].kind != "div" or any(c <= 0 for _, c in mono[0].arg.terms):
            return None
        at = mono[0]
        x, c = at.arg, at.c
        a = -(-(-k) // c)
        if any(d.get(m, 0) < a * xc for m, xc in x.terms):
            return None
        for m, xc in x.terms:
            d[m] = d[m] - a * xc
        d[mono] = d[mono] + a * c
        P = 1
        for ci in digits(c):          # x % c as its mixed-radix digits
            for m, xc in mod(div(x, P, R), ci, R).terms:
                d[m] = d.get(m, 0) + a * P * xc
            P *= ci
        d = {m: v for m, v in d.items() if v}
    return None


def digits(c: int) -> list:
    """The radices split_negative writes x % c in, least significant first: c's prime
    powers, the largest prime first (x % 6 is 3 ((x // 3) % 2) + x % 3, as a reader of
    an (n, 2, 3) array numbers it). bitproof.Writer._expand proves the same digits."""
    out, n, f = [], c, 2
    while f * f <= n:
        if n % f == 0:
            q = 1
            while n % f == 0:
                n //= f
                q *= f
            out.append((f, q))
        f += 1
    if n > 1:
        out.append((n, n))
    return [q for _, q in sorted(out, reverse=True)]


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
    """The part of p that is c times a polynomial: every term whose coefficient c divides,
    and of a positive constant the multiple c (k // c). Then p = c q + rest, so that
    p // c = q + rest // c and p % c = rest % c over the integers: `(tx + 22) % 10` is
    `(tx + 2) % 10`, and `8 % 3` is 2."""
    return Poly.of({m: k // c for m, k in p.terms if k % c == 0 or (m == () and k > 0)})


def div(p: Poly, c: int, R: Ranges) -> Poly:
    """floor(p / c) for p >= 0. A quotient of a quotient is one quotient: (A + y // a) // c
    is (a A + y) // (a c) for integer A (f_divdiv in schemas.py), so `(i // 2) // 7` and
    `i // 14` are one polynomial."""
    p, c, _ = _gcd_out(p, c)
    if c == 1:
        return p
    un = _unnest(p)
    if un is not None:
        return div(un[0], un[1] * c, R)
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

    def ranked(a):
        return a.name == DEVICE_VAR if a.kind == "var" else any(ranked(b) for m, _ in a.arg.terms for b in m)

    device = Poly.of({m: c for m, c in p.terms if any(ranked(a) for a in m)})
    if device.terms:
        # a rank's offset in front, its variable before its stride, the rest after it:
        # `u0 * 4096 + (8 * m + 1)`, as a spec writes a rank's block, `u0 * 4096 + k`, and a
        # sum read there is peeled at k = 8 * m + 1 (Bend's prover does not reorder an
        # index sum). A peer's rank is a rank too: `((u0 + 1) % 2) * 32 + k`, as the spec's
        # `v * 32 + k` once its sum over ranks is peeled. Without a rank, the form below is
        # unchanged.
        dev = None
        for m, c in device.terms:
            if c < 0:
                raise Unknown(f"negative coefficient in {p}")
            t = None
            for a in m:
                t = atom(a) if t is None else IBin("*", t, atom(a))
            t = t if c == 1 else IBin("*", t, IConst(c))
            dev = t if dev is None else IBin("+", dev, t)
        rest = p - device
        return dev if not rest.terms else IBin("+", dev, to_iexpr(rest))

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
    """Every index expression and sum bound of a Lemma expression in this module's normal form.

    A reduction's own variable is ranged over [0, size - 1] in its body (size an upper
    bound of the size under R where it is an index expression), so `j // 28` and `j % 28`
    of a sum's j have a normal form. Sound: the body is only ever read at those j; when
    the size may be 0 the body is never read and any range will do. The variable shadows
    an outer one of the same name inside the body only, as Lemma's scoping does."""
    from lemma import core

    def idx(x, R):
        return to_iexpr(from_iexpr(x, R))

    def walk(e, R):
        if isinstance(e, core.Reduction):
            if isinstance(e.size, int):
                size, hi = e.size, e.size - 1
            else:
                p = from_iexpr(e.size, R)
                size, hi = core.literal(to_iexpr(p)), R.of(p)[1] - 1
            body = walk(e.body, R.narrowed({e.var: (0, max(hi, 0))}))
            return type(e)(e.var, size, body, walk(e.init, R))
        if isinstance(e, (core.Add, core.Mul)):
            return type(e)(walk(e.a, R), walk(e.b, R))
        if isinstance(e, core.Neg):
            return core.Neg(walk(e.a, R))
        if isinstance(e, core.Fn):
            return core.Fn(e.name, walk(e.a, R))
        if isinstance(e, core.Select):
            return core.Select(idx(e.i, R), idx(e.j, R), walk(e.a, R), walk(e.b, R))
        if isinstance(e, core.Scan):
            return core.Scan(walk(e.base, R), walk(e.step, R))
        return core.map_index(e, lambda x: idx(x, R))     # leaves: Const, Read, Rand, Prev
    return walk(expr, R)


# Exclusive or --------------------------------------------------------------------------
#
# No atom of its own: every consumer of a polynomial (vc's substitution, evaluation and
# rejoining, Lemma's index expressions) knows only variables, floor division and remainder,
# and would misread a new kind. a ^ b is written in those, bit by bit, exactly:
#
#     a ^ b = 2^k (a // 2^k) + sum_{i<k} 2^i ((a // 2^i + b // 2^i) % 2)     (0 <= b < 2^k)
#
# bit i of a ^ b is the parity of bit i of a plus bit i of b, and a // 2^i is congruent to
# bit i of a modulo 2. b is the operand with the smaller range (k its width), so the part
# of a above it passes through untouched. bitproof.Writer._xor proves the same expansion
# from the instruction (f_xorbits<k>, schemas.py), so the polynomial vc uses is the one Bend
# certifies. The expansion is commutative as a polynomial (the bits' sums are), and a ^ 0,
# a ^ a and a constant pair fold to the expansion's own value.

XOR_BITS = 12          # the widest operand an expansion is written for (a swizzle key is 3-7 bits;
                       # schemas.py tests f_xorbits<k> up to k = 12)


def xor_shape(a: Poly, b: Poly, R: "Ranges"):
    """(k, s): the width k of the smaller operand (s = 0: a, 1: b) the expansion takes bit
    by bit. Both operands must be natural numbers; the smaller below 2^XOR_BITS."""
    (la, ha), (lb, hb) = R.of(a), R.of(b)
    if la < 0 or lb < 0:
        raise Unknown(f"xor of {a} and {b}, which may be negative")
    s = 0 if (ha, repr(a)) < (hb, repr(b)) else 1
    k = (ha if s == 0 else hb).bit_length()
    if k > XOR_BITS:
        raise Unknown(f"xor of {a} and {b}: both operands wider than {XOR_BITS} bits")
    return k, s


def xor_bit(a: Poly, b: Poly, i: int, R: "Ranges") -> Poly:
    """Bit i of a ^ b, (a // 2^i + b // 2^i) % 2."""
    P = 1 << i
    return mod(div(a, P, R) + div(b, P, R), 2, R)


def xor(a: Poly, b: Poly, R: "Ranges") -> Poly:
    """a ^ b for natural a and b, as the bit expansion above (exact)."""
    ca, cb = a.const(), b.const()
    if ca is not None and cb is not None:
        if ca < 0 or cb < 0:
            raise Unknown(f"xor of {ca} and {cb}, which may be negative")
        return const(ca ^ cb)
    if a == b:
        xor_shape(a, b, R)               # naturals only
        return const(0)                  # f_xor_self
    k, s = xor_shape(a, b, R)
    big, small = (b, a) if s == 0 else (a, b)
    out = div(big, 1 << k, R) * const(1 << k)
    for i in range(k):
        out = out + xor_bit(big, small, i, R) * const(1 << i)
    return out


def parity(x: Poly, R: "Ranges") -> Poly:
    """x % 2 for a natural x, simplified: a term k (y % m) with m even is k y modulo 2 and
    coefficients count modulo 2, so ((a + b) % 2 + b) % 2 is a % 2 (an xor undone). The
    same number as ints.mod(x, 2); used where a solved digit should read plainly
    (threads.invert), never in a certified polynomial."""
    d = dict(x.d())
    changed = True
    while changed:
        changed = False
        for mono, k in list(d.items()):
            if k > 0 and len(mono) == 1 and mono[0].kind == "mod" and mono[0].c % 2 == 0:
                del d[mono]
                for m, c in mono[0].arg.terms:
                    d[m] = d.get(m, 0) + k * c
                changed = True
                break
    d = {m: c % 2 for m, c in d.items() if c % 2}
    return mod(Poly.of(d), 2, R)


def bits_join(p: Poly, n: int, R: "Ranges") -> Poly:
    """p written as sum_{j<n} 2^j ((q // 2^j) % 2) for a natural q < 2^n, read as q; else p."""
    cands = []
    for mono, c in p.terms:
        if c == 1 and len(mono) == 1:
            a = mono[0]
            cands.append(a.arg if a.kind == "mod" and a.c == 2 else Poly.of({mono: 1}))
    for q in cands:
        lo, hi = R.of(q)
        if lo < 0 or hi >= 1 << n:
            continue
        want = const(0)
        for j in range(n):
            want = want + mod(div(q, 1 << j, R), 2, R) * const(1 << j)
        if want == p:
            return q
    return p
