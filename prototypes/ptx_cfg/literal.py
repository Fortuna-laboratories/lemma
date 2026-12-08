"""Keep, beside each integer's exact value, the tree of instructions that computed it, and
collect every such tree a kernel's paths compute (for bitproof.py)."""
from __future__ import annotations

import re

import ints
import sem
import symbolic
from symbolic import I

T31, WORD = 1 << 31, 1 << 32
NEGATIVE = "negative immediate in a natural-number certificate"


class Pending:
    """A word with no natural-number reading of its own: a negative immediate, or a step of
    `mul.hi.s32 a, m` (nvcc lowers it to sign extensions, a 64-bit product and a shift by
    32). Only the shapes in LitTerms consume one. It is not an `I`, so every other consumer
    (comparisons, floats, stores) refuses it, and its `p` raises."""

    def __init__(self, kind, w, word=None, a=None):
        self.kind, self.w, self.word, self.a = kind, w, word, a      # a: the dividend, an I

    @property
    def p(self):
        raise symbolic.Unknown(NEGATIVE)

    def __repr__(self):
        return f"Pending({self.kind}, {self.word})"


def name(v: str) -> str:
    return re.sub(r"\W", "_", {"@": "p", "&": "s"}.get(v[0], "") + v[1:] if v[0] in "@&" else v)


def of_poly(p) -> tuple:
    out = None
    for mono, c in sorted(p.terms, key=lambda t: t[0] == ()):
        t = ("c", c)
        for a in mono:
            if a.kind == "var":
                at = ("var", name(a.name))
            else:
                at = ("div" if a.kind == "div" else "mod", of_poly(a.arg), a.c)
            t = at if t == ("c", 1) else ("mul", at, t)
        if c < 0:
            raise symbolic.Unknown("negative coefficient in a natural-number certificate")
        out = t if out is None else ("add", out, t)
    return out if out is not None else ("c", 0)


def tree(x: I):
    return x.t if x.t is not None else of_poly(x.p)


def high_word(t):
    """(dividend tree, multiplier word) when `t` is a 32-bit high word bitproof.py reads as
    (a m) // 2^32: `mul.hi.s32 a, m` for m < 2^31, or, for m >= 2^31, that high word plus
    a (nvcc's add-back). The shape a shift of it may turn into a // d (Magic.bend)."""
    if t and t[0] == "mulhi" and t[2] < T31:
        return t[1], t[2]
    if (t and t[0] == "wrap" and t[1][0] == "add" and t[1][1][0] == "mulhi"
            and t[1][1][1] == t[1][2] and T31 <= t[1][1][2] < WORD):
        return t[1][2], t[1][1][2]
    return None


def magic(S, m, A):
    """d with floor(a m / S) = floor(a / d) for every 0 <= a < A, or None (Magic.bend's
    premises: m d = S + e, e A <= S)."""
    d = -(-S // m)
    return d if (m * d - S) * A <= S else None


class LitTerms(symbolic.Terms):
    def __init__(self, ranges):
        super().__init__(ranges)
        self.results = {}
        self.hi = {}          # high-word tree -> (dividend polynomial, multiplier word)

    def iconst(self, v, w):
        if v < 0:
            if w != 32 or v < -T31:          # a 32-bit word: a mask or a mul.hi.s32 multiplier
                raise symbolic.Unknown(NEGATIVE)
            return Pending("imm", w, v + WORD)
        return I(super().iconst(v, w).p, w, ("c", v))

    def _dividend(self, x):
        lo, hi = self.R.of(x.p)
        if not 0 <= lo or not hi < T31:
            raise symbolic.Unknown(f"a signed product of {x.p}, which may leave [0, 2^31)")
        return x

    def _pending(self, name_, ty, args):
        """The instruction shapes that consume a Pending word."""
        n = len(args)
        if name_ == "mul" and ty == "s64" and n == 2:
            x, m = args if isinstance(args[1], Pending) else args[::-1]
            if (isinstance(m, Pending) and m.kind == "sext" and isinstance(x, I)
                    and x.t is not None and x.t[0] == "sext"):
                return Pending("prod", 64, m.word, self._dividend(I(x.p, 32, x.t[1])))
        if (name_ == "shr" and ty == "s64" and n == 2 and getattr(args[0], "kind", None) == "prod"
                and isinstance(args[1], I) and args[1].p.const() == 32):
            return Pending("hi", 64, args[0].word, args[0].a)
        if name_ == "add" and ty in ("s32", "u32", "b32") and n == 2:
            h, x = args
            if (isinstance(h, Pending) and h.kind == "mulhi" and isinstance(x, I)
                    and x.t == h.a.t and x.p == h.a.p):
                return self._high(h.a, h.word, ("wrap", ("add", ("mulhi", x.t, h.word), x.t)))
        if name_ == "and" and ty in ("s32", "u32", "b32") and n == 2:
            x, m = args if isinstance(args[1], Pending) else args[::-1]
            low = (WORD - m.word).bit_length() - 1 if isinstance(m, Pending) and m.kind == "imm" else -1
            if isinstance(x, I) and m.w == 32 and low > 0 and m.word == WORD - (1 << low):
                lo, hi = self.R.of(x.p)
                if 0 <= lo and hi < T31:       # a & -2^k on a non-negative int: its multiple of 2^k
                    p = ints.div(x.p, 1 << low, self.R) * ints.const(1 << low)
                    return self._keep(I(self._fit(p, ty, 32), 32, ("and", tree(x), m.word)))
        raise symbolic.Unknown(NEGATIVE)

    def _high(self, a, m, t):
        """The high word (a m) // 2^32, which is a // d where Magic.bend's premises hold
        (nvcc's i / 3, with no shift after it); kept with its tree, and remembered for a
        shift, which reads a and m again (bitproof.py mirrors both)."""
        d = magic(WORD, m, self.R.of(a.p)[1] + 1)
        p = ints.div(a.p, d, self.R) if d is not None else ints.div(a.p * ints.const(m), WORD, self.R)
        x = self._keep(I(self._fit(p, "s32", 32), 32, t))
        self.hi[t] = (a.p, m)
        return x

    def iop(self, name_, ty, args, mods=()):
        if any(isinstance(x, Pending) for x in args):
            return self._pending(name_, ty, args)
        if (name_ == "shr" and ty == "s64" and len(args) == 2 and all(isinstance(x, I) for x in args)
                and args[1].p.const() == 32):
            t = args[0].t
            if (t and t[0] == "mul" and t[1][0] == "sext" and t[2][0] == "sext" and t[2][1][0] == "c"
                    and t[2][1][1] < T31):        # mul.hi.s32 by a non-negative multiplier
                m = t[2][1][1]
                if m and all(c % m == 0 for _, c in args[0].p.terms):
                    a = ints.Poly.of({mono: c // m for mono, c in args[0].p.terms})
                    return Pending("hi", 64, m, self._dividend(I(a, 32, t[1][1])))
        if name_ == "sub" and ty in ("s32", "u32", "b32") and len(args) == 2:
            rem = self._remainder(*args)
            if rem is not None:
                return self._keep(I(self._fit(rem, ty, 32), 32, ("sub", tree(args[0]), tree(args[1]))))
        out = super().iop(name_, ty, args, mods)
        if (not isinstance(out, I) or name_ in ("min", "max")
                or any(isinstance(x, (symbolic.IMinMax, symbolic.IOr)) for x in args)):
            # kept apart for a comparison (its operands carry their own trees), or the one
            # operand a min/max always equals on these ranges
            return out
        w = sem.WIDTH[ty]
        a = [tree(x) for x in args]
        signed = ty in sem.SIGNED
        def k(i):
            v = args[i].p.const()
            if v is None:
                raise symbolic.Unknown("a shift by a variable")
            return v
        if name_ == "add": t = ("add", a[0], a[1])
        elif name_ == "mul" and "wide" in mods:
            t = ("mul", ("sext", a[0]) if signed else a[0], ("sext", a[1]) if signed else a[1])
            return self._keep(I(out.p, out.w, t))
        elif name_ == "mul": t = ("mul", a[0], a[1])
        elif name_ == "mad": t = ("add", ("mul", a[0], a[1]), a[2])
        elif name_ == "shl": t = ("shl", a[0], k(1))
        elif name_ == "shr": t = ("shr", a[0] if not signed else ("sext", a[0]), k(1))
        elif name_ == "and":
            m = args[1].p.const()
            t = ("and", a[0], m) if m is not None else ("and?", a[0], a[1])
        elif name_ == "or": t = ("or", a[0], a[1])
        elif name_ == "sub" and w == 32: t = ("sub", a[0], a[1])     # code 10 wraps itself
        else:
            t = (name_ + "?",) + tuple(a)
        if name_ in ("add", "mul", "mad", "shl") and w == 32:
            t = ("wrap", t)
        hi = self.hi.get(args[0].t) if name_ == "shr" else None
        if hi is not None and out.p.const() != 0:
            # (a m // 2^32) >> s: a // d where Magic.bend's premises hold at a's range
            a, m = hi
            d = magic(WORD << k(1), m, self.R.of(a)[1] + 1)
            if d is not None:
                out = I(self._fit(ints.div(a, d, self.R), ty, w), w)
        return self._keep(I(out.p, out.w, t))

    def _remainder(self, x, y):
        """x - (x // c) c as x % c, for x >= 0 (nvcc's i % c after i / c)."""
        if not (isinstance(x, I) and isinstance(y, I)) or len(y.p.terms) != 1:
            return None
        c = abs(y.p.terms[0][1])
        if c < 2 or self.R.of(x.p)[0] < 0 or y.p != ints.div(x.p, c, self.R) * ints.const(c):
            return None
        return ints.mod(x.p, c, self.R)

    def cvt(self, to, frm, a, mods=()):
        if isinstance(a, Pending):
            if a.kind == "imm" and (to, frm) == ("s64", "s32") and not mods:
                return Pending("sext", 64, a.word)
            if a.kind == "hi" and (to, frm) == ("s32", "s64") and not mods:
                t = ("mulhi", a.a.t, a.word)
                if a.word < T31:
                    return self._high(a.a, a.word, t)
                return Pending("mulhi", 32, a.word, a.a)      # until nvcc adds a back
            raise symbolic.Unknown(NEGATIVE)
        out = super().cvt(to, frm, a, mods)
        if not isinstance(out, I):          # a float conversion: a real, no integer tree
            return out
        t = tree(a)
        if frm in sem.SIGNED and sem.WIDTH[to] > sem.WIDTH[frm]:
            t = ("sext", t)
        return self._keep(I(out.p, out.w, t))

    def _keep(self, x):
        if self.results.setdefault(x.t, x.p) != x.p:
            raise symbolic.Unknown("one literal tree produced different index polynomials")
        return x
