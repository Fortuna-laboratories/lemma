"""Keep, beside each integer's exact value, the tree of instructions that computed it, and
collect every such tree a kernel's paths compute (for bitproof.py)."""
from __future__ import annotations

import re

from . import ints
from . import sem
from . import symbolic
from .symbolic import I

T31, WORD = 1 << 31, 1 << 32
NEGATIVE = "negative immediate in a natural-number certificate"


class Pending:
    """A word with no natural-number reading of its own: a negative immediate, or a step of
    `mul.hi.s32 a, m` (nvcc lowers it to sign extensions, a 64-bit product and a shift by
    32). Only the shapes in LitTerms consume one. It is not an `I`, so every other consumer
    (comparisons, floats, stores) refuses it, and its `p` raises."""

    def __init__(self, kind, w, word=None, a=None, t=None):
        self.kind, self.w, self.word, self.a = kind, w, word, a      # a: the dividend, an I
        self.t = t                   # negmul: the tree of the product q m (m the word)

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


def scaled(t):
    """(y tree, m) when `t` is y times a constant m >= 2 (mul.lo or mul.wide, wrapped or
    sign-extended): the shape a shift may turn into y // d (Magic.bend), as nvcc's
    unsigned and 16-bit divisions by a constant are written."""
    while t and t[0] in ("wrap", "sext"):
        t = t[1]
    if t and t[0] == "mul" and t[2][0] == "c" and t[2][1] >= 2:
        return t[1], t[2][1]
    return None


def _xor_undone(t):
    """(x, the inner xor) when `t` is (x ^ y) ^ y, the operands of either xor in either
    order (f_xor_inv, f_xor_comm): the same trees bitproof.Writer._xor reads it from; else
    None."""
    if t[0] != "xor":
        return None
    for inner, y in ((t[1], t[2]), (t[2], t[1])):
        if inner[0] == "xor":
            if inner[2] == y:
                return inner[1], inner
            if inner[1] == y:
                return inner[2], inner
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
        self.shifted = {}     # shifted product tree -> (y polynomial, multiplier, divisor 2^k)
        self.xor_parts = {}   # xor tree -> {operand tree: its polynomial}

    def iconst(self, v, w):
        if v < 0:
            if w == 1 and v == -1:
                # `mov.pred %p, -1`: nvcc's true, the 1-bit word of -1 (Bits.wrap reads it so).
                # A predicate, not an integer certificate: trusted, as the 0 and 1 it stands for
                return I(super().iconst(1, w).p, w, ("c", 1))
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
                    q = self._magic_field(x, low)
                    p = (q if q is not None else ints.div(x.p, 1 << low, self.R)) * ints.const(1 << low)
                    return self._keep(I(self._fit(p, ty, 32), 32, ("and", tree(x), m.word)))
        if name_ in ("add", "mul") and ty in ("s32", "u32", "b32") and n == 2:
            out = self._negative_word(name_, ty, args)
            if out is not None:
                return out
        raise symbolic.Unknown(NEGATIVE)

    def _magic_field(self, x, low):
        """y // d when x is a shifted product's high word shifted left by s < low, (((y m)
        >> 32) << s), so that x // 2^low is ((y m) // 2^32) // 2^(low - s) and Magic.bend's
        premises hold at S = 2^(32 + low - s) (decode's mix: `mul.hi.u32 bx, -1840700269;
        shl 4; and -64` is 64 (bx // 7)); bitproof._magic_quotient proves the same. None
        for another shape."""
        from .bitproof import SMALL
        t = x.t
        if not (t and t[0] == "wrap" and t[1][0] == "shl" and t[1][1] in self.shifted):
            return None
        y, m, W = self.shifted[t[1][1]]
        c, D = 1 << t[1][2], 1 << low
        if not D > c:
            return None
        d = magic(W * (D // c), m, self.R.of(y)[1] + 1)
        if d is None or d - 1 > SMALL:
            return None
        return ints.div(y, d, self.R)

    def _negative_word(self, name_, ty, args):
        """`mul.lo q, -k` (kept, a Pending, for the add after it: lower_ptx splits mad so)
        and `add x, -k` or `add x, q (-k)`: x plus the word m = 2^32 - k (times q), which
        in 32 bits is x - k q wherever that is a natural number in the type's range. Kept
        as the non-negative polynomial ints.split_negative makes of it (codex mnist_mlp's
        `3584 c + j - 3456 c` is 128 c + j, fa1330's `4 i - 23 (i // 6)` is
        `i // 6 + 4 (i % 6)`); bitproof proves the tree equal to it (f_aneg or f_mneg,
        then f_sub). None for another shape."""
        i = 0 if isinstance(args[0], Pending) else 1
        m, x = args[i], args[1 - i]
        if not isinstance(x, I):
            return None
        if name_ == "mul":
            if m.kind != "imm":
                return None
            t = ("wrap", ("mul", ("c", m.word), tree(x)) if i == 0 else ("mul", tree(x), ("c", m.word)))
            return Pending("negmul", 32, m.word, x, t)
        if m.kind == "imm":
            q, tm = ints.const(1), ("c", m.word)
        elif m.kind == "negmul":
            q, tm = m.a.p, m.t
        else:
            return None
        t = ("wrap", ("add", tm, tree(x)) if i == 0 else ("add", tree(x), tm))
        p = ints.split_negative(x.p - q * ints.const(WORD - m.word), self.R)
        if p is None or self.R.of(p)[0] < 0:
            return None
        return self._keep(I(self._fit(p, ty, 32), 32, t))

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
        if name_ == "sub" and ty in ("s32", "u32", "b32", "s16", "u16", "b16") and len(args) == 2:
            # A 16-bit remainder is the same tree: bitproof proves x = (x // c) c + r with
            # x < 2^16, so the 16-bit difference, like sub.s32's, is r (no wrap)
            rem = self._remainder(*args)
            if rem is not None:
                w = sem.WIDTH[ty]
                return self._keep(I(self._fit(rem, ty, w), w, ("sub", tree(args[0]), tree(args[1]))))
            if all(isinstance(x, I) for x in args) and any(c < 0 for _, c in (args[0].p - args[1].p).terms):
                # x - y with a negative quotient term, a natural number: the add-back of
                # nvcc's unsigned magic division (`tx - tx // 7` is 6 (tx // 7) + tx % 7);
                # bitproof._difference proves the tree equal to the same polynomial
                p = ints.split_negative(args[0].p - args[1].p, self.R)
                if p is not None and self.R.of(p)[0] >= 0:
                    w = sem.WIDTH[ty]
                    return self._keep(I(self._fit(p, ty, w), w, ("sub", tree(args[0]), tree(args[1]))))
        out = super().iop(name_, ty, args, mods)
        if name_ == "or" and isinstance(out, symbolic.IOr) and all(isinstance(x, I) for x in args):
            r = self._inserted(*(x.p for x in args))
            if r is not None:                  # bitproof._or_inserted proves the sum
                out = I(self._fit(r, ty, sem.WIDTH[ty]), sem.WIDTH[ty])
        if (name_ == "and" and len(args) == 2 and isinstance(args[0], symbolic.IOr) and isinstance(out, I)
                and isinstance(args[1], I) and args[1].p.const() is not None):
            # an overlapping or under a mask of several runs whose two masked parts have
            # disjoint bits (symbolic.Terms._deferred_iop): its value is certified from
            # the instructions, `(a | b) & M`, by bitproof (f_andor, f_andshl, f_andlow)
            o = args[0]
            return self._keep(I(out.p, out.w, ("and", ("or", tree(o.a), tree(o.b)), args[1].p.const())))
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
        elif name_ == "xor":
            # xor.b32 of naturals: the instruction, with the expansion's shape (the width k
            # of the smaller operand s) as a hint bitproof must prove, never assume
            k, s = ints.xor_shape(args[0].p, args[1].p, self.R)
            t = ("xor", a[0], a[1], k, s)
            self.xor_parts.setdefault(t, {a[0]: args[0].p, a[1]: args[1].p})
            undone = _xor_undone(t)
            if undone is not None and undone[0] in self.xor_parts.get(undone[1], {}):
                # (x ^ y) ^ y is x (f_xor_inv): the polynomial of x, which Bend reads back
                x = self.xor_parts[undone[1]][undone[0]]
                return self._keep(I(self._fit(x, ty, w), w, t))
        elif name_ == "sub" and w == 32: t = ("sub", a[0], a[1])     # code 10 wraps itself
        elif (name_ in ("rem", "div") and ty in ("s32", "u32") and args[1].p.const() is not None
              and args[1].p.const() > 0):
            # rem/div.s32 and .u32 by a positive constant (a by-value size): their own codes,
            # which bitproof's f_srem/f_sdiv/f_urem/f_udiv read as % and // where the
            # dividend fits (`i % n` with `int n` passed as 5)
            t = (("s" if signed else "u") + name_, a[0], a[1])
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
        elif name_ == "shr" and out.p.const() != 0:
            # (y m) >> k, or ((y m) >> j) >> k: y // d where Magic.bend's premises hold at
            # y's range (bitproof._shifted proves the same two shapes)
            sc = self._scaled(args[0])
            if sc is not None:
                y, m, W = sc
                S = W << k(1)
                d = magic(S, m, self.R.of(y)[1] + 1)
                if d is not None:
                    out = I(self._fit(ints.div(y, d, self.R), ty, w), w)
                elif W == 1:
                    self.shifted[t] = (y, m, S)
        return self._keep(I(out.p, out.w, t))

    def _inserted(self, x, y):
        """x + y when one operand is a field b 2^i (b < 2^j) and the other's terms are
        each a multiple of 2^(i+j) or together below 2^i: the bits are disjoint, so the
        or is the sum (TILED_2D's `(8 row + col) | 4 (bx % 2)`), or None."""
        from math import gcd
        for H, L in ((x, y), (y, x)):
            g = 0
            for _, k in L.terms:
                g = gcd(g, k)
            if not g or self.R.of(L)[0] < 0:
                continue
            K1 = g & -g
            b_hi = self.R.of(ints.Poly.of({m: k // K1 for m, k in L.terms}))[1]
            K2 = K1 << max(b_hi, 0).bit_length()
            high = ints.Poly.of({m: k for m, k in H.terms if k % K2 == 0})
            low = ints.Poly.of({m: k for m, k in H.terms if k % K2})
            if K1 > 1 and high.terms and low.terms and self.R.of(high)[0] >= 0 and 0 <= self.R.of(low)[0] and self.R.of(low)[1] < K1:
                return x + y
        return None

    def _scaled(self, x):
        """(y polynomial, m, W) when x is y m (W = 1), or a shift of one that no magic
        reduced ((y m) // W)."""
        if x.t in self.shifted:
            return self.shifted[x.t]
        sc = scaled(x.t)
        if sc is None or self.R.of(x.p)[0] < 0:
            return None
        m = sc[1]
        if not all(c % m == 0 for _, c in x.p.terms):
            return None
        y = ints.Poly.of({mono: c // m for mono, c in x.p.terms})
        return (y, m, 1) if self.R.of(y)[0] >= 0 else None

    def _remainder(self, x, y):
        """x - (x // c) c as x % c, for x >= 0 (nvcc's i % c after i / c). (x // c) c may
        have several terms (i = 16 bx + tx: (i // 2) 2 is 16 bx + 2 (tx // 2)), so c is
        tried at every divisor of their coefficients' gcd, largest first; bitproof.py
        proves the one that matches (f_qr, f_sub) from the instruction tree."""
        from math import gcd
        if not (isinstance(x, I) and isinstance(y, I)) or not y.p.terms or self.R.of(x.p)[0] < 0:
            return None
        g = 0
        for _, k in y.p.terms:
            g = gcd(g, k)
        for c in sorted((c for c in range(2, min(g, 1 << 16) + 1) if g % c == 0), reverse=True):
            if y.p == ints.normal(ints.div(x.p, c, self.R) * ints.const(c), self.R):
                return ints.mod(x.p, c, self.R)
        return None

    def cvt(self, to, frm, a, mods=()):
        if isinstance(a, Pending):
            if a.kind == "imm" and (to, frm) == ("s64", "s32") and not mods:
                return Pending("sext", 64, a.word)
            if a.kind == "imm" and (to, frm) == ("u64", "u32") and not mods:
                # zero extension: the unsigned word is the value (mul.hi.u32 by a
                # multiplier written as a negative immediate, decode's attend)
                return I(ints.const(a.word), 64, ("c", a.word))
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
        p = ints.normal(x.p, self.R)            # the literal domain's normal form
        if p != x.p:
            x = I(p, x.w, x.t)
        if self.results.setdefault(x.t, x.p) != x.p:
            raise symbolic.Unknown("one literal tree produced different index polynomials")
        return x
