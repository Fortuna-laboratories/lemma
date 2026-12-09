"""Symbolic execution of the PTX graph between cutpoints, with `sem.step` over terms.

Registers hold integers as `ints.Poly` (the exact value; a step that could wrap is
refused), floats as Lemma expressions (`core.Expr`, over the reals as everywhere in
Lemma), predicates as comparisons. A path starts at the entry or a cutpoint, with the
registers the cutpoint's invariant gives, and ends at the next cutpoint or `ret`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lemma import core
from lemma.core import Add, Const, Fn, Max, Mul, Neg, Read, Select
from lemma.core import exact_reciprocal as core_exact_reciprocal
from . import ints
from .ints import Poly, Ranges, Unknown, const
from . import sem


@dataclass(frozen=True)
class I:            # an integer register: its exact value
    p: Poly
    w: int
    t: object = field(default=None, compare=False)   # what the instructions did (literal.py)


@dataclass(frozen=True)
class F:            # a float register
    e: object


@dataclass(frozen=True)
class P:            # a predicate: cmp(a, b)
    cmp: str
    a: object
    b: object
    neg: bool = False


@dataclass(frozen=True)
class PB:           # a predicate: the conjunction ('and') or disjunction ('or') of predicates
    op: str
    args: tuple
    neg: bool = False


def negate(p):
    if isinstance(p, P):
        return P(p.cmp, p.a, p.b, not p.neg)
    if isinstance(p, PB):
        return PB(p.op, p.args, not p.neg)
    raise Unknown(f"negation of {p}")


@dataclass(frozen=True)
class IMinMax:
    """min or max of two exact integers, kept apart: only a comparison reads it, as the
    comparisons of its operands (max(a, b) > c is a > c or b > c). Every other consumer
    refuses (it is not an `I`, and its `p` raises)."""
    op: str
    a: I
    b: I
    w: int

    @property
    def p(self):
        raise Unknown(f"{self.op}.u{self.w} of {self.a.p} and {self.b.p} used as an integer")


@dataclass(frozen=True)
class IOr:
    """a | b of two naturals whose bits may overlap. Only `and` with a run of bits reads it,
    (a | b) & M = (a & M) | (b & M), and then a comparison with 0: x | y = 0 exactly when
    x = 0 and y = 0. Every other consumer refuses with the message an `or` that is not an
    addition always gave."""
    a: I
    b: I
    w: int

    @property
    def p(self):
        raise Unknown(f"or of {[self.a.p, self.b.p]} that is not an addition")


def _deferred(args):
    for x in args:
        if isinstance(x, (IMinMax, IOr)):
            x.p                                  # raises its own refusal


@dataclass(frozen=True)
class FP:           # a float predicate: a real number that is 1 where it holds and 0 elsewhere
    ind: object


_ONE, _ZERO = Const(1.0), Const(0.0)


def _not(x):
    return _ZERO if x == _ONE else _ONE if x == _ZERO else Add(_ONE, Neg(x))


def _diff(a, b):
    return a if b == _ZERO else Add(a, Neg(b))


def float_predicate(cmp, a, b):
    """cmp(a, b) over the reals as a 0/1 indicator, through step(x) = [x > 0] alone:
    a > b is step(a - b), a < b is step(b - a), a >= b is 1 - step(b - a), a <= b is
    1 - step(a - b), a == b is (1 - step(a - b)) (1 - step(b - a)), and a != b one minus
    that. The unordered forms (`leu`, ...) differ from these only at NaN, which no real is."""
    from .uop import UNORDERED
    cmp = UNORDERED.get(cmp, cmp)
    gt, lt = Fn("step", _diff(a, b)), Fn("step", _diff(b, a))
    if cmp == "gt": return FP(gt)
    if cmp == "lt": return FP(lt)
    if cmp == "ge": return FP(_not(lt))
    if cmp == "le": return FP(_not(gt))
    eq = Mul(_not(gt), _not(lt))
    if cmp == "eq": return FP(eq)
    if cmp == "ne": return FP(_not(eq))
    raise Unknown(f"float comparison {cmp}")


def choose(ind, a, b):
    """a where the 0/1 indicator is 1, b where it is 0: b + ind (a - b). (1, 0) is the
    indicator itself, so `x > 0 ? 1 : 0` reads as step(x), as a spec writes it."""
    if (a, b) == (_ONE, _ZERO):
        return ind
    if (a, b) == (_ZERO, _ONE):
        return _not(ind)
    if a == b:
        return a
    if isinstance(ind, Add) and ind.a == _ONE and isinstance(ind.b, Neg):
        # choose(1 - x, a, b) is choose(x, b, a). The same real; this shape also keeps
        # a factor (1 - x)(b - a) out of the claim, which Lemma's proof writer does not
        # expand (a false negative, BACKUP_REPORT.md)
        return choose(ind.b.a, b, a)
    return Add(b, Mul(ind, _diff(a, b)))


def recip(x):
    """1/x in Lemma's normal form: the constant itself when x is a constant whose reciprocal
    is exactly a number (a power of two, as core.normalize_def folds it), else recip(x)."""
    if isinstance(x, Const) and (r := core_exact_reciprocal(x.value)) is not None:
        return Const(r)
    return Fn("recip", x)


def _f32(bits):
    return float(np.uint32(bits).view(np.float32))


# The variable of the one-term `Max` a `max.f32` reads as; its body never mentions it.
MAX_VAR = "_max"


# The binary32 constants `--use_fast_math` multiplies by around `ex2`/`lg2`: expf(x) is
# `ex2.approx(x * LOG2E)`, logf(x) is `lg2.approx(x) * LN2`, each the binary32 nearest the
# real constant (bit patterns 0x3FB8AA3B and 0x3F317218).
LOG2E = _f32(0x3FB8AA3B)
LN2 = _f32(0x3F317218)


def fast_exp(y):
    """`ex2.approx.f32` of y, which must be x * LOG2E (either factor order) or x * -LOG2E:
    exp(x) or exp(-x), the shape `expf` has under `--use_fast_math`. Reading it as exp
    takes the binary32 constant as log2(e), as the real reading takes `.approx` as exact.
    Any other argument refuses: Lemma has no base-2 exponential."""
    if isinstance(y, Mul):
        for x, k in ((y.a, y.b), (y.b, y.a)):
            if isinstance(k, Const) and k.value == LOG2E:
                return Fn("exp", x)
            if isinstance(k, Const) and k.value == -LOG2E:
                return Fn("exp", Neg(x))
    raise Unknown("ex2.f32 of a value that is not x * log2(e): no exact real reading "
                  "(Lemma has no base-2 exp or log)")


@dataclass(frozen=True)
class Lg2:
    """`lg2.approx.f32 x`, kept apart: only a multiplication by LN2 reads it, as log(x),
    the shape `logf` has under `--use_fast_math`. Every other consumer refuses (it is not
    an `F`, and its `e` raises)."""
    x: object

    @property
    def e(self):
        raise Unknown("lg2.f32 not scaled by ln(2): no exact real reading (Lemma has no base-2 exp or log)")


def log_of_lg2(name, args, mods, ty, dom):
    """mul.f32 of `Lg2(x)` and the constant LN2, in either order: log(x)."""
    if name == "mul" and ty == "f32" and len(args) == 2 and not set(mods) - {"rn", "ftz"}:
        for a, b in (args, args[::-1]):
            if isinstance(a, Lg2) and isinstance(b, (F, I)) and not isinstance(b, Lg2):
                k = dom.as_float(b, ty).e
                if isinstance(k, Const) and k.value == LN2:
                    return F(Fn("log", a.x))
    raise Unknown(f"{name}.{'.'.join(mods)}.{ty} of lg2.f32: only lg2(x) * ln(2) is read, as log(x) "
                  "(Lemma has no base-2 exp or log)")


class Terms:
    """Integers exactly, floats over the reals (dtype-blind, as Lemma's source readers).

    Every floating type is read as the reals: f16, bf16, f32 and f64 arithmetic, the
    `.rn` rounding, `.ftz` subnormal flushing and the `.approx` hardware approximations
    all denote the exact real operation, and a float-to-float conversion is the
    identity. A float comparison is a 0/1 real indicator built from step (`FP`), and a
    selection by one is the real `b + ind (a - b)`; `setp.*.ftz.f32` is the same real
    comparison (as `add.ftz` is the same real sum). What has no real reading refuses:
    directed rounding (a bit-trick signal), rounding to an integer, saturation, an integer
    chosen by a float comparison, and base-2 exp/log in general (Lemma has no exp2, and
    2^x = exp(x ln 2) needs ln 2, which no binary constant is). The two exceptions are the
    exact shapes `--use_fast_math` gives `expf` and `logf` (`fast_exp`, `Lg2`): the
    compiler's own expansion of exp and log, read back as Lemma's `exp` and `log`."""

    float_types = sem.FLOATS

    def __init__(self, R: Ranges):
        self.R = R
        # The ranges of the threads that take the path being executed (`explore` sets them
        # from the path's branch conditions; None: the launch's R). Used only by `_fit`, the
        # no-wrap check: a register on a path is only ever read by the threads that take it,
        # so it need not fit at threads that branch away (step's `i / 10` as the 16-bit
        # `(205 i) >> 11` under `if (i < 40)`). Every normal form stays launch-wide (self.R).
        self.path_R = None

    def iconst(self, v, w):
        return I(const(v), w)

    def as_float(self, x, ty):
        """A float operand. An integer register may stand there only when it holds a
        constant bit pattern (`mov.b32 %r, 1056964608` before a conversion): then it is the
        finite value those bits encode. A computed integer read as a float is a bit trick."""
        if isinstance(x, F):
            return x
        c = x.p.const() if isinstance(x, I) else None
        w = sem.WIDTH.get(ty)
        if c is None or w is None or x.w != w or not 0 <= c < 1 << w:
            raise Unknown(f"{ty} operand that is the bits of a computed integer (a float bit trick)")
        if ty == "f32":
            v = np.uint32(c).view(np.float32)
        elif ty == "f16":
            v = np.uint16(c).view(np.float16)
        elif ty == "bf16":
            v = np.uint32(c << 16).view(np.float32)
        else:
            v = np.uint64(c).view(np.float64)
        if not np.isfinite(v):
            raise Unknown(f"{ty} constant {c:#x} is not a finite real")
        return F(Const(float(v)))

    def fconst(self, bits, kind="f32"):
        if kind == "f32":
            return F(Const(_f32(bits)))
        if kind == "f64":
            return F(Const(float(np.uint64(bits).view(np.float64))))
        raise Unknown(f"{kind} immediate")

    def _fit(self, p, ty, w):
        lo, hi = (self.path_R or self.R).of(p)
        signed = ty in sem.SIGNED
        a, b = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
        if ty.startswith("b"):
            a = -(1 << (w - 1))
        if lo < a or hi > b:
            raise Unknown(f"{p} may leave the {ty} range [{lo}, {hi}]")
        return p

    def _deferred_iop(self, name, ty, args):
        """min/max and an `or` whose bits overlap: kept apart for a comparison (IMinMax,
        IOr), or None when this instruction is something else."""
        w = sem.WIDTH[ty]
        if name in ("min", "max") and len(args) == 2 and all(isinstance(x, I) for x in args):
            for x in args:
                self._fit(x.p, ty, w)
                if ty.startswith("u") and self.R.of(x.p)[0] < 0:
                    raise Unknown(f"{name}.{ty} of a value that may be negative")
            lo, hi = self.R.of(args[0].p - args[1].p)
            if hi <= 0:                 # a <= b at every point: the one operand, exactly
                return args[1] if name == "max" else args[0]
            if lo >= 0:
                return args[0] if name == "max" else args[1]
            return IMinMax(name, args[0], args[1], w)
        if name == "and" and len(args) == 2 and isinstance(args[0], IOr) and isinstance(args[1], I):
            k = args[1].p.const()
            if k is not None and k > 0:
                lo_bit = (k & -k).bit_length() - 1
                run = k >> lo_bit
                o = args[0]
                if not run & (run + 1):        # one run of bits
                    return IOr(self.iop("and", ty, [o.a, args[1]]), self.iop("and", ty, [o.b, args[1]]), w)
                # several runs: (a | b) & M = (a & M) | (b & M), and where those two have
                # disjoint bits, their sum (route's `(32 tx | tx) & 0x7C1F`, nvcc's
                # 1024 (tx // 32) + tx % 32 for tx < 1024). literal.LitTerms keeps the
                # instruction tree, bitproof proves it (f_andor, f_andshl, f_andlow)
                for x in (o.a, o.b, args[1]):
                    self._fit(x.p, ty, w)
                if all(self.R.of(x.p)[0] >= 0 for x in (o.a, o.b)):
                    s = disjoint_sum(mask_poly(o.a.p, k, self.R), mask_poly(o.b.p, k, self.R), self.R)
                    if s is not None:
                        return I(self._fit(s, ty, w), w)
        return None

    def iop(self, name, ty, args, mods=()):
        if mods:
            raise Unknown("integer modifiers must be lowered first")
        w = sem.WIDTH[ty]
        out = self._deferred_iop(name, ty, args)
        if out is not None:
            return out
        _deferred(args)
        if any(not isinstance(x, I) for x in args):
            raise Unknown(f"{name}.{ty} on a float or predicate")
        p = [x.p for x in args]
        for x in p:
            self._fit(x, ty, w)
        R = self.R
        if name == "add": r = p[0] + p[1]
        elif name == "sub": r = p[0] - p[1]
        elif name == "neg": r = -p[0]
        elif name == "mul": r = p[0] * p[1]
        elif name == "shl":
            k = p[1].const()
            if k is None: raise Unknown("shift by a variable")
            r = p[0] * const(1 << k)
        elif name == "shr":
            k = p[1].const()
            if k is None: raise Unknown("shift by a variable")
            if R.of(p[0])[0] < 0: raise Unknown("shift right of a value that may be negative")
            r = ints.div(p[0], 1 << k, R)
        elif name == "and":
            k = p[1].const() if p[1].const() is not None else p[0].const()
            x = p[0] if p[1].const() is not None else p[1]
            if k is None or k < 0 or R.of(x)[0] < 0:
                raise Unknown(f"and of {p}")
            lo_bit = (k & -k).bit_length() - 1
            run = k >> lo_bit
            if run & (run + 1):
                raise Unknown(f"and with a mask that is not one run of bits: {k:#x}")
            width = run.bit_length()
            r = ints.mod(ints.div(x, 1 << lo_bit, R), 1 << width, R) * const(1 << lo_bit)
        elif name == "or":
            r = disjoint_sum(p[0], p[1], R)
            if r is None:
                if all(R.of(x)[0] >= 0 for x in p):
                    return IOr(args[0], args[1], w)       # overlapping bits: for a comparison only
                raise Unknown(f"or of {p} that is not an addition")
        elif name == "xor":
            # exact on natural operands, bit by bit (ints.xor); a negative word (`not`, an
            # xor with -1) has no natural reading and refuses there
            r = ints.xor(p[0], p[1], R)
        elif name == "popc":
            k = p[0].const()
            if k is None or k < 0: raise Unknown(f"popc.{ty} of a value that is not a constant")
            r = const(bin(k).count("1"))
        elif name in ("min", "max", "div", "rem", "not"):
            if name == "div" and p[1].const():
                r = ints.div(p[0], p[1].const(), R)
            elif name == "rem" and p[1].const():
                r = ints.mod(p[0], p[1].const(), R)
            else:
                raise Unknown(f"{name}.{ty}")
        else:
            raise Unknown(f"{name}.{ty}")
        if w == 16 and name in ("add", "sub", "mul", "shl"):
            # The low 16 bits of these are the same for .s16 and .u16: the register holds
            # r exactly if r is a 16-bit pattern read either way (the window a b16 result
            # already has). Which reading is meant is the consumer's: every consumer refits
            # its operand to its own type (iop, cvt, setp), so `shr.u16` of 205 (i % 256)
            # <= 52275 reads it, and `shr.s16` or `cvt.s32.s16` of it refuses.
            return I(self._fit(r, "b16", w), w)
        return I(self._fit(r, ty, w), w)

    def setp_flags(self, cmp, ty, a, b, flags):
        # `.ftz` flushes subnormal operands to zero before comparing. Read as the plain real
        # comparison, as `add.ftz` and `max.ftz` are read as the plain real operation: the
        # real reading already treats every float format's rounding and flushing as exact.
        # Any other comparison modifier has no reading here.
        if ty == "f32" and tuple(flags) == ("ftz",):
            return self.setp(cmp, ty, a, b)
        raise Unknown(f"setp.{cmp}.{'.'.join(flags)}.{ty}: comparison modifiers with no real reading")

    def setp(self, cmp, ty, a, b):
        if ty in sem.FLOATS:
            if not all(isinstance(x, (F, I)) for x in (a, b)):
                raise Unknown(f"setp.{cmp}.{ty} of a predicate")
            return float_predicate(cmp, self.as_float(a, ty).e, self.as_float(b, ty).e)
        flip = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le", "eq": "eq", "ne": "ne"}
        if isinstance(b, (IMinMax, IOr)) and not isinstance(a, (IMinMax, IOr)) and cmp in flip:
            a, b, cmp = b, a, flip[cmp]
        if isinstance(a, IMinMax) and isinstance(b, I) and cmp in ("lt", "le", "gt", "ge"):
            # max(x, y) > c: x > c or y > c; max(x, y) < c: x < c and y < c (min: the dual)
            both = (cmp in ("lt", "le")) == (a.op == "max")
            return PB("and" if both else "or", (self.setp(cmp, ty, a.a, b), self.setp(cmp, ty, a.b, b)))
        if isinstance(a, IOr) and isinstance(b, I) and b.p.const() == 0 and cmp in ("eq", "ne"):
            # x | y = 0 exactly when x = 0 and y = 0 (x, y naturals)
            return PB("and" if cmp == "eq" else "or", (self.setp(cmp, ty, a.a, b), self.setp(cmp, ty, a.b, b)))
        _deferred((a, b))
        if cmp not in ("eq", "ne", "lt", "le", "gt", "ge") or not all(isinstance(x, I) for x in (a, b)):
            raise Unknown(f"setp.{cmp}.{ty} of a value that is not an exact integer")
        w = sem.WIDTH[ty]
        signed = (-(1 << (w - 1)), (1 << (w - 1)) - 1)
        unsigned = (0, (1 << w) - 1)
        windows = [signed] if ty in sem.SIGNED else [unsigned] if ty.startswith("u") else [signed, unsigned]
        for lo_w, hi_w in windows:          # the bits compare as the exact values do inside one window
            if all(lo_w <= self.R.of(x.p)[0] and self.R.of(x.p)[1] <= hi_w for x in (a, b)):
                return P(cmp, a, b)
        raise Unknown(f"setp.{cmp}.{ty} of values that may wrap")

    def decided(self, p):
        """An integer predicate's truth when the ranges decide it for every value, else None."""
        if not isinstance(p, P) or not all(isinstance(x, I) for x in (p.a, p.b)):
            return None
        lo, hi = self.R.of(p.a.p - p.b.p)          # the exact difference, over every value
        eq = True if lo == hi == 0 else False if hi < 0 or lo > 0 else None
        v = {"eq": eq, "ne": None if eq is None else not eq,
             "lt": True if hi < 0 else False if lo >= 0 else None,
             "le": True if hi <= 0 else False if lo > 0 else None,
             "gt": True if lo > 0 else False if hi <= 0 else None,
             "ge": True if lo >= 0 else False if hi < 0 else None}.get(p.cmp)
        if v is None:
            return None
        return (not v) if p.neg else bool(v)

    def select(self, p, a, b):
        """selp: a where p holds, b elsewhere. A float predicate chooses between two reals; an
        integer predicate the ranges decide chooses one operand; an undecided integer equality
        chooses between two reals as Lemma's Select. Anything else refuses."""
        if isinstance(p, FP):
            if not all(isinstance(x, (F, I)) for x in (a, b)):
                raise Unknown("selp of a predicate")
            def real(x):            # an integer register holds a float's bits: 32 or 64 of them
                return self.as_float(x, "f64" if isinstance(x, I) and x.w == 64 else "f32")
            try:
                x, y = real(a), real(b)
            except Unknown as exc:
                raise Unknown(f"an integer chosen by a float comparison: {exc}") from exc
            return F(choose(p.ind, x.e, y.e))
        v = self.decided(p)
        if v is not None:
            return a if v else b
        if (isinstance(p, P) and p.cmp in ("eq", "ne") and all(isinstance(x, I) for x in (p.a, p.b))
                and all(isinstance(x, F) for x in (a, b))):
            yes, no = (a, b) if (p.cmp == "eq") != p.neg else (b, a)
            return F(Select(ints.to_iexpr(p.a.p), ints.to_iexpr(p.b.p), yes.e, no.e))
        raise Unknown("selp on an integer predicate the ranges do not decide")

    def pred(self, name, *a):
        if name == "not" and len(a) == 1:
            if isinstance(a[0], FP):
                return FP(_not(a[0].ind))
            if isinstance(a[0], I) and a[0].p.const() in (0, 1):      # mov.pred %p, 0 then not
                return I(const(1 - a[0].p.const()), 1)
            if isinstance(a[0], (P, PB)):
                return negate(a[0])
            raise Unknown("not.pred of a value that is not a predicate")
        if name in ("and", "or") and len(a) == 2 and all(isinstance(x, (P, PB)) for x in a):
            return PB(name, tuple(a))
        if name in ("and", "or", "xor") and len(a) == 2 and all(isinstance(x, FP) for x in a):
            x, y = a[0].ind, a[1].ind
            if name == "and": return FP(Mul(x, y))
            if name == "or": return FP(_not(Mul(_not(x), _not(y))))
            return FP(Add(Add(x, y), Neg(Add(Mul(x, y), Mul(x, y)))))
        raise Unknown(f"{name}.pred")

    def cvt(self, to, frm, a, mods=()):
        if to in sem.FLOATS and frm in sem.FLOATS:
            # the same real in another format; only round-to-nearest or a widening
            if tuple(mods) not in ((), ("rn",)):
                raise Unknown(f"cvt.{'.'.join((*mods, to, frm))}")
            return self.as_float(a, frm)
        if to in sem.FLOATS or frm in sem.FLOATS:
            raise Unknown(f"cvt.{to}.{frm}")
        if not isinstance(a, I):
            raise Unknown(f"cvt.{to}.{frm} of a value that is not an exact integer")
        p = self._fit(a.p, frm, sem.WIDTH[frm])
        return I(self._fit(p, to, sem.WIDTH[to]), sem.WIDTH[to])

    def fop(self, name, args, mods=(), ty="f32"):
        if any(isinstance(x, Lg2) for x in args):
            return log_of_lg2(name, args, mods, ty, self)
        if not all(isinstance(x, (F, I)) for x in args):
            raise Unknown(f"{name}.{ty} on a predicate")
        try:
            args = [self.as_float(x, ty) for x in args]
        except Unknown as exc:
            raise Unknown(f"{name}.{ty} on the bits of an integer (a float bit trick): {exc}") from exc
        if any(m in ("rm", "rp", "rz") for m in mods):
            raise Unknown(f"{name} with directed rounding")
        if not set(mods) <= {"rn", "ftz", "approx"}:
            raise Unknown(f"{name}.{'.'.join(mods)}.{ty}")
        if name == "ex2" and ty == "f32":
            return F(fast_exp(args[0].e))
        if name == "lg2" and ty == "f32":
            return Lg2(args[0].e)
        if name in ("ex2", "lg2"):
            raise Unknown(f"{name}.{ty}: no exact real reading (Lemma has no base-2 exp or log)")
        e = [x.e for x in args]
        if name == "add": return F(Add(e[0], e[1]))
        if name == "sub": return F(Add(e[0], Neg(e[1])))
        if name == "mul": return F(Mul(e[0], e[1]))
        if name in ("fma", "mad"): return F(Add(Mul(e[0], e[1]), e[2]))
        if name == "neg": return F(Neg(e[0]))
        if name == "div": return F(Mul(e[0], recip(e[1])))
        if name == "sqrt": return F(Fn("sqrt", e[0]))
        if name == "rcp": return F(recip(e[0]))
        if name == "rsqrt": return F(Fn("recip", Fn("sqrt", e[0])))
        if name == "max":
            # max(a, b) over the reals, in the form a spec writes it: a `Max` reduction of
            # one term with the first operand as its start, `max[k:1](init=a, b)`. Kernel.bend
            # folds it with the Max combiner, b + relu(a - b), which is how Lemma's CUDA
            # readers write `fmaxf`; the finite route unrolls both into the same max node.
            # Against a zero it is relu, as there. `.ftz` flushes subnormals, the same real;
            # `.NaN` and `.xorsign.abs` refuse.
            if tuple(mods) not in ((), ("ftz",)):
                raise Unknown(f"max.{'.'.join(mods)}.{ty}")
            a, b = e
            if isinstance(a, Const) and isinstance(b, Const):
                return F(Const(max(a.value, b.value)))
            if b == Const(0.0):
                return F(Fn("relu", a))
            if a == Const(0.0):
                return F(Fn("relu", b))
            return F(Max(MAX_VAR, 1, b, a))
        raise Unknown(f"{name}.{ty}")


def divides(c, p):
    return ints.divides(c, p)


def disjoint_sum(x, y, R):
    """x | y as x + y when one operand is a natural below 2^k and the other a multiple of
    2^k (their bits are disjoint), or None."""
    for a, b in ((x, y), (y, x)):
        lo, hi = R.of(b)
        if lo < 0:
            continue
        if divides(1 << max(hi, 0).bit_length(), a):
            return a + b
    return None


def bit_runs(k):
    """The runs of one bits of k > 0, low first, as (lowest bit, width)."""
    out, i = [], 0
    while k >> i:
        if not (k >> i) & 1:
            i += 1
            continue
        j = i
        while (k >> j) & 1:
            j += 1
        out.append((i, j - i))
        i = j
    return out


def mask_poly(p, k, R):
    """p & k for a natural p: the sum of its fields at the runs of k (disjoint bits)."""
    out = const(0)
    for lo, width in bit_runs(k):
        out = out + ints.mod(ints.div(p, 1 << lo, R), 1 << width, R) * const(1 << lo)
    return out


@dataclass
class Path:
    start: str
    end: str                    # a cutpoint, or 'ret'
    regs: dict
    conds: list                 # (P, taken: bool)
    stores: list                # (space, buffer, element index Poly, value)
    bounds: list = field(default_factory=list)   # (buffer, element, size) every access must be inside
    log: list = field(default_factory=list)      # (phase, shared array, 'ld' | 'st')
    barriers: int = 0
    reads: list = field(default_factory=list)    # derived shared loads: (phase, array, element, site, sigma)
    gathers: list = field(default_factory=list)  # scratch loads: (buffer, element, site, sigma)
    sync: list = field(default_factory=list)     # flag events in path order (`Sync`), never in `stores`


@dataclass(frozen=True)
class Sync:
    """A flag event of a path (multi-GPU step 2, MULTI_GPU_STEP2.md), in path order:

    * `fence`: a `fence.sc.sys` / `fence.acq_rel.sys` (or `membar.sys`); `stores` are the
      path's stores before it, `marks` the number of stores and of global accesses then.
    * `release`: a release pattern on flag `buf` at `element`, storing `value` (a Poly);
      `stores` are the path's stores before the release (before its fence, in the fence
      form): those it makes visible to the thread that observes it.
    * `wait`: a recognized spin-wait (`waits`) on flag `buf` at `element`, left only once
      its acquire read `value`.
    * `guarded`: a load of output `buf` at `element` after a wait on the same path, which
      reads the output's definition there; `vc._check_sync` proves that the release the
      wait observes comes after the one store of that element."""
    kind: str
    buf: str | None = None
    element: object = None
    value: object = None
    stores: tuple = ()
    marks: tuple = ()
    site: object = None


@dataclass(frozen=True)
class Element:
    """What one element of a tensor buffer is in memory. `real`: a float of `nbytes` in
    format `fmt` (f16, bf16, f32, f64), read as the real it holds. `index`: an integer of
    `nbytes`, signed or not, holding a natural below the spec's bound."""
    kind: str
    nbytes: int
    fmt: str = ""
    signed: bool = False


# The CUDA element types a tensor buffer may have, by the spec's kind of tensor. One type
# per buffer; anything else (`unsigned`, plain `char`, `long`, a float as an index, an
# integer as a real) has no contract.
REAL_ELEMENTS = {"float": Element("real", 4, "f32"), "double": Element("real", 8, "f64"),
                 "__half": Element("real", 2, "f16"), "half": Element("real", 2, "f16"),
                 "__nv_bfloat16": Element("real", 2, "bf16")}
INDEX_ELEMENTS = {"int": Element("index", 4, signed=True),
                  "signed char": Element("index", 1, signed=True), "unsigned char": Element("index", 1),
                  "short": Element("index", 2, signed=True), "unsigned short": Element("index", 2)}
FLOAT_ELEMENT, INT_ELEMENT = REAL_ELEMENTS["float"], INDEX_ELEMENTS["int"]


def buffer_contract(buf, ty, is_index, bound=None):
    """The element of buffer `buf`, declared in CUDA as `ty`, for a spec tensor that is an
    index tensor (`index[...] < bound`) or not. `ty` None: no declared type, the legacy
    contract (`int` for an index tensor, `float` otherwise). An index tensor's bound must
    be a natural its element type holds, so every element is a natural below the bound in
    the element's own type (and so in any wider register it is loaded into, see `_Mem.load`)."""
    table = INDEX_ELEMENTS if is_index else REAL_ELEMENTS
    if ty is None:
        ty = "int" if is_index else "float"
    el = table.get(ty)
    if el is None:
        kind = "integer index" if is_index else "float"
        raise Unknown(f"{buf} is passed as {ty}, but the spec makes it {kind} memory: "
                      f"VC memory has no typed tensor contract for {buf} ({ty})")
    if is_index:
        top = 1 << (8 * el.nbytes - (1 if el.signed else 0))
        if bound is None or not 0 < bound <= top:
            raise Unknown(f"index tensor {buf} has no bound that fits a non-negative {ty} ({bound})")
    return el


# Access widths by load/store type: `.b8` names no register type, so sem.WIDTH lacks it.
ACCESS_BYTES = {**{t: w // 8 for t, w in sem.WIDTH.items() if t != "pred"}, "b8": 1}


def _bases(p: Poly) -> set:
    """The buffer and shared bases (`@name`, `&name`) a polynomial mentions."""
    out = set()
    for m, _ in p.terms:
        for a in m:
            if a.kind == "var":
                if a.name[0] in "@&":
                    out.add(a.name)
            else:
                out |= _bases(a.arg)
    return out


def in_bounds(R, buf, e, size):
    lo, hi = R.of(e)
    if lo < 0 or hi >= size:
        raise Unknown(f"{buf}: element {e} may be outside [0, {size}) (interval [{lo}, {hi}])")


class _Mem:
    """Addresses: a global pointer is a buffer's base (an opaque atom `@name`) plus a
    byte offset; a shared address is a symbol's atom `&name` plus a byte offset.

    Each global buffer has one element type (`elements`, from `buffer_contract`; absent:
    4-byte `float`, or 4-byte `int` for an index buffer). An access must move exactly one
    element (its width the element's), at a byte offset that is a multiple of the element
    size: no access reads another type's bytes. Shared arrays hold 4-byte words. Vector
    accesses (`ld.v2`/`ld.v4`, `st.v2`/`st.v4`) are their lanes' scalar accesses at
    consecutive elements, the first aligned to the vector's whole size (`aligned`)."""

    @property
    def scalar_types(self):
        """The access types of the element widths this memory holds (4-byte words always):
        sem refuses any other width before `load`/`store`, which check the exact element."""
        widths = {4} | {el.nbytes for el in self.elements.values()}
        return tuple(t for t, n in ACCESS_BYTES.items() if n in widths)

    def __init__(self, kernel, ids: dict, params: dict, shapes: dict, R: Ranges, dom):
        self.k, self.ids, self.params, self.shapes, self.R, self.dom = kernel, ids, params, shapes, R, dom
        self.stores, self.barriers, self.bounds = [], 0, []
        self.phase, self.shared_inv, self.log = 0, {}, []
        self.loaded_shared = []
        self.reads = []
        self.derive = None      # a set: collect loads no invariant covers yet (vc derives them)
        self.gathers = []
        self.sync = []          # flag events (`Sync`), in path order

    written = ()
    index_bounds = {}           # integer index buffers (spec `index[...] < bound`): name -> bound
    elements = {}               # global buffer -> Element (buffer_contract); default: 4-byte float/int
    scratch = {}                # scratch buffers an earlier launch wrote: name -> contents (vc._Scratch)
    scratch_out = frozenset()   # scratch buffers this launch writes
    # An output buffer read back after a barrier, as shared memory is (`vc.verify` sets it
    # only for a launch of one CTA without loops: there `bar.sync` orders the global
    # accesses of every thread of the launch, as it does shared ones).
    global_raw = False
    # Flags (multi-GPU step 2): the flag buffers of a module with `// lemma: flag` lines;
    # the outputs a load may read after a spin-wait (name -> `vc._definition_at`, checked
    # by `vc._check_sync`); and whether flag events are refused here (a counted loop's
    # body: a wait or release there is not in this step).
    flags = frozenset()
    guarded = {}
    no_sync = False
    # Multi-GPU: the pointer parameters to one rank's block of a buffer (`vc.device_axis`)
    blocks = {}

    def fork(self):
        m = _Mem(self.k, self.ids, self.params, self.shapes, self.R, self.dom)
        m.stores, m.written, m.bounds = list(self.stores), self.written, list(self.bounds)
        m.index_bounds, m.elements = self.index_bounds, self.elements
        m.phase, m.shared_inv, m.log = self.phase, self.shared_inv, list(self.log)
        m.reads, m.derive = list(self.reads), self.derive
        m.scratch, m.scratch_out, m.gathers = self.scratch, self.scratch_out, list(self.gathers)
        m.global_raw = self.global_raw
        m.blocks = self.blocks
        m.flags, m.guarded, m.no_sync, m.sync = self.flags, self.guarded, self.no_sync, list(self.sync)
        return m

    def special(self, s):
        return self.ids[s]

    def symbols(self):
        return self.k.shared

    def symbol(self, s):
        return I(ints.var("&" + s), 32)

    def param(self, name):
        return self.params[name]

    def param_load(self, addr, nbytes):
        """`ld.param`: a whole parameter, read at its declared width."""
        types = dict(self.k.params)
        if addr.offset or addr.base not in types or addr.base not in self.params:
            raise Unknown(f"parameter access {addr}")
        if types[addr.base] not in sem.WIDTH or sem.WIDTH[types[addr.base]] != 8 * nbytes:
            raise Unknown(f"{addr.base} ({types[addr.base]}) read as {nbytes} bytes")
        return self.params[addr.base]

    def cvta(self, op, a):
        return a

    def element(self, buf, space="global"):
        """The element type of a global buffer (shared arrays: 4-byte words)."""
        if space == "shared":
            return FLOAT_ELEMENT
        el = self.elements.get(buf)
        if el is not None:
            return el
        return INT_ELEMENT if buf in self.index_bounds else FLOAT_ELEMENT

    def _base(self, addr: Poly):
        for m, c in addr.terms:
            if len(m) == 1 and m[0].kind == "var" and m[0].name[0] in "@&" and c == 1:
                base = m[0].name
                off = addr - ints.var(base)
                if _bases(off):
                    raise Unknown(f"address {addr} is not one buffer plus an offset (it mixes buffer bases)")
                block = self.blocks.get(base[1:])
                if block is not None:
                    # a pointer to one rank's block (`vc.device_axis`): the offset stays in
                    # that block, checked per path; the element is rank * block + offset
                    buf, rank, size, p = block
                    n = self.element(buf).nbytes
                    self.bounds.append((f"{buf} through {p} (rank {core.pi(ints.to_iexpr(rank))}'s block, "
                                        f"in bytes)", off, size * n))
                    return buf, "global", off + rank * ints.const(size * n)
                return base[1:], ("shared" if base[0] == "&" else "global"), off
        raise Unknown(f"address {addr} is not a buffer plus an offset")

    def _split(self, addr: Poly, ins=None):
        """(buffer, space, element index) of a scalar access. The access width (the type of
        `ins`, when it has one) must be the buffer's element width, and the byte offset a
        multiple of it."""
        buf, space, off = self._base(addr)
        n = self.element(buf, space).nbytes
        ty = ins.op[-1] if getattr(ins, "op", None) else None
        if ty is not None and ACCESS_BYTES.get(ty) != n:
            raise Unknown(f"{buf} holds {n}-byte elements, accessed as {ty} (another type's bytes)")
        if not divides(n, off):
            raise Unknown(f"address {addr} is not a multiple of {n} past {buf}")
        return buf, space, Poly.of({mm: k // n for mm, k in off.terms})

    def aligned(self, space, base, offset, nbytes, ins):
        """A vector access of `nbytes` in all: aligned to its whole size past the buffer's
        base. A global buffer's base is an allocation's (256-byte aligned); a shared
        array's is only as aligned as its `.align` declares."""
        buf, sp, off = self._base(base.p + const(offset))
        if sp != space:
            raise Unknown("address space")
        if sp == "shared" and (getattr(self.k, "shared_align", {}).get(buf) or nbytes - 1) % nbytes:
            raise Unknown(f"a {nbytes}-byte vector access of shared {buf}, declared .align "
                          f"{getattr(self.k, 'shared_align', {}).get(buf)} (a misaligned vector access)")
        if not divides(nbytes, off):
            raise Unknown(f"a {nbytes}-byte vector access of {buf} at {off}, not a multiple of {nbytes} "
                          "(a misaligned vector access)")

    def index(self, buf, e: Poly, defer=False):
        shape = self.shapes[buf]
        size = int(np.prod(shape))
        if defer:
            self.bounds.append((buf, e, size))      # checked once the path's conditions are known
        else:
            in_bounds(self.R, buf, e, size)
        if not shape:                               # a 0-d tensor: its one element, e = 0
            return ()
        idx = []
        for d in reversed(shape[1:]):
            idx.append(ints.mod(e, d, self.R))
            e = ints.div(e, d, self.R)
        idx.append(e)
        return tuple(reversed(idx))

    def index_of(self, buf, e):
        """An index tensor's element: in bounds (checked per path) and itself independent of
        loaded data (a gather of a gather would need the inner bound threaded through)."""
        if self.R.data_atoms(e):
            raise Unknown(f"{buf} read at an element that depends on loaded index data")
        self.index(buf, e, True)

    def _phased(self, buf, e):
        """A load of shared array `buf`, or of an output a one-CTA launch reads back
        (`global_raw`), at element e: what the phase's contents say it holds. Established
        by the stores of an earlier phase (checked in vc.py), unchanged since (no store to
        `buf` in this phase)."""
        self.index(buf, e, True)
        inv = self.shared_inv.get(self.phase, {}).get(buf)
        if inv is None and self.derive is not None:
            # not derived yet: an opaque value for now; vc derives this phase's contents
            # from the stores before it and explores again, until no such value is left
            self.derive.add((self.phase, buf))
            self.log.append((self.phase, buf, "ld"))
            return F(Read(f"unresolved {buf}", ()))
        if inv is None:
            raise Unknown(f"a load of {buf} in phase {self.phase}, for which no invariant says what it holds")
        self.log.append((self.phase, buf, "ld"))
        if hasattr(inv, "at"):              # derived contents: the writer's value
            if self.R.data_atoms(e):
                raise Unknown(f"a load of {buf} at an element that depends on loaded index data")
            value, site, sigma = inv.at(e, self.R)
            self.reads.append((self.phase, buf, e, site, sigma))
            return F(value)
        return F(ints.canonical(inv(ints.to_iexpr(e)), self.R))

    def load(self, space, base, offset, ins):
        buf, sp, e = self._split(base.p + const(offset), ins)
        if sp != space:
            raise Unknown("address space")
        if space == "shared":
            return self._phased(buf, e)
        if buf in self.scratch_out:
            raise Unknown(f"scratch buffer {buf} is read by the launch that writes it (read before it is written)")
        if buf in self.scratch:
            # A scratch buffer an earlier launch wrote: the value its one writer stored,
            # through the writer's thread variables solved from the element read. vc checks
            # every reading thread against the writer's stores by enumeration.
            if self.R.data_atoms(e):
                raise Unknown(f"scratch buffer {buf} read at an element that depends on loaded index data")
            self.index(buf, e, True)
            value, site, sigma = self.scratch[buf].at(e, self.R)
            self.gathers.append((buf, e, site, sigma))
            return F(value)
        if self.global_raw and buf in self.written and buf not in self.scratch_out:
            # an output this one-CTA launch stores and reads back, across a barrier: derived
            # as shared contents are. A non-coherent load (`ld.global.nc`, the read-only
            # cache) may return what the buffer held before the launch: refused.
            if "nc" in getattr(ins, "op", ()):
                raise Unknown(f"{buf} is written by the kernel and read through the non-coherent cache (ld.global.nc)")
            if self.element(buf).kind != "real":
                raise Unknown(f"{buf} is read and written by the kernel, and holds integers")
            return self._phased(buf, e)
        if buf in self.flags:
            raise Unknown(f"{buf} is a flag buffer: read only by the ld.acquire.sys of a spin-wait")
        if buf in self.guarded and any(ev.kind == "wait" for ev in self.sync):
            # an output read after a spin-wait on this path: its definition at the element
            # read, as `_ReadBack` reads an output after a barrier. `vc._check_sync` proves
            # that the release the wait observes comes after the element's one store.
            if "nc" in getattr(ins, "op", ()):
                raise Unknown(f"{buf} is written by the kernel and read through the non-coherent cache (ld.global.nc)")
            if self.element(buf).kind != "real":
                raise Unknown(f"{buf} is read and written by the kernel, and holds integers")
            if self.R.data_atoms(e):
                raise Unknown(f"{buf} read after a spin-wait at an element that depends on loaded index data")
            self.index(buf, e, True)
            value, _, _ = self.guarded[buf].at(e, self.R)
            self.sync.append(Sync("guarded", buf, e, site=ins))
            return F(value)
        if any(s[1] == buf for s in self.stores) or buf in self.written:
            raise Unknown(f"{buf} is read and written by the kernel")
        el = self.element(buf)
        ty = ins.op[-1] if getattr(ins, "op", None) else None
        if buf in self.index_bounds:
            # An integer element of an index tensor: by the spec's contract a natural below
            # its bound, which the element's type holds (buffer_contract). A zero-extending
            # load (.b, .u) gives that natural in the wider register; a sign-extending one
            # (.s) only when the bound leaves the element's sign bit clear. The value is a
            # data atom over that interval; the VC reads it back as `IRead(buf, ...)`.
            w = 8 * el.nbytes
            if el.kind != "index" or ty is None or ty[0] not in "bsu":
                raise Unknown(f"{buf} holds {w}-bit integers (an index tensor), loaded as {ty}")
            if ty[0] == "s" and self.index_bounds[buf] > 1 << (w - 1):
                raise Unknown(f"{buf}: a sign-extending {ty} load of naturals below {self.index_bounds[buf]}")
            self.index_of(buf, e)                   # its element in bounds, and not data-indexed
            return I(self.R.data_var(buf, e, self.index_bounds[buf]), max(w, 16))
        if el.kind != "real":
            raise Unknown(f"{buf} holds integers, but the spec has no index bound for it")
        return F(Read(buf, tuple(ints.to_iexpr(i) for i in self.index(buf, e, True))))

    def store(self, space, base, offset, value, ins):
        buf, sp, e = self._split(base.p + const(offset), ins)
        if buf in self.flags:
            raise Unknown(f"a store to flag buffer {buf} that is no release pattern ({RELEASE_PATTERNS})")
        if self.R.data_atoms(e):
            raise Unknown(f"a store to {buf} at an element that depends on loaded index data (a scatter)")
        el = self.element(buf, space)
        if el.kind != "real":
            raise Unknown(f"a store to {buf}, which holds integers (an index tensor)")
        if isinstance(value, I):
            # float memory: an integer register stored there holds a constant bit pattern,
            # the finite float those bits encode; a computed integer is a bit trick
            value = self.dom.as_float(value, el.fmt)
        elif isinstance(value, Lg2):
            value.e                                  # raises its own refusal
        elif not isinstance(value, F):
            raise Unknown(f"a store to {buf} of a predicate")
        self.index(buf, e, True)
        if space == "shared":
            self.log.append((self.phase, buf, "st"))
            space = f"shared@{self.phase}"
        elif self.global_raw:
            self.log.append((self.phase, buf, "st"))      # a load of buf in this phase is refused
        self.stores.append((space, buf, e, value))

    def barrier(self, ins):
        self.stores.append(("bar", id(ins), None, None))      # which barrier: its instruction
        self.phase += 1

    # flags (multi-GPU step 2) -----------------------------------------------------------
    def _flag_access(self, what):
        if self.no_sync:
            raise Unknown(f"{what} inside a counted loop (flags are read and written outside loops only)")
        if not self.flags:
            raise Unknown(f"{what} in a launch without flag buffers (`// lemma: flag`, multi_gpu.py)")

    def _word(self, x, what):
        """A 32-bit flag value: an exact integer that is a natural below 2^32 everywhere."""
        if not isinstance(x, I):
            raise Unknown(f"{what} is not an exact integer")
        lo, hi = self.R.of(x.p)
        if lo < 0 or hi >= 1 << 32:
            raise Unknown(f"{what} {x.p} may leave the 32-bit unsigned range [{lo}, {hi}]")
        return x.p

    def fence(self, ins, semantics, scope):
        """`fence.sc` / `fence.acq_rel` (or `membar`): at `.sys` scope only."""
        self._flag_access(f"a fence ({ins})")
        if scope != "sys":
            raise Unknown(f"{ins}: scope .{scope} does not hold the peer GPU")
        self.sync.append(Sync("fence", stores=tuple(self.stores), marks=(len(self.stores), len(self.bounds)),
                              site=ins))

    def sync_store(self, ins, base, offset, value, semantics, scope):
        """A strong store to a flag: a release pattern, `st.release.sys`, or `st.relaxed.sys`
        right after a `.sys` fence with no memory access between them (then the stores it
        makes visible are those before the fence)."""
        self._flag_access(f"a flag store ({ins})")
        if not isinstance(base, I):
            raise Unknown(f"{ins}: address that is not an exact integer")
        marks = (len(self.stores), len(self.bounds))       # the accesses before this store's own
        buf, sp, e = self._split(base.p + const(offset), ins)
        if buf not in self.flags:
            raise Unknown(f"{ins}: a {semantics} store to {buf}, which is not a flag buffer (`// lemma: flag`)")
        if self.R.data_atoms(e):
            raise Unknown(f"a store to flag buffer {buf} at an element that depends on loaded index data")
        if semantics == "volatile":
            raise Unknown(f"a store to flag buffer {buf} that is no release pattern ({RELEASE_PATTERNS})")
        if scope != "sys":
            raise Unknown(f"{buf}: {ins}: scope .{scope} does not hold the peer GPU")
        last = self.sync[-1] if self.sync else None
        if semantics == "release":
            before = tuple(self.stores)
        elif semantics == "relaxed" and last is not None and last.kind == "fence" and \
                last.marks == marks:
            before = last.stores
        else:
            raise Unknown(f"a store to flag buffer {buf} that is no release pattern ({RELEASE_PATTERNS})")
        v = self._word(value, f"the value a release stores to {buf},")
        self.index(buf, e, True)
        self.sync.append(Sync("release", buf, e, v, before, site=ins))

    def wait_region(self, wait, regs):
        """A recognized spin-wait (`waits.Wait`), run as one step: it reads flag `buf` at
        one element until it reads v, and changes nothing else (the explorer drops the
        registers it writes)."""
        self._flag_access(f"the spin-wait at {wait.head}")
        base = regs.get(wait.address.base)
        if not isinstance(base, I):
            raise Unknown(f"the spin-wait at {wait.head}: its address {wait.address.base} holds no exact integer")
        buf, sp, e = self._split(base.p + const(wait.address.offset))
        if sp != "global" or buf not in self.flags:
            raise Unknown(f"a spin-wait at {wait.head} on {buf}, which is not a flag buffer (`// lemma: flag`)")
        if self.R.data_atoms(e):
            raise Unknown(f"a spin-wait on flag buffer {buf} at an element that depends on loaded index data")
        if isinstance(wait.value, int):
            v = const(wait.value)
        else:
            v = self._word(regs.get(wait.value), f"the value the spin-wait at {wait.head} waits for,")
        self.index(buf, e, True)
        self.sync.append(Sync("wait", buf, e, v, site=wait.head))

    def bad_wait(self, bad, regs):
        """The refusal of a spin-wait `waits` does not admit, naming the buffer it reads."""
        what = "it"
        base = regs.get(bad.address.base) if bad.address is not None else None
        if isinstance(base, I):
            try:
                what = self._base(base.p)[0]
            except Unknown:
                pass
        raise Unknown(bad.why.replace(" reads it ", f" reads {what} "))


# The release patterns on a flag (MULTI_GPU_STEP2.md), for refusals.
RELEASE_PATTERNS = "st.release.sys, or fence.sc.sys / fence.acq_rel.sys right before st.relaxed.sys"


Memory = _Mem


# (`fence` / `membar`: a flag event the memory records for the path, not for one side)
_ARM_EFFECTS = ("st", "bar", "bra", "ret", "exit", "shfl", "vote", "cp", "mma", "ldmatrix", "atom", "red",
                "fence", "membar")


def _arm(kernel, label, branch, join):
    """The instructions of one side of a diamond: none when the side is the join itself,
    else the one block `label`, entered only from the branch block and leaving only to the
    join (by falling through or by an unconditional jump), with no store, barrier,
    collective or other jump."""
    if label == join:
        return []
    block = kernel.blocks[label]
    into = [b.label for b in kernel.blocks.values() if label in b.succ]
    body = list(block.instrs)
    if body and body[-1].op[0] == "bra" and body[-1].guard is None and body[-1].args[0] == join:
        body = body[:-1]
    if block.succ != [join] or into != [branch] or label == kernel.entry:
        raise Unknown(f"a branch on a float comparison whose side {label} is not one block into {join}")
    for x in body:
        if x.op[0] in _ARM_EFFECTS or x.guard:
            raise Unknown(f"a branch on a float comparison over a side with an effect: {x}")
    return body


def diamond(kernel, block, ins, p, regs, dom, mem):
    """`@p bra T` on a float predicate, as a short diamond: each side is empty or one block
    of its own (`_arm`) and both meet at one join J (one-sided: the fall-through block falls
    into J = T; two-sided: both T and the fall-through block lead to J). Both sides run on
    their own copy of the registers; at J every register they leave different is the real
    `select(taken, T side, fall-through side)`, and a register only one side defines, or
    one no real selection can join, is unavailable. Returns J."""
    if len(block.succ) != 2 or block.succ[0] != ins.args[0]:
        raise Unknown(f"a branch on a float comparison that is not a short diamond: {ins}")
    target, fall = block.succ
    succ_fall = kernel.blocks[fall].succ
    if succ_fall == [target]:
        join = target
    else:
        join = kernel.blocks[target].succ[0] if kernel.blocks[target].succ else None
        if join is None or succ_fall != [join]:
            raise Unknown(f"a branch on a float comparison that is not a short diamond: {ins}")
    sides = []
    for label in (target, fall):
        mine = dict(regs)
        for x in _arm(kernel, label, block.label, join):
            sem.step(x, mine, dom, mem)
        sides.append(mine)
    taken = FP(_not(p.ind)) if ins.negated else p      # where the jump to T is taken
    yes, no = sides
    joined = {}
    for r in set(yes) & set(no):
        a, b = yes[r], no[r]
        if a == b:
            joined[r] = a
            continue
        try:
            joined[r] = dom.select(taken, a, b)
        except Unknown:
            pass                                           # cannot be joined: unavailable after J
    regs.clear()
    regs.update(joined)
    return join


MAX_PATHS = 512

_FLIP_CMP = {"lt": "ge", "ge": "lt", "le": "gt", "gt": "le", "eq": "ne", "ne": "eq"}


def _tri_pred(p, R):
    """True/False when predicate `p` holds/fails at every point of `R`, else None."""
    if isinstance(p, P):
        if not all(isinstance(x, I) for x in (p.a, p.b)):
            return None
        lo, hi = R.of(p.a.p - p.b.p)
        eq = True if lo == hi == 0 else False if hi < 0 or lo > 0 else None
        v = {"eq": eq, "ne": None if eq is None else not eq,
             "lt": True if hi < 0 else False if lo >= 0 else None,
             "le": True if hi <= 0 else False if lo > 0 else None,
             "gt": True if lo > 0 else False if hi <= 0 else None,
             "ge": True if lo >= 0 else False if hi < 0 else None}.get(p.cmp)
        return None if v is None else (not v if p.neg else bool(v))
    if isinstance(p, PB):
        vals = [_tri_pred(q, R) for q in p.args]
        stop = p.op == "or"
        v = stop if stop in vals else (None if None in vals else not stop)
        return None if v is None else (not v if p.neg else bool(v))
    return None


def _tighten_le(bounds, v, coef, k):
    """Tighten `bounds` with integer inequality `coef * v + k <= 0`; return None if empty."""
    lo, hi = bounds[v]
    if coef > 0:
        hi = min(hi, (-k) // coef)
    elif coef < 0:
        c = -coef
        lo = max(lo, (k + c - 1) // c)
    elif k > 0:
        return None
    if lo > hi:
        return None
    if (lo, hi) == bounds[v]:
        return bounds
    return {**bounds, v: (lo, hi)}


def _tighten_bounds(bounds, p, truth):
    """Soundly tighten per-variable box `bounds` with `(p, truth)`. Returns None if empty."""
    if bounds is None:
        return None
    if isinstance(p, PB):
        eff = truth != p.neg
        if p.op == "and" and eff:
            for q in p.args:
                bounds = _tighten_bounds(bounds, q, True)
            return bounds
        if p.op == "or" and not eff:
            for q in p.args:
                bounds = _tighten_bounds(bounds, q, False)
            return bounds
        return bounds
    if not isinstance(p, P) or not all(isinstance(x, I) for x in (p.a, p.b)):
        return bounds
    cmp = _FLIP_CMP[p.cmp] if (truth == p.neg) else p.cmp
    d = p.a.p - p.b.p
    var_name, coef, k = None, 0, 0
    for mono, c in d.terms:
        if not mono:
            k += c
        elif len(mono) == 1 and mono[0].kind == "var" and var_name in (None, mono[0].name):
            var_name = mono[0].name
            coef += c
        else:
            return bounds
    if var_name is None or var_name.startswith("$") or var_name not in bounds or coef == 0:
        return bounds
    if cmp == "le":
        return _tighten_le(bounds, var_name, coef, k)
    if cmp == "lt":
        return _tighten_le(bounds, var_name, coef, k + 1)
    if cmp == "ge":
        return _tighten_le(bounds, var_name, -coef, -k)
    if cmp == "gt":
        return _tighten_le(bounds, var_name, -coef, -k + 1)
    if cmp == "eq":
        return _tighten_le(_tighten_le(bounds, var_name, coef, k), var_name, -coef, -k) if _tighten_le(bounds, var_name, coef, k) is not None else None
    if cmp == "ne":
        lo, hi = bounds[var_name]
        if coef * lo + k == 0:
            lo += 1
        if coef * hi + k == 0:
            hi -= 1
        if lo > hi:
            return None
        return bounds if (lo, hi) == bounds[var_name] else {**bounds, var_name: (lo, hi)}
    return bounds


def explore(kernel, start, regs, cutpoints, mk_mem, conds=()):
    """Every path from `start` to the next cutpoint or `ret`, executing symbolically. A
    spin-wait (`waits`) is run as one step by the memory (`_Mem.wait_region`); a spin-wait
    `waits` does not admit is refused."""
    from . import waits
    regions = waits.find(kernel)
    out = []
    init_mem = mk_mem()
    init_bounds = dict(init_mem.dom.R.r) if init_mem is not None else {}
    for p, truth in conds:
        init_bounds = _tighten_bounds(init_bounds, p, truth)
        if init_bounds is None:
            return out

    last = [None, None]

    def on_path(mem, bounds):
        """Point the domain's no-wrap check (`Terms.path_R`) at this path's thread box."""
        dom = getattr(mem, "dom", None)
        if dom is None or not hasattr(dom, "path_R"):
            return
        if last[0] is not bounds:
            R = dom.R
            tight = {v: b for v, b in bounds.items() if v in R.r and R.r[v] != b}
            last[0], last[1] = bounds, (R.narrowed(tight) if tight else None)
        dom.path_R = last[1]

    def spin(w, regs, mem):
        """A spin-wait as one step: left to its exit, the registers it writes unavailable."""
        if mem is None or not hasattr(mem, "wait_region"):
            raise Unknown(f"a spin-wait at {w.head}")
        mem.wait_region(w, regs)
        for r in w.written:
            regs.pop(r, None)
        return w.exit

    def go(label, regs, conds, mem, first, visited, bounds):
        while True:
            if label in cutpoints and not first:
                out.append(Path(start, label, regs, list(conds), mem.stores, mem.bounds, mem.log,
                                reads=mem.reads, gathers=mem.gathers, sync=mem.sync))
                if len(out) > MAX_PATHS:
                    raise Unknown(f"more than {MAX_PATHS} paths from {start}")
                return
            if label in visited:
                raise Unknown(f"cycle at {label} without a cutpoint invariant")
            visited.add(label)
            first = False
            if label in regions.bad:
                if mem is None or not hasattr(mem, "bad_wait"):
                    raise Unknown(f"a spin-wait at {label}")
                mem.bad_wait(regions.bad[label], regs)
            if label in regions.heads:
                label = spin(regions.heads[label], regs, mem)
                continue
            block = kernel.blocks[label]
            for k, ins in enumerate(block.instrs):
                if (label, k) in regions.firsts:          # the load before a spin-wait's loop
                    label = spin(regions.firsts[label, k], regs, mem)
                    break
                if ins.op[0] == "ret":
                    out.append(Path(start, "ret", regs, list(conds), mem.stores, mem.bounds, mem.log,
                                    reads=mem.reads, gathers=mem.gathers, sync=mem.sync))
                    if len(out) > MAX_PATHS:
                        raise Unknown(f"more than {MAX_PATHS} paths from {start}")
                    return
                if ins.op[0] == "bra":
                    if ins.guard is None:
                        label = ins.args[0]
                        break
                    p = regs.get(ins.guard)
                    if isinstance(p, FP):
                        on_path(mem, bounds)
                        label = diamond(kernel, block, ins, p, regs, mem.dom, mem)
                        break
                    if isinstance(p, I) and p.p.const() in (0, 1):     # mov.pred %p, 0
                        label = ins.args[0] if bool(p.p.const()) != ins.negated else block.succ[1]
                        break
                    if not isinstance(p, (P, PB)):
                        raise Unknown(f"a branch on {ins.guard}, which holds no comparison")
                    if ins.negated:
                        p = negate(p)
                    fall = block.succ[1] if len(block.succ) > 1 else None
                    dec = _tri_pred(p, ints.Ranges({**(mem.dom.R.r if mem is not None else {}), **bounds}))
                    if dec is True:
                        conds = conds + ((p, True),)
                        label = ins.args[0]
                        break
                    if dec is False:
                        conds = conds + ((p, False),)
                        label = fall
                        break
                    tb = _tighten_bounds(bounds, p, True)
                    fb = _tighten_bounds(bounds, p, False)
                    if tb is not None and fb is not None:
                        m2 = mem.fork()
                        go(ins.args[0], dict(regs), conds + ((p, True),), m2, False, visited.copy(), tb)
                        conds = conds + ((p, False),)
                        bounds = fb
                        label = fall
                    elif tb is not None:
                        conds = conds + ((p, True),)
                        bounds = tb
                        label = ins.args[0]
                    elif fb is not None:
                        conds = conds + ((p, False),)
                        bounds = fb
                        label = fall
                    else:
                        return
                    break
                on_path(mem, bounds)
                sem.step(ins, regs, mem.dom, mem)
            else:
                label = block.succ[0]

    try:
        go(start, dict(regs), tuple(conds), init_mem, True, set(), init_bounds)
    finally:
        if init_mem is not None and hasattr(init_mem.dom, "path_R"):
            init_mem.dom.path_R = None
    return out
