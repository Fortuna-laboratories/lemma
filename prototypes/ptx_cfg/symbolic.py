"""Symbolic execution of the PTX graph between cutpoints, with `sem.step` over terms.

Registers hold integers as `ints.Poly` (the exact value; a step that could wrap is
refused), floats as Lemma expressions (`core.Expr`, over the reals as everywhere in
Lemma), predicates as comparisons. A path starts at the entry or a cutpoint, with the
registers the cutpoint's invariant gives, and ends at the next cutpoint or `ret`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lemma.core import Add, Const, Fn, Max, Mul, Neg, Read, Select
from lemma.core import exact_reciprocal as core_exact_reciprocal
import ints
from ints import Poly, Ranges, Unknown, const
import sem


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
    from uop import UNORDERED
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


class Terms:
    """Integers exactly, floats over the reals (dtype-blind, as Lemma's source readers).

    Every floating type is read as the reals: f16, bf16, f32 and f64 arithmetic, the
    `.rn` rounding, `.ftz` subnormal flushing and the `.approx` hardware approximations
    all denote the exact real operation, and a float-to-float conversion is the
    identity. A float comparison is a 0/1 real indicator built from step (`FP`), and a
    selection by one is the real `b + ind (a - b)`. What has no real reading refuses:
    directed rounding (a bit-trick signal), rounding to an integer, saturation,
    flush-to-zero comparisons (a subnormal flushed to zero changes the outcome, not just
    the value), an integer chosen by a float comparison, and base-2 exp/log (Lemma has no
    exp2, and 2^x = exp(x ln 2) needs ln 2, which no binary constant is)."""

    float_types = sem.FLOATS

    def __init__(self, R: Ranges):
        self.R = R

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
        lo, hi = self.R.of(p)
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
                if not run & (run + 1):        # one run of bits
                    o = args[0]
                    return IOr(self.iop("and", ty, [o.a, args[1]]), self.iop("and", ty, [o.b, args[1]]), w)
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
            for x, y in ((p[0], p[1]), (p[1], p[0])):
                lo, hi = R.of(y)
                if lo < 0:
                    continue
                k = max(hi, 0).bit_length()
                if divides(1 << k, x):
                    r = x + y
                    break
            else:
                if all(R.of(x)[0] >= 0 for x in p):
                    return IOr(args[0], args[1], w)       # overlapping bits: for a comparison only
                raise Unknown(f"or of {p} that is not an addition")
        elif name == "popc":
            k = p[0].const()
            if k is None or k < 0: raise Unknown(f"popc.{ty} of a value that is not a constant")
            r = const(bin(k).count("1"))
        elif name in ("min", "max", "div", "rem", "xor", "not"):
            if name == "div" and p[1].const():
                r = ints.div(p[0], p[1].const(), R)
            elif name == "rem" and p[1].const():
                r = ints.mod(p[0], p[1].const(), R)
            else:
                raise Unknown(f"{name}.{ty}")
        else:
            raise Unknown(f"{name}.{ty}")
        return I(self._fit(r, ty, w), w)

    def setp_flags(self, cmp, ty, a, b, flags):
        raise Unknown(f"setp.{cmp}.{'.'.join(flags)}.{ty}: a flushed float comparison has no real reading")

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


def in_bounds(R, buf, e, size):
    lo, hi = R.of(e)
    if lo < 0 or hi >= size:
        raise Unknown(f"{buf}: element {e} may be outside [0, {size}) (interval [{lo}, {hi}])")


class _Mem:
    """Addresses: a global pointer is a buffer's base (an opaque atom `@name`) plus a
    byte offset; a shared address is a symbol's atom `&name` plus a byte offset."""

    def __init__(self, kernel, ids: dict, params: dict, shapes: dict, R: Ranges, dom):
        self.k, self.ids, self.params, self.shapes, self.R, self.dom = kernel, ids, params, shapes, R, dom
        self.stores, self.barriers, self.bounds = [], 0, []
        self.phase, self.shared_inv, self.log = 0, {}, []
        self.loaded_shared = []
        self.reads = []
        self.derive = None      # a set: collect loads no invariant covers yet (vc derives them)
        self.gathers = []

    written = ()
    index_bounds = {}           # integer index buffers (spec `index[...] < bound`): name -> bound
    scratch = {}                # scratch buffers an earlier launch wrote: name -> contents (vc._Scratch)
    scratch_out = frozenset()   # scratch buffers this launch writes

    def fork(self):
        m = _Mem(self.k, self.ids, self.params, self.shapes, self.R, self.dom)
        m.stores, m.written, m.bounds = list(self.stores), self.written, list(self.bounds)
        m.index_bounds = self.index_bounds
        m.phase, m.shared_inv, m.log = self.phase, self.shared_inv, list(self.log)
        m.reads, m.derive = list(self.reads), self.derive
        m.scratch, m.scratch_out, m.gathers = self.scratch, self.scratch_out, list(self.gathers)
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

    def _split(self, addr: Poly):
        for m, c in addr.terms:
            if len(m) == 1 and m[0].kind == "var" and m[0].name[0] in "@&" and c == 1:
                base = m[0].name
                off = addr - ints.var(base)
                if not divides(4, off):
                    raise Unknown(f"address {addr} is not a multiple of 4 past {base}")
                e = Poly.of({mm: k // 4 for mm, k in off.terms})
                return base[1:], ("shared" if base[0] == "&" else "global"), e
        raise Unknown(f"address {addr} is not a buffer plus an offset")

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

    def load(self, space, base, offset, ins):
        buf, sp, e = self._split(base.p + const(offset))
        if sp != space:
            raise Unknown("address space")
        if space == "shared":
            # what the phase invariant says this element holds: established by the stores of
            # the phase before (checked in vc.py), unchanged since (no store in this phase)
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
        if any(s[1] == buf for s in self.stores) or buf in self.written:
            raise Unknown(f"{buf} is read and written by the kernel")
        if buf in self.index_bounds:
            # A 32-bit integer element of an index tensor: by the spec's contract a natural
            # below its bound, so its signed and unsigned readings agree. The value is a
            # data atom over that interval; the VC reads it back as `IRead(buf, ...)`.
            ty = ins.op[-1] if getattr(ins, "op", None) else None
            if ty not in ("b32", "s32", "u32"):
                raise Unknown(f"{buf} holds 32-bit integers (an index tensor), loaded as {ty}")
            self.index_of(buf, e)                   # its element in bounds, and not data-indexed
            return I(self.R.data_var(buf, e, self.index_bounds[buf]), 32)
        return F(Read(buf, tuple(ints.to_iexpr(i) for i in self.index(buf, e, True))))

    def store(self, space, base, offset, value, ins):
        buf, sp, e = self._split(base.p + const(offset))
        if self.R.data_atoms(e):
            raise Unknown(f"a store to {buf} at an element that depends on loaded index data (a scatter)")
        if isinstance(value, I):
            # float memory: an integer register stored there holds a constant bit pattern,
            # the finite float those bits encode; a computed integer is a bit trick
            value = self.dom.as_float(value, "f32")
        elif not isinstance(value, F):
            raise Unknown(f"a store to {buf} of a predicate")
        self.index(buf, e, True)
        if space == "shared":
            self.log.append((self.phase, buf, "st"))
            space = f"shared@{self.phase}"
        self.stores.append((space, buf, e, value))

    def barrier(self, ins):
        self.stores.append(("bar", id(ins), None, None))      # which barrier: its instruction
        self.phase += 1


_ARM_EFFECTS = ("st", "bar", "bra", "ret", "exit", "shfl", "vote", "cp", "mma", "ldmatrix", "atom", "red")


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


def explore(kernel, start, regs, cutpoints, mk_mem, conds=()):
    """Every path from `start` to the next cutpoint or `ret`, executing symbolically."""
    out = []

    def go(label, regs, conds, mem, first, visited):
        while True:
            if label in cutpoints and not first:
                out.append(Path(start, label, regs, list(conds), mem.stores, mem.bounds, mem.log,
                                reads=mem.reads, gathers=mem.gathers))
                return
            if label in visited:
                raise Unknown(f"cycle at {label} without a cutpoint invariant")
            visited.add(label)
            first = False
            block = kernel.blocks[label]
            for ins in block.instrs:
                if ins.op[0] == "ret":
                    out.append(Path(start, "ret", regs, list(conds), mem.stores, mem.bounds, mem.log,
                                    reads=mem.reads, gathers=mem.gathers))
                    return
                if ins.op[0] == "bra":
                    if ins.guard is None:
                        label = ins.args[0]
                        break
                    p = regs.get(ins.guard)
                    if isinstance(p, FP):
                        label = diamond(kernel, block, ins, p, regs, mem.dom, mem)
                        break
                    if isinstance(p, I) and p.p.const() in (0, 1):     # mov.pred %p, 0
                        label = ins.args[0] if bool(p.p.const()) != ins.negated else block.succ[1]
                        break
                    if not isinstance(p, P):
                        raise Unknown(f"a branch on {ins.guard}, which holds no comparison")
                    if ins.negated:
                        p = negate(p)
                    fall = block.succ[1] if len(block.succ) > 1 else None
                    m2 = mem.fork()
                    go(ins.args[0], dict(regs), conds + ((p, True),), m2, False, visited.copy())
                    conds = conds + ((p, False),)
                    label = fall
                    break
                sem.step(ins, regs, mem.dom, mem)
            else:
                label = block.succ[0]

    go(start, dict(regs), tuple(conds), mk_mem(), True, set())
    return out
