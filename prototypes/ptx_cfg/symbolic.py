"""Symbolic execution of the PTX graph between cutpoints, with `sem.step` over terms.

Registers hold integers as `ints.Poly` (the exact value; a step that could wrap is
refused), floats as Lemma expressions (`core.Expr`, over the reals as everywhere in
Lemma), predicates as comparisons. A path starts at the entry or a cutpoint, with the
registers the cutpoint's invariant gives, and ends at the next cutpoint or `ret`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lemma.core import Add, Const, Mul, Neg, Read, Fn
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


def _f32(bits):
    return float(np.uint32(bits).view(np.float32))


class Terms:
    def __init__(self, R: Ranges):
        self.R = R

    def iconst(self, v, w):
        return I(const(v), w)

    def fconst(self, bits):
        return F(Const(_f32(bits)))

    def _fit(self, p, ty, w):
        lo, hi = self.R.of(p)
        signed = ty in sem.SIGNED
        a, b = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
        if ty.startswith("b"):
            a = -(1 << (w - 1))
        if lo < a or hi > b:
            raise Unknown(f"{p} may leave the {ty} range [{lo}, {hi}]")
        return p

    def iop(self, name, ty, args, mods=()):
        w = sem.WIDTH[ty]
        if any(not isinstance(x, I) for x in args):
            raise Unknown(f"{name}.{ty} on a float or predicate")
        p = [x.p for x in args]
        for x in p:
            self._fit(x, ty, w)
        R = self.R
        if name == "add": r = p[0] + p[1]
        elif name == "sub": r = p[0] - p[1]
        elif name == "neg": r = -p[0]
        elif name == "mul":
            r = p[0] * p[1]
            if "wide" in mods:
                return I(r, 2 * w)
            if "hi" in mods:
                raise Unknown("mul.hi (division by a constant through a magic multiplier)")
        elif name == "mad":
            if "wide" in mods or "hi" in mods:
                raise Unknown(f"mad.{mods}")
            r = p[0] * p[1] + p[2]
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
                raise Unknown(f"or of {p} that is not an addition")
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

    def setp(self, cmp, ty, a, b):
        if ty == "f32":
            raise Unknown("a float comparison")
        w = sem.WIDTH[ty]
        signed = (-(1 << (w - 1)), (1 << (w - 1)) - 1)
        unsigned = (0, (1 << w) - 1)
        windows = [signed] if ty in sem.SIGNED else [unsigned] if ty.startswith("u") else [signed, unsigned]
        for lo_w, hi_w in windows:          # the bits compare as the exact values do inside one window
            if all(lo_w <= self.R.of(x.p)[0] and self.R.of(x.p)[1] <= hi_w for x in (a, b)):
                return P(cmp, a, b)
        raise Unknown(f"setp.{cmp}.{ty} of values that may wrap")

    def select(self, p, a, b):
        raise Unknown("selp")

    def pred(self, name, *a):
        if name == "not":
            return P(a[0].cmp, a[0].a, a[0].b, not a[0].neg)
        raise Unknown(f"{name}.pred")

    def cvt(self, to, frm, a, mods=()):
        if {to, frm} & {"f32", "bf16"}:
            raise Unknown(f"cvt.{to}.{frm}")
        p = self._fit(a.p, frm, sem.WIDTH[frm])
        return I(self._fit(p, to, sem.WIDTH[to]), sem.WIDTH[to])

    def fop(self, name, args, mods=()):
        if any(not isinstance(x, F) for x in args):
            raise Unknown(f"{name}.f32 on the bits of an integer (a float bit trick)")
        if any(m in ("approx",) for m in mods) or name in ("ex2", "lg2", "rcp"):
            raise Unknown(f"{name}.{'.'.join(mods)}: approximate instruction")
        if any(m in ("rm", "rp", "rz") for m in mods):
            raise Unknown(f"{name} with directed rounding")
        e = [x.e for x in args]
        if name == "add": return F(Add(e[0], e[1]))
        if name == "sub": return F(Add(e[0], Neg(e[1])))
        if name == "mul": return F(Mul(e[0], e[1]))
        if name in ("fma", "mad"): return F(Add(Mul(e[0], e[1]), e[2]))
        if name == "neg": return F(Neg(e[0]))
        if name == "div": return F(Mul(e[0], Fn("recip", e[1])))
        if name == "sqrt": return F(Fn("sqrt", e[0]))
        if name == "max": raise Unknown("max.f32 (a Max needs the reduction form)")
        raise Unknown(f"{name}.f32")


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

    written = ()

    def fork(self):
        m = _Mem(self.k, self.ids, self.params, self.shapes, self.R, self.dom)
        m.stores, m.written, m.bounds = list(self.stores), self.written, list(self.bounds)
        m.phase, m.shared_inv, m.log = self.phase, self.shared_inv, list(self.log)
        return m

    def special(self, s):
        return self.ids[s]

    def symbols(self):
        return self.k.shared

    def symbol(self, s):
        return I(ints.var("&" + s), 32)

    def param(self, name):
        return self.params[name]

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
        idx = []
        for d in reversed(shape[1:]):
            idx.append(ints.mod(e, d, self.R))
            e = ints.div(e, d, self.R)
        idx.append(e)
        return tuple(reversed(idx))

    def load(self, space, base, offset, ins):
        buf, sp, e = self._split(base.p + const(offset))
        if sp != space:
            raise Unknown("address space")
        if space == "shared":
            # what the phase invariant says this element holds: established by the stores of
            # the phase before (checked in vc.py), unchanged since (no store in this phase)
            self.index(buf, e, True)
            inv = self.shared_inv.get(self.phase, {}).get(buf)
            if inv is None:
                raise Unknown(f"a load of {buf} in phase {self.phase}, for which no invariant says what it holds")
            self.log.append((self.phase, buf, "ld"))
            return F(ints.canonical(inv(ints.to_iexpr(e)), self.R))
        if any(s[1] == buf for s in self.stores) or buf in self.written:
            raise Unknown(f"{buf} is read and written by the kernel")
        return F(Read(buf, tuple(ints.to_iexpr(i) for i in self.index(buf, e, True))))

    def store(self, space, base, offset, value, ins):
        buf, sp, e = self._split(base.p + const(offset))
        self.index(buf, e, True)
        if space == "shared":
            self.log.append((self.phase, buf, "st"))
            space = f"shared@{self.phase}"
        self.stores.append((space, buf, e, value))

    def barrier(self, ins):
        self.stores.append(("bar", None, None, None))
        self.phase += 1


def explore(kernel, start, regs, cutpoints, mk_mem, conds=()):
    """Every path from `start` to the next cutpoint or `ret`, executing symbolically."""
    out = []

    def go(label, regs, conds, mem, first):
        while True:
            if label in cutpoints and not first:
                out.append(Path(start, label, regs, list(conds), mem.stores, mem.bounds, mem.log))
                return
            first = False
            block = kernel.blocks[label]
            for ins in block.instrs:
                if ins.op[0] == "ret":
                    out.append(Path(start, "ret", regs, list(conds), mem.stores, mem.bounds, mem.log))
                    return
                if ins.op[0] == "bra":
                    if ins.guard is None:
                        label = ins.args[0]
                        break
                    p = regs[ins.guard]
                    if ins.negated:
                        p = P(p.cmp, p.a, p.b, not p.neg)
                    fall = block.succ[1] if len(block.succ) > 1 else None
                    m2 = mem.fork()
                    go(ins.args[0], dict(regs), conds + ((p, True),), m2, False)
                    conds = conds + ((p, False),)
                    label = fall
                    break
                sem.step(ins, regs, mem.dom, mem)
            else:
                label = block.succ[0]

    go(start, dict(regs), tuple(conds), mk_mem(), True)
    return out
