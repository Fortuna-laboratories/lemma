"""N-stage `cp.async` ring-buffer pipelines with `ldmatrix` + `mma.sync`, proved at a loop cutpoint.

A kernel streams K-tiles through `num_stages` shared-memory slots: a prologue prefetches
tiles 0 .. S-2, the loop body retires tile k (`cp.async.wait_group` + `bar.sync`), runs
`ldmatrix` and `mma.sync.aligned.m16n8k16` on slot k % S and prefetches tile k + S - 1,
and a drain epilogue computes the last S - 1 tiles. This module checks the PTX that NVRTC
emits for such a kernel without unrolling the K loop:

* Integers are affine (`Lin`) in the CTA coordinates (`bx`, `by`) and, inside the loop, in
  `q` where the K-tile index is k = S*q + r. The body is run once per residue r, so every
  ring-slot address is a concrete number while global addresses stay symbolic. Bit tricks
  nvcc emits (`k & 1`, `~(k << 10) & 1024`, `mul.hi` by a magic constant for `k % 3`) are
  decided by exact rules on the affine form (`Dom`), never by sampling.
* Async copies use `bounded.AsyncShared` unchanged: each lane keeps a FIFO of committed
  groups, `wait_group N` retires all but the newest N, only a CTA barrier publishes retired
  data, and reading a reserved (in-flight) slot or overwriting a slot that a lane or an
  `ldmatrix` read since the last barrier is refused.
* At the loop head the state (live registers, the per-lane FIFOs with the tiles each
  pending halfword will hold, the reader/writer ownership left by the last barrier
  interval) is an invariant affine in q. An untrusted proposer fits it from trips
  k = r + S and r + 2S; the checker then proves entry (from the prologue), one symbolic
  step per residue, and the last trip + drain + stores. Float registers at the head are
  cut: each accumulator stands for the spec's partial reduction over the first 16*k
  elements of K (`Cut`).
* The floating-point content goes to Bend (`vc._flat`, `LEMMA_STRICT=1`): per output an
  entry claim (0 = the empty sum), one step claim per residue r over every tile m < KT with
  m % S = r (`sum[k: 16 m] + 16 products = sum[k: 16 m + 16]`), and the store claim
  (`sum[k: 16 KT]` against the spec). The products are what the MMA fragments actually
  hold (decoded through the ldmatrix/MMA lane layouts in `sem`), generalised over the
  CTA tile by an affine fit that Python checks against every lane. Drain-stage MMAs are
  checked to be instances of the proved step at their concrete m.

The proof costs O(S) symbolic trips and S + 2 Bend claims per output, independent of the
number of K-tiles. MMA16 is read over the reals as C + sum of 16 products (bf16 operands
are exact in f32; PTX leaves the accumulation order and rounding unspecified, see
CONV3X3_REPORT.md). `cp.async` sources are generic addresses of global buffers, as nvcc
emits them.
"""
from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from math import gcd
from multiprocessing import get_context
from pathlib import Path

from . import ptx
from . import sem
from .bounded import AsyncShared
from .lower_ptx import lower
from .sem import Refused
from .uop import Bits, SIGNED, WIDTH

HERE = Path(__file__).parent


def require(cond, why):
    if not cond:
        raise Refused(why)


# ------------------------------------------------------------------------------------------
# Symbolic integers: exact affine forms over named variables with box ranges
# ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Lin:
    terms: tuple        # ((var, coef), ...) sorted, coef != 0
    const: int = 0

    @staticmethod
    def var(name, coef=1):
        return Lin(((name, coef),), 0)

    def coef(self, v):
        return dict(self.terms).get(v, 0)

    def __add__(self, o):
        o = lift(o)
        d = dict(self.terms)
        for v, c in o.terms:
            d[v] = d.get(v, 0) + c
        return mk(d, self.const + o.const)

    __radd__ = __add__

    def __neg__(self):
        return mk({v: -c for v, c in self.terms}, -self.const)

    def __sub__(self, o):
        return self + (-lift(o))

    def __rsub__(self, o):
        return lift(o) - self

    def scale(self, k):
        return mk({v: c * k for v, c in self.terms}, self.const * k)

    def bounds(self, box):
        lo = hi = self.const
        for v, c in self.terms:
            if v not in box:
                raise Refused(f"no range for {v}")
            a, b = box[v]
            lo += min(c * a, c * b)
            hi += max(c * a, c * b)
        return lo, hi

    def subst(self, env):
        out = lift(self.const)
        for v, c in self.terms:
            out = out + lift(env[v] if v in env else Lin.var(v)).scale(c)
        return low(out)

    def __repr__(self):
        s = " + ".join(f"{c}*{v}" for v, c in self.terms)
        return f"({s} + {self.const})"


def mk(d, const):
    t = tuple(sorted((v, c) for v, c in d.items() if c))
    return Lin(t, const) if t else const


def lift(x):
    return x if isinstance(x, Lin) else Lin((), x)


def low(x):
    return x.const if isinstance(x, Lin) and not x.terms else x


def bounds(x, box):
    return lift(x).bounds(box)


def subst(x, env):
    return x.subst(env) if isinstance(x, Lin) else x


def pow2_dividing(x):
    """The largest p with 2**p dividing every variable coefficient (64 if there are none)."""
    g = 0
    for _, c in lift(x).terms:
        g = gcd(g, c)
    return 64 if g == 0 else (g & -g).bit_length() - 1


# ------------------------------------------------------------------------------------------
# Values
# ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Ptr:
    space: str          # generic, global, shared
    buf: str
    off: object = 0     # int or Lin, in bytes


@dataclass(frozen=True)
class Half:
    """One bf16 element of an input tensor: flat index (int or Lin)."""
    buf: str
    idx: object


@dataclass(frozen=True)
class FConst:
    bits: int


@dataclass(frozen=True)
class Cut:
    """An accumulator register at the loop head: the invariant's value for it."""
    tid: int
    reg: str


@dataclass(frozen=True)
class MMA:
    """C + sum over 16 products, one output element of mma.m16n8k16 (over the reals)."""
    c: object
    pairs: tuple        # 16 (a, b) halfwords


FLOAT = ("float",)      # template marker for a float register


def is_float(v):
    return isinstance(v, (FConst, Cut, MMA))


class Dom(Bits):
    """Bit-exact integers (`Bits`) extended to affine forms. A Lin holds the unsigned bit
    pattern of the register; every operation either yields an exact affine form whose
    range stays inside one wrap interval over the box, a decided constant, or refuses."""

    def __init__(self, box):
        self.box = box

    def fconst(self, bits, kind="f32"):
        require(kind == "f32", f"{kind} constant")
        return FConst(bits)

    def iconst(self, v, w):
        return self.wrap(v, w)

    def _wrap(self, x, w):
        """The w-bit result of a ring operation: the unsigned pattern when the exact value
        stays in one wrap interval over the box, else the exact value as a representative
        modulo 2**w (only ring operations and low-bit masks may use it; `_canon` pins it)."""
        x = low(x)
        if isinstance(x, int):
            return self.wrap(x, w)
        lo, hi = x.bounds(self.box)
        b = lo >> w
        return low(x - (b << w)) if hi >> w == b else x

    def _canon(self, x, w):
        x = low(x)
        if isinstance(x, int):
            return self.wrap(x, w)
        lo, hi = x.bounds(self.box)
        b = lo >> w
        require(hi >> w == b, f"symbolic value may wrap at {w} bits: {x}")
        return low(x - (b << w))

    def _num(self, x, ty):
        """The integer a register holds, read as ty: the representative shifted by a multiple
        of 2**w into [0, 2**w) (unsigned) or [-2**(w-1), 2**(w-1)) (signed), one shift for the
        whole box, or a refusal when the value depends on a wrap."""
        if isinstance(x, int):
            return self.num(x, ty)
        require(isinstance(x, Lin), f"operand {x!r} of a {ty} integer op")
        w = WIDTH[ty]
        bias = 1 << (w - 1) if ty in SIGNED else 0
        lo, hi = x.bounds(self.box)
        b = (lo + bias) >> w
        require((hi + bias) >> w == b, f"symbolic value may wrap at {w} bits: {x}")
        return low(x - (b << w))

    def iop(self, name, ty, args, mods=()):
        require(not mods, "integer modifiers")
        if all(isinstance(a, int) for a in args):
            return super().iop(name, ty, args, mods)
        w = WIDTH[ty]
        if any(isinstance(a, Ptr) for a in args):
            return self._ptr(name, ty, args)
        require(all(isinstance(a, (int, Lin)) for a in args), f"operands of {name}.{ty}")
        # ring operations agree modulo 2**w on any representative
        # (constants centred in the signed range: the smallest congruent coefficient)
        n = [lift(a) if isinstance(a, Lin) else self.signed(self.wrap(a, w), w) for a in args]
        if name == "add":
            return self._wrap(lift(n[0]) + n[1], w)
        if name == "sub":
            return self._wrap(lift(n[0]) - n[1], w)
        if name == "neg":
            return self._wrap(-lift(n[0]), w)
        if name == "not":
            return self._wrap(-lift(n[0]) - 1, w)
        if name == "mul":
            a, b = (low(v) for v in n)
            require(isinstance(a, int) or isinstance(b, int), "product of two symbolic integers")
            x, k = (b, a) if isinstance(a, int) else (a, b)
            return self._wrap(lift(x).scale(k), w)
        if name == "shl":
            require(isinstance(n[1], int), "symbolic shift amount")
            return self._wrap(lift(n[0]).scale(1 << min(n[1], w)), w)
        x, k = (low(v) for v in n) if len(n) > 1 else (low(n[0]), None)
        if name in ("and", "or", "xor") and isinstance(x, int):
            x, k = k, x
        require(isinstance(k, int), f"{name} of two symbolic integers")
        # the constant as this op reads it: a w-bit mask, or the integer of type ty
        k = self.wrap(k, w) if name in ("and", "or", "xor", "shr") else self.num(self.wrap(k, w), ty)
        if name not in ("and", "or", "xor"):
            x = self._num(x, ty)          # shifts, division, min/max need the exact value
        x = lift(x)
        p = min(pow2_dividing(x), w)
        lowbits = x.const % (1 << p)      # bits below p do not depend on any variable
        lo, hi = x.bounds(self.box)
        in_range = 0 <= lo and hi < 1 << w
        if name == "and":
            if k < 1 << p:
                return lowbits & k
            if in_range and (k | ((1 << p) - 1)) == (1 << w) - 1:
                return low(x - lowbits + (lowbits & k))
        elif name in ("or", "xor") and k < 1 << p and in_range:
            new = lowbits | k if name == "or" else lowbits ^ k
            return low(x - lowbits + new)
        elif name == "shr" and 0 <= k < w and (in_range or ty in SIGNED):
            # logical shift of an in-range pattern, or arithmetic shift of a signed value: floor
            return self._floordiv(x, 1 << k)
        elif name in ("div", "rem") and k > 0 and lo >= 0:
            # non-negative dividend: truncation is floor
            quot = self._floordiv(x, k)
            return quot if name == "div" else low(x - lift(quot).scale(k))
        elif name == "min" or name == "max":
            d = (x - k).bounds(self.box)
            if d[0] >= 0 or d[1] <= 0:
                pick = (d[1] <= 0) == (name == "min")
                return self._wrap(x if pick else k, w)
        raise Refused(f"{name}.{ty} of the symbolic integer {x}")

    def _floordiv(self, x, d):
        """floor(x / d) for an exact affine x: with each coefficient c = h d + l (0 <= l < d),
        floor(x / d) = sum h v + floor((sum l v + const) / d), affine when that last floor is
        one number over the whole box (as for nvcc's magic-multiply division)."""
        x = lift(x)
        h = {v: c // d for v, c in x.terms}
        rest = mk({v: c % d for v, c in x.terms}, x.const)
        lo, hi = bounds(rest, self.box)
        require(lo // d == hi // d, f"floor division by {d} of {x} is not affine over the box")
        return low(mk(h, lo // d))

    def mulhi(self, ty, a, b):
        """mul.hi.u32/s32 with one constant operand: exact when the carry into the high
        word is the same at every point of the box."""
        require(ty in ("u32", "s32"), f"mul.hi.{ty}")
        if isinstance(a, int) and isinstance(b, int):
            return self.wrap((self.num(a, ty) * self.num(b, ty)) >> 32, 32)
        x, k = (a, b) if isinstance(b, int) else (b, a)
        require(isinstance(k, int), "mul.hi of two symbolic integers")
        x, k = self._num(x, ty), self.num(k, ty)
        prod = lift(x).scale(k)
        hi = {v: c >> 32 for v, c in prod.terms}
        rest = mk({v: c & 0xFFFFFFFF for v, c in prod.terms}, prod.const)
        lo_, hi_ = bounds(rest, self.box)
        require(lo_ >> 32 == hi_ >> 32, f"mul.hi.{ty} carry depends on the loop index")
        return self._wrap(mk(hi, lo_ >> 32), 32)

    def _ptr(self, name, ty, args):
        a, b = args
        if name == "add":
            p, d = (a, b) if isinstance(a, Ptr) else (b, a)
            require(not isinstance(d, Ptr), "sum of two pointers")
            d = self._num(d, "s" + str(WIDTH[ty]))
            return Ptr(p.space, p.buf, low(lift(p.off) + d))
        if name == "sub" and isinstance(a, Ptr) and not isinstance(b, Ptr):
            return Ptr(a.space, a.buf, low(lift(a.off) - self._num(b, "s" + str(WIDTH[ty]))))
        raise Refused(f"{name}.{ty} on a pointer")

    def setp(self, cmp, ty, a, b):
        if isinstance(a, int) and isinstance(b, int):
            return super().setp(cmp, ty, a, b)
        require(not any(isinstance(v, Ptr) for v in (a, b)), "pointer comparison")
        lo, hi = (lift(self._num(a, ty)) - self._num(b, ty)).bounds(self.box)
        table = {"eq": (lo == hi == 0, hi < 0 or lo > 0), "ne": (hi < 0 or lo > 0, lo == hi == 0),
                 "lt": (hi < 0, lo >= 0), "le": (hi <= 0, lo > 0), "gt": (lo > 0, hi <= 0),
                 "ge": (lo >= 0, hi < 0)}
        require(cmp in table, f"setp.{cmp}")
        yes, no = table[cmp]
        require(yes or no, f"undecided branch setp.{cmp}.{ty} over {a} and {b}")
        return int(yes)

    def select(self, p, a, b):
        require(p in (0, 1), "selp on an undecided predicate")
        return a if p else b

    def pred(self, name, a, b=None):
        require(all(v in (0, 1, None) for v in (a, b)), "symbolic predicate")
        return super().pred(name, a, b)

    def cvt(self, to, frm, a, mods=()):
        if isinstance(a, int):
            return super().cvt(to, frm, a, mods)
        require(not mods and to in WIDTH and frm in WIDTH and to not in ("f32", "bf16", "f16", "f64")
                and frm not in ("f32", "bf16", "f16", "f64"), f"cvt.{to}.{frm} of a symbolic value")
        return self._wrap(self._num(a, frm), WIDTH[to])

    def fop(self, name, args, mods=(), ty="f32"):
        raise Refused(f"scalar float arithmetic {name}.{ty} (only MMA accumulation is modelled)")


# ------------------------------------------------------------------------------------------
# The machine: one CTA, symbolic CTA coordinates, concrete threads
# ------------------------------------------------------------------------------------------

@dataclass
class Launch:
    block: int
    grid: tuple                  # (gx, gy)
    params: dict                 # PTX param name -> int or Ptr
    sizes: dict                  # buffer -> bytes
    out_elem: int = 4


class Memory:
    scalar_types = ("b32", "f32")

    def __init__(self, kernel, launch, dom):
        self.k, self.launch, self.dom = kernel, launch, dom
        self.base, end = {}, 0
        for name, size in kernel.shared.items():
            align = kernel.shared_align.get(name, 16)
            end = -(-end // align) * align
            self.base[name] = end
            end += size
        require(not kernel.extern_shared, "dynamic shared memory")
        self.smem = end
        self.shared = AsyncShared(launch.block)
        self.tid = 0
        self.stores = []

    def symbols(self):
        return tuple(self.base)

    def symbol(self, name):
        return Ptr("shared", name, 0)

    def special(self, name):
        if name == "%tid.x":
            return self.tid
        if name == "%ctaid.x":
            return Lin.var("bx")
        if name == "%ctaid.y":
            return Lin.var("by")
        if name == "%ntid.x":
            return self.launch.block
        if name in ("%tid.y", "%tid.z", "%ctaid.z"):
            return 0
        raise Refused(f"special register {name}")

    def param_load(self, mem, size):
        require(mem.offset == 0 and mem.base in self.launch.params, f"parameter {mem.base}")
        return self.launch.params[mem.base]

    def cvta(self, op, v):
        require(isinstance(v, Ptr) and v.space == "generic", "cvta of a non-pointer")
        return Ptr("global", v.buf, v.off)

    def shared_addr(self, p, size):
        require(isinstance(p, Ptr) and p.space == "shared", "shared address expected")
        off = low(p.off)
        require(isinstance(off, int), f"shared address depends on a symbol: {off} (ring slot not determined)")
        a = self.base[p.buf] + off
        require(0 <= a and a + size <= self.smem and a % size == 0, "shared access bounds or alignment")
        return a

    def global_elem(self, p, size, elem, space=("global", "generic")):
        require(isinstance(p, Ptr) and p.space in space, f"global address expected, got {p!r}")
        require(p.buf in self.launch.sizes, f"unknown buffer {p.buf}")
        lo, hi = bounds(p.off, self.dom.box)
        require(0 <= lo and hi + size <= self.launch.sizes[p.buf], f"{p.buf} access out of bounds")
        require(pow2_dividing(p.off) >= (size - 1).bit_length() and lift(p.off).const % size == 0,
                f"{p.buf} access misaligned")
        return p.off

    def async_step(self, ins, regs):
        tid = self.tid
        if ins.op[-1] == "commit_group":
            self.shared.commit(tid)
            return
        if ins.op[-1] == "wait_group":
            n, = ins.args
            require(isinstance(n, int) and 0 <= n < 8, "wait_group count")
            self.shared.wait(tid, n)
            return
        require(ins.op == ("cp", "async", "cg", "shared", "global"), f"unsupported {ins}")
        dst, src, size, *rest = ins.args
        require(size == 16 and (not rest or rest == [16]), "cp.async of 16 bytes without zero fill")
        base = regs[dst.base] if dst.base in regs else self.symbol(dst.base)
        require(isinstance(base, Ptr), "cp.async destination is not a shared pointer")
        start = self.shared_addr(Ptr(base.space, base.buf, low(lift(base.off) + dst.offset)), 16)
        p = regs[src.base]
        require(isinstance(p, Ptr), "cp.async source is not a pointer")
        p = Ptr(p.space, p.buf, low(lift(p.off) + src.offset))
        self.global_elem(p, 16, None)
        first = lift(p.off).scale(1)
        halves = [Half(p.buf, low(mk({v: c // 2 for v, c in first.terms}, first.const // 2 + i)))
                  for i in range(8)]
        self.shared.copy(tid, start, halves)

    def barrier(self, site=None):
        self.shared.barrier()

    def load(self, space, ptr, offset, ins):
        raise Refused(f"scalar load {ins} (operands move through cp.async + ldmatrix only)")

    def store(self, space, ptr, offset, value, ins):
        require(space == "global" and isinstance(ptr, Ptr) and ptr.space == "global", f"store {ins}")
        p = Ptr("global", ptr.buf, low(lift(ptr.off) + offset))
        self.global_elem(p, 4, None, space=("global",))
        off = lift(p.off)
        elem = low(mk({v: c // 4 for v, c in off.terms}, off.const // 4))
        require(is_float(value), f"stored value {value!r} is not an accumulator")
        self.stores.append((ptr.buf, elem, value))

    # warp collectives ---------------------------------------------------------------------

    def ldmatrix(self, ins, lanes):
        dst, src = ins.args
        require(ins.op == ("ldmatrix", "sync", "aligned", "m8n8", "x4", "shared", "b16"), f"unsupported {ins}")
        rows = []
        for regs in lanes:
            p = regs[src.base] if src.base in regs else self.symbol(src.base)
            require(isinstance(p, Ptr), "ldmatrix address")
            a = self.shared_addr(Ptr(p.space, p.buf, low(lift(p.off) + src.offset)), 16)
            # a collective read: foreign to every lane's later write until bar.sync
            rows.append([self.shared.read(a + 2 * i, -2) for i in range(8)])
        sem.ldmatrix_x4(lanes, dst, rows)

    def mma(self, ins, lanes):
        def product(rows, columns, acc):
            out = [[None] * 8 for _ in range(16)]
            for m in range(16):
                for n in range(8):
                    c = acc[m][n]
                    require(is_float(c), "MMA accumulator is not a float value")
                    pairs = tuple(zip(rows[m], columns[n]))
                    require(all(isinstance(a, Half) and isinstance(b, Half) for a, b in pairs),
                            "MMA operand is not a loaded bf16 element")
                    out[m][n] = MMA(c, pairs)
            return out
        sem.mma_bf16(ins, lanes, product)


@dataclass
class Thread:
    tid: int
    regs: dict


class Machine:
    LIMIT = 4096

    def __init__(self, kernel, launch, head, box):
        self.k, self.launch, self.head = kernel, launch, head
        self.dom = Dom(box)
        self.mem = Memory(kernel, launch, self.dom)

    def lane(self, t, label, skip_head):
        regs, dom, mem = t.regs, self.dom, self.mem
        for _ in range(self.LIMIT):
            if label == self.head and not skip_head:
                yield ("head", label, 0)
                return
            skip_head = False
            block = self.k.blocks[label]
            for pc, ins in enumerate(block.instrs):
                op = ins.op
                if op[0] == "bra":
                    taken = True
                    if ins.guard:
                        p = regs.get(ins.guard)
                        require(p in (0, 1), f"undecided branch {ins}")
                        taken = bool(p) != ins.negated
                    label = block.succ[0] if taken else block.succ[1]
                    break
                if op == ("ret",):
                    yield ("ret", label, pc)
                    return
                require(not ins.guard, f"predicated instruction {ins}")
                if op[0] == "bar":
                    require(op in (("bar", "sync"), ("barrier", "sync")) and ins.args == (0,), f"{ins}")
                    yield ("bar", label, pc)
                elif op[0] in ("ldmatrix", "mma"):
                    yield ("warp", label, pc)
                elif op[:2] == ("cp", "async"):
                    mem.async_step(ins, regs)
                elif op == ("bfi", "b32"):
                    d, a, b, pos, ln = ins.args
                    a, b = (sem.operand(x, regs, dom, "b32") for x in (a, b))
                    require(all(isinstance(x, int) for x in (a, b, pos, ln)), f"symbolic {ins}")
                    mask = ((1 << ln) - 1) << pos
                    regs[d] = (b & ~mask | (a << pos) & mask) & 0xFFFFFFFF
                elif op[:2] == ("mul", "hi"):
                    d, a, b = ins.args
                    ty = op[2]
                    regs[d] = dom.mulhi(ty, *(sem.operand(x, regs, dom, ty) for x in (a, b)))
                else:
                    sem.execute(lower(ins), regs, dom, mem)
            else:
                label = block.succ[0]
        raise Refused("lane exceeded the block visit limit")

    def run(self, threads, label, skip_head):
        """Run every thread from `label` to the loop head or the return, warps in
        lockstep at each collective. Returns 'head' or 'ret'."""
        lanes = [self.lane(t, label, skip_head) for t in threads]
        while True:
            site = None
            for t, g in zip(threads, lanes):
                self.mem.tid = t.tid
                ev = next(g, None)
                require(ev is not None, "lane ended without an event")
                require(site is None or ev == site, f"divergent collective: {site} vs {ev}")
                site = ev
            kind, label_, pc = site
            if kind in ("head", "ret"):
                return kind
            ins = self.k.blocks[label_].instrs[pc]
            if kind == "bar":
                self.mem.barrier()
                continue
            for w in range(0, len(threads), 32):
                lanes_regs = [t.regs for t in threads[w:w + 32]]
                if ins.op[0] == "ldmatrix":
                    self.mem.ldmatrix(ins, lanes_regs)
                else:
                    self.mem.mma(ins, lanes_regs)


# ------------------------------------------------------------------------------------------
# Liveness at the loop head
# ------------------------------------------------------------------------------------------

def _regs_in(a):
    if isinstance(a, str) and a.startswith("%") and a not in sem.SPECIAL:
        return {a}
    if isinstance(a, ptx.Mem):
        return _regs_in(a.base)
    if isinstance(a, ptx.Vector):
        return {r for r in a.regs if r != "_"}
    return set()


def live_in(kernel, label):
    """Registers read before written on some path from `label` (guarded writes do not kill)."""
    use, defs = {}, {}
    for name, b in kernel.blocks.items():
        u, d = set(), set()
        for ins in b.instrs:
            args = ins.args
            no_def = ins.guard or ins.op[0] in ("st", "cp", "bar", "bra", "ret")
            read = set()
            for i, a in enumerate(args):
                if i == 0 and not no_def and not isinstance(a, ptx.Mem):
                    continue
                read |= _regs_in(a)
            if ins.op[0] == "mma":
                read |= _regs_in(args[0])
            if ins.guard:
                read.add(ins.guard)
            u |= read - d
            if not no_def and args:
                d |= _regs_in(args[0]) if not isinstance(args[0], ptx.Mem) else set()
        use[name], defs[name] = u, d
    live = {n: set() for n in kernel.blocks}
    changed = True
    while changed:
        changed = False
        for n, b in kernel.blocks.items():
            out = set().union(*(live[s] for s in b.succ)) if b.succ else set()
            new = use[n] | (out - defs[n])
            if new != live[n]:
                live[n], changed = new, True
    return live[label]


def loop_head(kernel):
    from . import vc
    heads = vc._cycle_heads(kernel)
    require(len(heads) == 1, f"expected one K loop, found {len(heads)} cycle heads")
    return heads.pop()


# ------------------------------------------------------------------------------------------
# Head states, the proposer's fit and the checker's comparison
# ------------------------------------------------------------------------------------------

@dataclass
class HeadState:
    regs: list            # per tid: {reg: value} over live registers
    groups: list          # per tid: committed groups, each [(addr, Half)]
    open: list            # per tid: copies not yet committed
    completed: list
    pending: frozenset
    readers: dict
    writers: dict


def snapshot(threads, mem, live):
    sh = mem.shared
    return HeadState([{r: t.regs[r] for r in sorted(live) if r in t.regs} for t in threads],
                     [[list(g) for g in gs] for gs in sh.groups], [list(o) for o in sh.open],
                     list(sh.completed), frozenset(sh.pending), dict(sh.readers), dict(sh.writers))


def _fit(a, b, q1, q2):
    """Affine-in-q template through the values at q1 and q2 (untrusted proposal)."""
    if is_float(a) and is_float(b):
        return FLOAT
    if isinstance(a, (int, Lin)) and isinstance(b, (int, Lin)):
        la, lb = lift(a), lift(b)
        require(la.terms == lb.terms, "register coefficients differ between trips")
        d = lb.const - la.const
        require(d % (q2 - q1) == 0, "no integer step between trips")
        s = d // (q2 - q1)
        return low(la - la.const + (la.const - s * q1) + Lin.var("q", s)) if s else a
    if isinstance(a, Ptr) and isinstance(b, Ptr) and (a.space, a.buf) == (b.space, b.buf):
        return Ptr(a.space, a.buf, _fit(a.off, b.off, q1, q2))
    if isinstance(a, Half) and isinstance(b, Half) and a.buf == b.buf:
        return Half(a.buf, _fit(a.idx, b.idx, q1, q2))
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        return tuple(_fit(x, y, q1, q2) for x, y in zip(a, b))
    raise Refused(f"no affine invariant through {a!r} and {b!r}")


def _at(t, q):
    if t is FLOAT:
        return t
    if isinstance(t, (int, Lin)):
        return subst(t, {"q": q})
    if isinstance(t, Ptr):
        return Ptr(t.space, t.buf, _at(t.off, q))
    if isinstance(t, Half):
        return Half(t.buf, _at(t.idx, q))
    if isinstance(t, tuple):
        return tuple(_at(x, q) for x in t)
    raise Refused(f"template {t!r}")


def fit_state(s1, s2, q1, q2):
    require(len(s1.regs) == len(s2.regs), "thread count")
    regs = []
    for a, b in zip(s1.regs, s2.regs):
        require(a.keys() == b.keys(), "live registers differ between trips")
        regs.append({r: _fit(a[r], b[r], q1, q2) for r in a})

    def groups(x, y):
        require(len(x) == len(y), "in-flight group count differs between trips")
        out = []
        for g, h in zip(x, y):
            require([a for a, _ in g] == [a for a, _ in h], "ring slot of a group differs between trips")
            out.append([(a, _fit(v, w, q1, q2)) for (a, v), (_, w) in zip(g, h)])
        return out

    require(s1.pending == s2.pending and s1.readers == s2.readers and s1.writers == s2.writers,
            "shared reservations or ownership differ between trips")
    return HeadState(regs, [groups(x, y) for x, y in zip(s1.groups, s2.groups)],
                     [groups([x], [y])[0] for x, y in zip(s1.open, s2.open)],
                     groups([s1.completed], [s2.completed])[0], s1.pending, s1.readers, s1.writers)


def instantiate(tmpl, q):
    return HeadState([{r: _at(v, q) for r, v in regs.items()} for regs in tmpl.regs],
                     [[[(a, _at(v, q)) for a, v in g] for g in gs] for gs in tmpl.groups],
                     [[(a, _at(v, q)) for a, v in o] for o in tmpl.open],
                     [(a, _at(v, q)) for a, v in tmpl.completed], tmpl.pending,
                     dict(tmpl.readers), dict(tmpl.writers))


def _eq(x, t):
    if t is FLOAT:
        return is_float(x)
    if isinstance(t, (int, Lin)) and isinstance(x, (int, Lin)):
        return low(lift(x) - lift(t)) == 0
    if isinstance(t, Ptr) and isinstance(x, Ptr):
        return (x.space, x.buf) == (t.space, t.buf) and _eq(x.off, t.off)
    if isinstance(t, Half) and isinstance(x, Half):
        return x.buf == t.buf and _eq(x.idx, t.idx)
    if isinstance(t, tuple) and isinstance(x, tuple):
        return len(x) == len(t) and all(_eq(a, b) for a, b in zip(x, t))
    return False


def _owned(actual, tmpl, why):
    for a, owner in actual.items():
        require(a in tmpl and tmpl[a] in (owner, -1, -2), why)


def check_state(actual, tmpl, where):
    """The state reached is the invariant at this point: registers and FIFOs exactly,
    reader/writer ownership within the invariant's (the invariant may only forbid more)."""
    for tid, (got, want) in enumerate(zip(actual.regs, tmpl.regs)):
        for r, v in want.items():
            require(r in got and _eq(got[r], v), f"{where}: thread {tid} {r} = {got.get(r)!r}, invariant {v!r}")

    def same_groups(x, y, what):
        require(len(x) == len(y), f"{where}: {what}: {len(x)} groups in flight, invariant {len(y)}")
        for g, h in zip(x, y):
            require(len(g) == len(h) and all(a == b and _eq(v, w) for (a, v), (b, w) in zip(g, h)),
                    f"{where}: {what}: in-flight copies differ from the invariant")

    for tid in range(len(actual.groups)):
        same_groups(actual.groups[tid], tmpl.groups[tid], f"thread {tid} cp.async FIFO")
        same_groups([actual.open[tid]], [tmpl.open[tid]], f"thread {tid} uncommitted copies")
    same_groups([actual.completed], [tmpl.completed], "retired copies")
    require(actual.pending == tmpl.pending, f"{where}: reserved shared addresses differ from the invariant")
    _owned(actual.readers, tmpl.readers, f"{where}: a shared read since the last barrier is not in the invariant")
    _owned(actual.writers, tmpl.writers, f"{where}: a shared write since the last barrier is not in the invariant")


def load_state(machine, tmpl, threads, floats):
    """Set the machine to the invariant: float registers become `Cut` (the invariant's
    partial sums), published shared data is forgotten (a read of it refuses)."""
    sh = machine.mem.shared
    sh.data = {}
    sh.groups = [[list(g) for g in gs] for gs in tmpl.groups]
    sh.open = [list(o) for o in tmpl.open]
    sh.completed = list(tmpl.completed)
    sh.pending = set(tmpl.pending)
    sh.readers, sh.writers = dict(tmpl.readers), dict(tmpl.writers)
    for t, regs in zip(threads, tmpl.regs):
        t.regs = {r: (Cut(t.tid, r) if v is FLOAT else v) for r, v in regs.items()}
        floats.update((t.tid, r) for r, v in regs.items() if v is FLOAT)


# ------------------------------------------------------------------------------------------
# Claims
# ------------------------------------------------------------------------------------------

def _layers(v):
    out = []
    while isinstance(v, MMA):
        out.append(v.pairs)
        v = v.c
    return v, out[::-1]


@dataclass
class OutMap:
    """Accumulator register -> output element, read off the exit run's stores."""
    out: str
    shape: tuple
    i: dict          # var -> coef, plus "wi"
    j: dict
    tile: tuple      # (BMi, BNj)
    coords: dict     # (tid, reg) -> (wi, wj)


def map_outputs(stores, spec_outs, launch):
    by_cut, maps = {}, {}
    for buf, elem, value in stores:
        leaf, layers = _layers(value)
        require(isinstance(leaf, Cut), f"stored {buf} value is not a loop accumulator")
        require(leaf not in by_cut, f"accumulator {leaf} stored twice")
        by_cut[leaf] = (buf, elem, layers)
    for buf in {b for b, _, _ in stores}:
        require(buf in spec_outs, f"store to {buf}, which is not a spec output")
        rows, cols = spec_outs[buf].shape
        coords, ivars, jvars = {}, None, None
        for cut, (b, elem, _) in by_cut.items():
            if b != buf:
                continue
            e = lift(elem)
            iv = {v: c // cols for v, c in e.terms if c % cols == 0}
            jv = {v: c for v, c in e.terms if c % cols}
            require(ivars in (None, iv) and jvars in (None, jv), f"{buf}: CTA strides differ between lanes")
            ivars, jvars = iv, jv
            coords[(cut.tid, cut.reg)] = divmod(e.const, cols)
        bm = max(w for w, _ in coords.values()) + 1
        bn = max(w for _, w in coords.values()) + 1
        require(sorted(coords.values()) == [(a, b) for a in range(bm) for b in range(bn)],
                f"{buf}: the CTA's stores are not one {bm}x{bn} tile, each element once")
        gx, gy = launch.grid
        require(ivars == ({"by": bm} if gy > 1 else ivars) and set(ivars) <= {"by"}
                and set(jvars) <= {"bx"} and jvars.get("bx", bn) == bn and ivars.get("by", bm) == bm,
                f"{buf}: CTA tile placement is not i = {bm} by + wi, j = {bn} bx + wj")
        require(gy * bm == rows and gx * bn == cols, f"{buf}: the grid does not cover the output exactly")
        maps[buf] = OutMap(buf, (rows, cols), {"by": bm}, {"bx": bn}, (bm, bn), coords)
    require(set(maps) == set(spec_outs), f"outputs written {sorted(maps)}, spec {sorted(spec_outs)}")
    return by_cut, maps


def _fit_slots(instances, what):
    """instances: [((wi, wj), [Lin|int ...])] -> generic slots (Lin over q, by, bx, wi, wj),
    checked exactly against every instance (the fit itself is untrusted)."""
    base = dict(instances)
    require((0, 0) in base, f"{what}: no lane at the tile origin")
    n = len(base[(0, 0)])
    out = []
    for s in range(n):
        o = lift(base[(0, 0)][s])
        di = lift(base[(1, 0)][s]).const - o.const if (1, 0) in base else 0
        dj = lift(base[(0, 1)][s]).const - o.const if (0, 1) in base else 0
        g = o + Lin.var("wi", di) + Lin.var("wj", dj) if (di or dj) else o
        out.append(low(g) if not isinstance(g, Lin) else g)
    for (wi, wj), slots in instances:
        for s, v in enumerate(slots):
            require(low(lift(v) - lift(subst(out[s], {"wi": wi, "wj": wj}))) == 0,
                    f"{what}: lane ({wi}, {wj}) operand {s} is not the tile's affine pattern")
    return out


class Claims:
    """Builds the Lemma programs for the gate. `S`, `rate` and the residue give m = S q + r."""

    def __init__(self, spec, launch_maps, S, rate):
        from lemma import core
        self.core, self.spec, self.S, self.rate = core, spec, S, rate
        self.maps = launch_maps
        self.inputs = {i.name: i.shape for i in spec.inputs}
        self.defs = {d.name: d for d in spec.defs}

    # index expressions -------------------------------------------------------------------
    def ones(self, e, c):
        core = self.core
        if c > 64 or e is None:
            return core.IConst(c) if e is None else core.IBin("+", e, core.IConst(c))
        for _ in range(c):
            e = core.IBin("+", e, core.IConst(1))
        return e

    def m_expr(self, r):
        core = self.core
        sq = core.IBin("*", core.IConst(self.S), core.IVar("q"))
        return core.IBin("+", sq, core.IConst(r)) if r else sq

    def iexpr(self, x, r):
        core = self.core
        x = lift(x)
        parts, c = [], x.const
        for v in ("by", "bx", "wi", "wj"):
            k = x.coef(v)
            require(k >= 0, "negative index coefficient")
            if k:
                parts.append(core.IVar(v) if k == 1 else core.IBin("*", core.IConst(k), core.IVar(v)))
        k = x.coef("q")
        if k:
            if r is not None and k % self.S == 0 and c >= (k // self.S) * r:
                parts.append(core.IBin("*", core.IConst(k // self.S), self.m_expr(r)))
                c -= (k // self.S) * r
            else:
                parts.append(core.IBin("*", core.IConst(k), core.IVar("q")))
        require(c >= 0, "negative index constant")
        e = None
        for p in parts:
            e = p if e is None else core.IBin("+", e, p)
        return self.ones(e, c)

    def read(self, h, box, r):
        """The input element a generic halfword names, as a 2-D read when the flat index
        splits into row and column inside the shape over the whole box."""
        core = self.core
        require(h.buf in self.inputs, f"operand from {h.buf}, which is not a spec input")
        rows, cols = self.inputs[h.buf]
        x = lift(h.idx)
        col = mk({v: c for v, c in x.terms if c % cols or v == "q"}, x.const % cols)
        row_terms = {v: c // cols for v, c in x.terms if not (c % cols or v == "q")}
        row = mk(row_terms, x.const // cols)
        lo, hi = bounds(col, box)
        rlo, rhi = bounds(row, box)
        if 0 <= lo and hi < cols and 0 <= rlo and rhi < rows:
            return core.Read(h.buf, (self.iexpr(row, None), self.iexpr(col, r)))
        flo, fhi = x.bounds(box)
        require(0 <= flo and fhi < rows * cols, f"{h.buf} operand out of bounds")
        f = self.iexpr(x, r)
        return core.Read(h.buf, (core.IBin("//", f, core.IConst(cols)), core.IBin("%", f, core.IConst(cols))))

    # the spec's partial reduction ---------------------------------------------------------
    def inv(self, out, bound):
        core = self.core
        d = self.defs[out]
        require(isinstance(d.body, core.Sum) and len(d.vars) == 2, f"{out}: spec body is not one sum")
        om = self.maps[out]
        env = {d.vars[0]: self.iexpr(Lin.var("by", om.tile[0]) + Lin.var("wi"), None),
               d.vars[1]: self.iexpr(Lin.var("bx", om.tile[1]) + Lin.var("wj"), None)}
        return core.Sum(d.body.var, bound, _subst(d.body.body, env, core), d.body.init)

    def got(self, out, r, layers, box):
        core = self.core
        g = self.inv(out, core.IBin("*", core.IConst(self.rate), self.m_expr(r)))
        for pairs in layers:
            for a, b in pairs:
                g = core.Add(core.Mul(self.read(a, box, r), self.read(b, box, r)), g)
        return g


def _subst(e, env, core):
    def ix(x):
        if isinstance(x, core.IVar):
            return env.get(x.name, x)
        if isinstance(x, core.IBin):
            return core.IBin(x.op, ix(x.a), ix(x.b))
        return x

    if isinstance(e, core.Read):
        return core.Read(e.tensor, tuple(ix(i) for i in e.idx))
    if isinstance(e, (core.Add, core.Mul)):
        return type(e)(_subst(e.a, env, core), _subst(e.b, env, core))
    if isinstance(e, core.Neg):
        return core.Neg(_subst(e.a, env, core))
    if isinstance(e, core.Const):
        return e
    if isinstance(e, core.Reduction):
        inner = {k: v for k, v in env.items() if k != e.var}
        return type(e)(e.var, ix(e.size) if not isinstance(e.size, int) else e.size,
                       _subst(e.body, inner, core), e.init)
    raise Refused(f"spec expression {type(e).__name__}")


# ------------------------------------------------------------------------------------------
# The verifier
# ------------------------------------------------------------------------------------------

@dataclass
class Report:
    kernel: str
    stages: int
    k_tiles: int
    trips: int
    body_runs: int = 0                              # loop-body executions the proof took
    python: list = field(default_factory=list)     # Python-checked facts
    claims: list = field(default_factory=list)     # (name, derived, trivial, reason)
    seconds: float = 0.0

    @property
    def derived(self):
        return sum(1 for _, ok, trivial, _ in self.claims if ok and not trivial)

    @property
    def proved(self):
        return bool(self.claims) and all(ok for _, ok, _, _ in self.claims)


def _gate(job):
    name, spec, vcs = job
    sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
    os.environ["LEMMA_STRICT"] = "1"
    os.environ.setdefault("LEMMA_LLM", "0")
    from . import vc
    from . import prover_patch
    res, a, b = vc._flat(spec, vcs, 600)
    return name, bool(res.ok and res.claim is not None), res.reason[:300]


def verify(kernel, spec, *, stages, k_tiles, block, grid, params, sizes, names, workers=None, bend=True,
           tamper=None):
    """Prove the pipelined kernel equal to `spec` for `k_tiles` K-tiles of 16.

    params: PTX parameter -> int or a buffer name (pointer). names: buffer -> spec tensor."""
    import time
    t0 = time.time()
    S = stages
    head = loop_head(kernel)
    live = live_in(kernel, head)
    pvals = {}
    for p, v in params.items():
        pvals[p] = Ptr("generic", names.get(v, v), 0) if isinstance(v, str) else v
    launch = Launch(block, grid, pvals, {names.get(b, b): n for b, n in sizes.items()})
    gx, gy = grid
    cta_box = {"bx": (0, gx - 1), "by": (0, gy - 1)}
    spec_outs = {d.name: d for d in spec.defs if d.name in spec.outputs}
    rate = None
    for d in spec_outs.values():
        size = d.body.size if hasattr(d.body, "size") else None
        require(isinstance(size, int) and size % k_tiles == 0, f"{d.name}: reduction size is not 16 * K-tiles")
        require(rate in (None, size // k_tiles), "outputs reduce at different rates")
        rate = size // k_tiles
    require(rate == 16, f"one m16n8k16 k-step per stage expected (got {rate} elements per tile)")
    rep = Report(kernel.name, S, k_tiles, 0)

    def fresh(box):
        m = Machine(kernel, launch, head, box)
        return m, [Thread(t, {}) for t in range(block)]

    # 1. prologue: entry to the loop head (k = 0)
    m0, th = fresh(dict(cta_box))
    require(m0.run(th, kernel.entry, False) == "head", "the K loop is never entered")
    require(not m0.mem.stores, "a global store before the K loop")
    entry = snapshot(th, m0.mem, live)
    # 2. proposer (untrusted): concrete trips k = 1 .. 3S - 1, fitted per residue
    samples = {0: entry}
    k, T = 0, None
    while k < 3 * S - 1:
        res = m0.run(th, head, True)
        rep.body_runs += 1
        k += 1
        if res == "ret":
            T = k
            break
        samples[k] = snapshot(th, m0.mem, live)
    require(T is None, f"the loop ran {T} trips; the proposer needs at least {3 * S} (K-tiles >= {4 * S - 1})")
    tmpl = {r: fit_state(samples[r + S], samples[r + 2 * S], 1, 2) for r in range(S)}
    if tamper is not None:          # tests: a lying proposal must be refused by the checks below
        tamper(tmpl)
    # trip count: the loop runs while the predicate holds; the exit run finds it exactly
    T = k_tiles - S + 1
    require(T >= 3 * S, f"K-tiles {k_tiles}: at least {4 * S - 1} for an {S}-stage pipeline")
    rep.trips = T
    # 3. entry is the invariant at q = 0
    check_state(entry, instantiate(tmpl[0], 0), "entry")
    rep.python.append("entry: prologue state (registers, cp.async FIFOs, reservations) is the invariant at k = 0")
    entry_floats = {(tid, r): v for tid, regs in enumerate(entry.regs) for r, v in regs.items() if is_float(v)}
    # 4. one symbolic trip per residue, k = S q + r <= T - 2
    steps = {}
    for r in range(S):
        qmax = (T - 2 - r) // S
        if qmax < 0:
            continue
        box = dict(cta_box, q=(0, qmax))
        m, th = fresh(box)
        floats = set()
        load_state(m, instantiate(tmpl[r], Lin.var("q")), th, floats)
        require(m.run(th, head, True) == "head", f"residue {r}: the trip left the loop")
        rep.body_runs += 1
        require(not m.mem.stores, f"residue {r}: a global store inside the K loop")
        nxt = (r + 1) % S
        after = snapshot(th, m.mem, live)
        check_state(after, instantiate(tmpl[nxt], Lin.var("q") + (1 if nxt == 0 else 0)), f"step r={r}")
        steps[r] = ({(tid, reg): after.regs[tid][reg] for tid, reg in floats}, box)
        rep.python.append(f"step r={r}: k = {S}q+{r}, q in [0, {qmax}]: async-safe trip, state returns to the "
                          f"invariant at k+1 (wait_group retires tile k before every read; no slot is "
                          f"overwritten while reserved or read since the last barrier)")
    require(len(steps) == S, "a residue has no trip")
    # 5. last trip k = T - 1, drain and stores
    r_last, q_last = (T - 1) % S, (T - 1) // S
    m, th = fresh(dict(cta_box))
    floats = set()
    load_state(m, instantiate(tmpl[r_last], q_last), th, floats)
    require(m.run(th, head, True) == "ret", "the last trip did not leave the loop")
    rep.body_runs += 1
    m.mem.shared.finish()
    rep.python.append("exit: last trip + drain retire every cp.async group (no undrained group at ret)")
    by_cut, maps = map_outputs(m.mem.stores, spec_outs, launch)
    require(set(by_cut) == {Cut(t, r) for t, r in floats} and set(entry_floats) == floats,
            "every float register live at the head is one stored accumulator")
    rep.python.append(f"stores: {', '.join(f'{o.out} in {o.tile[0]}x{o.tile[1]} CTA tiles' for o in maps.values())},"
                      " every element exactly once")
    claims = Claims(spec, maps, S, rate)
    core = claims.core
    jobs = []
    for out, om in maps.items():
        bm, bn = om.tile
        vars0, shape0 = ("by", "bx", "wi", "wj"), (gy, gx, bm, bn)
        cuts = [c for c, (b, _, _) in by_cut.items() if b == out]
        # entry: each accumulator starts at +0.0
        for c in cuts:
            require(entry_floats[(c.tid, c.reg)] == FConst(0), f"{out}: accumulator does not start at +0.0")
        jobs.append((f"{out}:entry", [(f"entry_{out}", vars0, shape0, core.Const(0.0),
                                        claims.inv(out, core.IConst(0)))]))
        # steps: generic over the CTA tile, one per residue
        generic = {}
        for r, (after, box) in steps.items():
            inst = []
            for c in cuts:
                leaf, layers = _layers(after[(c.tid, c.reg)])
                require(leaf == c, f"{out}: trip r={r} does not accumulate {c.reg} onto itself")
                require(len(layers) == 1, f"{out}: {len(layers)} MMAs per element per trip (one k16 step expected)")
                inst.append((om.coords[(c.tid, c.reg)], [h for a, b in layers[0] for h in (a, b)]))
            bufs = {tuple(h.buf for h in hs) for _, hs in inst}
            require(len(bufs) == 1, f"{out}: trip r={r} reads different tensors in different lanes")
            slots = _fit_slots([(w, [h.idx for h in hs]) for w, hs in inst], f"{out} trip r={r}")
            names_ = bufs.pop()
            halves = [Half(b, s) for b, s in zip(names_, slots)]
            generic[r] = halves
            Q = (k_tiles - 1 - r) // S + 1
            cbox = dict(cta_box, q=(0, Q - 1), wi=(0, bm - 1), wj=(0, bn - 1))
            layer = [tuple(halves[2 * t:2 * t + 2]) for t in range(16)]
            want = claims.inv(out, claims.ones(core.IBin("*", core.IConst(rate), claims.m_expr(r)), rate))
            jobs.append((f"{out}:step r={r}", [(f"step_{out}_r{r}", ("q",) + vars0, (Q,) + shape0,
                                                   claims.got(out, r, [layer], cbox), want)]))
        # drain: each MMA after the last head is the proved step at its m
        for c in cuts:
            _, _, layers = by_cut[c]
            require(len(layers) == k_tiles - (T - 1), f"{out}: {len(layers)} MMAs after the last head, "
                    f"expected {k_tiles - (T - 1)}")
            wi, wj = om.coords[(c.tid, c.reg)]
            for n, pairs in enumerate(layers):
                mm = T - 1 + n
                want = [_at(h, mm // S) for h in generic[mm % S]]
                want = [Half(h.buf, subst(h.idx, {"wi": wi, "wj": wj})) for h in want]
                got = [h for a, b in pairs for h in (a, b)]
                require(all(_eq(x, y) for x, y in zip(got, want)),
                        f"{out}: drain MMA at k = {mm} is not the proved step at that tile")
        rep.python.append(f"{out}: the last trip and the {S - 1}-stage drain are the proved step at "
                          f"k = {T - 1} .. {k_tiles - 1}")
        # store: the invariant after every tile is the spec
        jobs.append((f"{out}:store", [(f"store_{out}", vars0, shape0,
                                        claims.inv(out, rate * k_tiles),
                                        _subst(spec_outs[out].body, {
                                            spec_outs[out].vars[0]: claims.iexpr(Lin.var("by", bm) + Lin.var("wi"), None),
                                            spec_outs[out].vars[1]: claims.iexpr(Lin.var("bx", bn) + Lin.var("wj"), None)},
                                            core))]))
    if bend:
        ctx = get_context("fork")
        with ProcessPoolExecutor(max_workers=workers or min(len(jobs), os.cpu_count() or 1), mp_context=ctx) as ex:
            results = list(ex.map(_gate, [(n, spec, vcs) for n, vcs in jobs]))
        for (name, vcs), (_, ok, why) in zip(jobs, results):
            _, _, _, got, want = vcs[0]
            rep.claims.append((name, ok, got == want, why))
    rep.seconds = time.time() - t0
    return rep


# ------------------------------------------------------------------------------------------
# The CUDA kernels (compiled by NVRTC) and their specs
# ------------------------------------------------------------------------------------------

PRELUDE = r"""
typedef unsigned short bf16_t;   // bf16 storage: only moved by cp.async / ldmatrix
#define DEV __device__ __forceinline__
DEV unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DEV void cp_async16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(s)), "l"(g)); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
DEV void ldsm_x4(unsigned* r, const void* s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(s))); }
DEV void mma16816(float* d, const unsigned* a, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
enum { BM = 32, BN = 16, BK = 16, THREADS = 64 };
typedef unsigned long long u64;

// A[M, K] and Bt[N, K] row-major bf16 (B column-major); one 16-wide K-tile per stage.
// 64 threads: thread t copies row t/2, half t%2 of the 32x16 A tile; t < 32 the 16x16 B tile.
DEV void copy_a(bf16_t (*s)[BK], const bf16_t* A, int K, int m0, int kt) {
  int t = threadIdx.x;
  cp_async16(&s[t >> 1][(t & 1) * 8], A + (u64)(m0 + (t >> 1)) * K + kt * BK + (t & 1) * 8);
}
DEV void copy_b(bf16_t (*s)[BK], const bf16_t* Bt, int K, int n0, int kt) {
  int t = threadIdx.x;
  if (t < 32) {
#ifdef TRANSPOSED_B
    // reads B as if it were stored [K, N]: tile row = k, column = n
    cp_async16(&s[t >> 1][(t & 1) * 8], Bt + (u64)(kt * BK + (t >> 1)) * K + n0 + (t & 1) * 8);
#else
    cp_async16(&s[t >> 1][(t & 1) * 8], Bt + (u64)(n0 + (t >> 1)) * K + kt * BK + (t & 1) * 8);
#endif
  }
}
// warp w: rows 16w .. 16w+15 of the CTA tile, both 8-column halves of the 16 columns
DEV void frag_a(unsigned* a, bf16_t (*s)[BK]) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  ldsm_x4(a, &s[w * 16 + (lane & 15)][(lane >> 4) * 8]);
}
DEV void frag_b(unsigned* b, bf16_t (*s)[BK]) {
  int lane = threadIdx.x & 31;
  ldsm_x4(b, &s[(lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
}
DEV void mma_tile(float (*acc)[4], const unsigned* a, const unsigned* b) {
  mma16816(acc[0], a, b[0], b[1]);
  mma16816(acc[1], a, b[2], b[3]);
}
DEV void store_tile(float* C, int N, int m0, int n0, float (*acc)[4]) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, u = lane & 3;
  for (int j = 0; j < 2; ++j)
    for (int h = 0; h < 2; ++h) {
      float* c = C + (u64)(m0 + w * 16 + g + 8 * h) * N + n0 + j * 8 + 2 * u;
      c[0] = acc[j][2 * h]; c[1] = acc[j][2 * h + 1];
    }
}
#ifndef WAIT_IN_LOOP
#define WAIT_IN_LOOP(n) cp_wait<n>()
#endif
"""

# Kernel 1: 2-stage double buffer. Prefetch k+1, retire k (wait_group 1), compute k, then a
# barrier before the next trip overwrites slot k % 2.
GEMM2 = r"""
extern "C" __global__ void __launch_bounds__(THREADS) gemm2(float* C, const bf16_t* A, const bf16_t* Bt,
                                                          int N, int K, int KT) {
  __shared__ __align__(128) bf16_t sa[2][BM][BK];
  __shared__ __align__(128) bf16_t sb[2][BN][BK];
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float acc[2][4] = {};
  unsigned a[4], b[4];
  copy_a(sa[0], A, K, m0, 0); copy_b(sb[0], Bt, K, n0, 0); cp_commit();
  #pragma unroll 1
  for (int kt = 0; kt < KT - 1; ++kt) {
    copy_a(sa[(kt + 1) & 1], A, K, m0, kt + 1); copy_b(sb[(kt + 1) & 1], Bt, K, n0, kt + 1); cp_commit();
#ifndef NO_WAIT
    WAIT_IN_LOOP(WAIT_N);
#endif
    __syncthreads();
    frag_a(a, sa[kt & 1]); frag_b(b, sb[kt & 1]); mma_tile(acc, a, b);
#ifndef NO_TAIL_SYNC
    __syncthreads();
#endif
  }
  cp_wait<0>(); __syncthreads();
  frag_a(a, sa[(KT - 1) & 1]); frag_b(b, sb[(KT - 1) & 1]); mma_tile(acc, a, b);
  store_tile(C, N, m0, n0, acc);
}
"""

# Kernel 2: 3-stage ring. Prologue tiles 0, 1; trip k retires k (wait_group 1), barrier,
# prefetches k + 2 into slot (k + 2) % 3 (read at trip k - 1, ordered by this barrier),
# computes slot k % 3; drain computes KT - 2, KT - 1.
GEMM3 = r"""
extern "C" __global__ void __launch_bounds__(THREADS) gemm3(float* C, const bf16_t* A, const bf16_t* Bt,
                                                          int N, int K, int KT) {
  __shared__ __align__(128) bf16_t sa[3][BM][BK];
  __shared__ __align__(128) bf16_t sb[3][BN][BK];
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float acc[2][4] = {};
  unsigned a[4], b[4];
  copy_a(sa[0], A, K, m0, 0); copy_b(sb[0], Bt, K, n0, 0); cp_commit();
  copy_a(sa[1], A, K, m0, 1); copy_b(sb[1], Bt, K, n0, 1); cp_commit();
  #pragma unroll 1
  for (int kt = 0; kt < KT - 2; ++kt) {
    WAIT_IN_LOOP(WAIT_N);
    __syncthreads();
    copy_a(sa[(kt + 2) % 3], A, K, m0, kt + 2); copy_b(sb[(kt + 2) % 3], Bt, K, n0, kt + 2); cp_commit();
    frag_a(a, sa[READ_SLOT]); frag_b(b, sb[READ_SLOT]); mma_tile(acc, a, b);
  }
  cp_wait<1>(); __syncthreads();
  frag_a(a, sa[(KT - 2) % 3]); frag_b(b, sb[(KT - 2) % 3]); mma_tile(acc, a, b);
  cp_wait<0>(); __syncthreads();
  frag_a(a, sa[(KT - 1) % 3]); frag_b(b, sb[(KT - 1) % 3]); mma_tile(acc, a, b);
  store_tile(C, N, m0, n0, acc);
}
"""

# Kernel 3: asymmetric fa-5090-style pipeline. {Q, K} tiles double-buffered, V single-
# buffered: trip k issues V_k (in flight during the first MMA), retires {Q,K}_k with
# wait_group 1, runs S += Q K^T, prefetches {Q,K}_{k+1}, retires V_k with wait_group 1,
# runs O += Q V^T with the Q fragment still in registers, then a barrier before trip k+1
# overwrites the single V buffer.
DUAL = r"""
extern "C" __global__ void __launch_bounds__(THREADS) dual(float* S_out, float* O, const bf16_t* Q,
                                                         const bf16_t* Kt, const bf16_t* V, int N, int K, int KT) {
  __shared__ __align__(128) bf16_t sq[2][BM][BK];
  __shared__ __align__(128) bf16_t sk[2][BN][BK];
  __shared__ __align__(128) bf16_t sv[BN][BK];
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float s[2][4] = {}, o[2][4] = {};
  unsigned a[4], b[4];
  copy_a(sq[0], Q, K, m0, 0); copy_b(sk[0], Kt, K, n0, 0); cp_commit();
  #pragma unroll 1
  for (int kt = 0; kt < KT - 1; ++kt) {
    copy_b(sv, V, K, n0, kt); cp_commit();
    WAIT_IN_LOOP(1); __syncthreads();
    frag_a(a, sq[kt & 1]); frag_b(b, sk[kt & 1]); mma_tile(s, a, b);
    copy_a(sq[(kt + 1) & 1], Q, K, m0, kt + 1); copy_b(sk[(kt + 1) & 1], Kt, K, n0, kt + 1); cp_commit();
    WAIT_IN_LOOP(1); __syncthreads();
    frag_b(b, sv); mma_tile(o, a, b);
#ifndef NO_TAIL_SYNC
    __syncthreads();
#endif
  }
  copy_b(sv, V, K, n0, KT - 1); cp_commit();
  cp_wait<1>(); __syncthreads();
  frag_a(a, sq[(KT - 1) & 1]); frag_b(b, sk[(KT - 1) & 1]); mma_tile(s, a, b);
  cp_wait<0>(); __syncthreads();
  frag_b(b, sv); mma_tile(o, a, b);
  store_tile(S_out, N, m0, n0, s);
  store_tile(O, N, m0, n0, o);
}
"""


@dataclass(frozen=True)
class KernelDef:
    name: str
    body: str
    stages: int
    ptr_params: tuple          # buffer names of the pointer parameters, in order
    outputs: tuple
    inputs: tuple              # (name, "M"|"N") rows of each [rows, K] input
    defines: tuple = ()


KERNELS = {
    "gemm2": KernelDef("gemm2", GEMM2, 2, ("C", "A", "Bt"), ("C",), (("A", "M"), ("Bt", "N")),
                       (("WAIT_N", "1"),)),
    "gemm3": KernelDef("gemm3", GEMM3, 3, ("C", "A", "Bt"), ("C",), (("A", "M"), ("Bt", "N")),
                       (("WAIT_N", "1"), ("READ_SLOT", "kt % 3"))),
    "dual": KernelDef("dual", DUAL, 2, ("S", "O", "Q", "Kt", "V"), ("S", "O"),
                      (("Q", "M"), ("Kt", "N"), ("V", "N"))),
}


def source(kd, defines=()):
    d = dict(kd.defines)
    d.update(defines)
    head = "".join(f"#define {k} {v}\n" for k, v in d.items())
    return head + PRELUDE + kd.body


def compile_ptx(src, arch="compute_120", cache=HERE.parents[1] / "prototypes" / "ptx_cfg" / "k" / "pipeline"):
    """NVRTC PTX for `src` (cached by content hash)."""
    key = hashlib.sha256(f"{arch}\n{src}".encode()).hexdigest()[:16]
    path = cache / f"{key}.ptx"
    if path.exists():
        return path.read_text()
    from cupy_backends.cuda.libs import nvrtc
    prog = nvrtc.createProgram(src, "pipeline.cu", (), ())
    try:
        nvrtc.compileProgram(prog, ["--std=c++17", f"--gpu-architecture={arch}"])
        text = nvrtc.getPTX(prog).decode().rstrip("\0")
    except nvrtc.NVRTCError as exc:
        raise RuntimeError(nvrtc.getProgramLog(prog)) from exc
    finally:
        nvrtc.destroyProgram(prog)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def spec_for(kd, M, N, K, wrong=None):
    """C[i, j] = sum_k X[i, k] Y[j, k] for each output (Y = Bt, Kt or V)."""
    from lemma.core import Def, IVar, Input, Mul, Program, Read, Sum
    i, j, k = IVar("i"), IVar("j"), IVar("k")
    rows = {"M": M, "N": N}
    inputs = [Input(n, (rows[r], K)) for n, r in kd.inputs]
    rhs = {"C": "Bt", "S": "Kt", "O": "V"}
    lhs = kd.inputs[0][0]
    defs = []
    for out in kd.outputs:
        y = Read(rhs[out], (j, k))
        x = Read(lhs, (i, k))
        if wrong == "swap_k":            # sum_k X[i, k] Y[k, j]: B read transposed in the spec
            y = Read(rhs[out], (k, j))
        body = Mul(x, y) if wrong != "square" else Mul(x, Mul(y, y))
        defs.append(Def(out, ("i", "j"), (M, N), Sum("k", K, body)))
    return Program(inputs, defs, list(kd.outputs))


def check(name, *, M=64, N=32, k_tiles=16, arch="compute_120", defines=(), wrong_spec=None, bend=True,
          workers=None, tamper=None):
    """Compile kernel `name` (with mutation `defines`) and verify it at the launch
    grid = (N / 16, M / 32), block 64, K = 16 * k_tiles."""
    kd = KERNELS[name]
    text = compile_ptx(source(kd, defines), arch)
    kernel = ptx.read(text, kd.name)
    K = 16 * k_tiles
    pnames = [p for p, _ in kernel.params]
    params = dict(zip(pnames, (*kd.ptr_params, N, K, k_tiles)))
    rows = {"M": M, "N": N}
    sizes = {o: M * N * 4 for o in kd.outputs}
    sizes.update({n: rows[r] * K * 2 for n, r in kd.inputs})
    spec = spec_for(kd, M, N, K, wrong_spec)
    return verify(kernel, spec, stages=kd.stages, k_tiles=k_tiles, block=64, grid=(N // 16, M // 32),
                  params=params, sizes=sizes, names={}, bend=bend, workers=workers, tamper=tamper)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kernel", choices=sorted(KERNELS), nargs="*")
    ap.add_argument("--k-tiles", type=int, default=16)
    ap.add_argument("--arch", default="compute_120")
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--no-bend", action="store_true")
    args = ap.parse_args()
    for name in args.kernel or sorted(KERNELS):
        try:
            rep = check(name, M=args.M, N=args.N, k_tiles=args.k_tiles, arch=args.arch, bend=not args.no_bend)
        except Refused as e:
            print(f"{name}: REFUSED {e}")
            continue
        for line in rep.python:
            print(f"  python  {line}")
        for cname, ok, trivial, why in rep.claims:
            print(f"  bend    {cname:14s} derived={ok}{' (both sides identical)' if trivial else ''}"
                  f"{'' if ok else '  ' + why}")
        print(f"{name}: {'PROVED' if rep.proved else 'NOT PROVED'}  S={rep.stages} K-tiles={rep.k_tiles} "
              f"trips={rep.trips} body-runs={rep.body_runs} Bend claims derived={rep.derived}/{len(rep.claims)} "
              f"{rep.seconds:.1f}s")
