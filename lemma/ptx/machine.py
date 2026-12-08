"""Run a PTX kernel on the CPU, thread by thread, with the semantics in `sem.py`.

A reader test, not a proof: it shows the literal reading computes what the GPU computes
on small shapes. Every buffer is a NumPy array of its element type (float32, float16,
bfloat16 as uint16 patterns, float64, or an integer type) at its own base address; shared
memory is one float32 array per block. An access moves exactly one element of the
buffer's width, aligned (no access reads another type's bytes); `ld/st.v2`, `.v4` are
their lanes' accesses, the whole vector aligned to its size. Threads of a block run until
each reaches the same `bar.sync` (or all return), then go on together.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from . import ptx
from . import sem

GLOBAL = 1 << 40          # buffer i lives at (i + 1) * GLOBAL
BYTES = {**{t: w // 8 for t, w in sem.WIDTH.items() if t != "pred"}, "b8": 1}
UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


class _Mem:
    def __init__(self, kernel, buffers, shared, ids):
        self.k, self.buffers, self.shared, self.ids = kernel, buffers, shared, ids
        self.names = [p for p, _ in kernel.params]

    def special(self, s):
        return self.ids[s]

    def symbols(self):
        return self.k.shared

    def symbol(self, s):
        return self.shared_base[s]

    def param(self, name):
        i = self.names.index(name)
        v = self.buffers[name]
        if isinstance(v, np.ndarray):
            return (i + 1) * GLOBAL
        return sem.Bits.wrap(int(v), 64)

    def cvta(self, op, a):
        return a

    def _where(self, space, addr):
        if space == "shared":
            for s, base in self.shared_base.items():
                if base <= addr < base + self.k.shared[s]:
                    return self.shared[s], (addr - base)
            raise sem.Refused(f"shared address {addr} outside every array")
        if space != "global":
            raise sem.Refused(space)
        i = addr // GLOBAL - 1
        arr = self.buffers[self.names[i]]
        off = addr - (i + 1) * GLOBAL
        if not 0 <= off < arr.nbytes:
            raise sem.Refused(f"{self.names[i]}: byte {off} out of bounds")
        return arr, off

    scalar_types = tuple(BYTES)

    def _element(self, space, addr, ins):
        """The array, element number and width of a scalar access: its width the array's
        element size, at a multiple of it."""
        ty = ins.op[-1]
        n = BYTES.get(ty)
        arr, off = self._where(space, addr)
        if n != arr.itemsize:
            raise sem.Refused(f"{ty} access of {arr.itemsize}-byte elements (another type's bytes)")
        if off % n:
            raise sem.Refused("misaligned")
        return arr.view(UINT[n]).reshape(-1), off // n, ty, n

    def load(self, space, base, offset, ins):
        words, k, ty, n = self._element(space, base + offset, ins)
        v = int(words[k])
        if ty in sem.SIGNED and n < 8:          # .s8, .s16: sign-extended into the register
            v = sem.Bits.wrap(sem.Bits.signed(v, 8 * n), 64)
        return v

    def store(self, space, base, offset, value, ins):
        words, k, ty, n = self._element(space, base + offset, ins)
        words[k] = value & ((1 << 8 * n) - 1)

    def aligned(self, space, base, offset, nbytes, ins):
        _, off = self._where(space, base + offset)
        if space == "shared":                    # a shared array is only as aligned as declared
            name = next(s for s, b in self.shared_base.items() if b <= base + offset < b + self.k.shared[s])
            if (self.k.shared_align.get(name) or nbytes - 1) % nbytes:      # undeclared: refused
                raise sem.Refused(f"a {nbytes}-byte vector access of shared {name} (misaligned)")
        if off % nbytes:
            raise sem.Refused(f"a {nbytes}-byte vector access at byte {off} (misaligned)")

    def barrier(self, ins):
        raise _Barrier(ins)


class _Barrier(Exception):
    pass


class Concrete(sem.Bits):
    """`sem.Bits` with binary64 as well: a double register holds its 64-bit pattern, and
    its add, sub, mul, div, fma, neg, abs, min and max are NumPy's (or exact, then rounded
    once) round-to-nearest-even binary64 results. Machine-local: the word domain
    (bounded.Words) keeps refusing f64."""

    float_types = (*sem.Bits.float_types, "f64")

    @staticmethod
    def d(v):
        return np.uint64(v & 0xFFFFFFFFFFFFFFFF).view(np.float64)

    @staticmethod
    def dbits(x):
        return int(np.float64(x).view(np.uint64))

    def setp(self, cmp, ty, a, b):
        if ty != "f64":
            return super().setp(cmp, ty, a, b)
        x, y = self.d(a), self.d(b)
        if cmp in sem.UNORDERED:
            if np.isnan(x) or np.isnan(y):
                return 1
            cmp = sem.UNORDERED[cmp]
        return int({"eq": x == y, "ne": x != y, "lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[cmp])

    def cvt(self, to, frm, a, mods=()):
        if "f64" not in (to, frm):
            return super().cvt(to, frm, a, mods)
        mods = tuple(mods)
        if to == frm == "f64" and mods in ((), ("rn",)):
            return a
        if to == frm == "f64" and mods in self._TO_INTEGER:                  # rint, trunc, floor, ceil
            return self.dbits(self._TO_INTEGER[mods](self.d(a)))
        if frm == "f64" and to in sem.WIDTH and to not in (*sem.FLOATS, "pred") and mods in self._TO_INTEGER:
            x = self.d(a)
            if np.isnan(x):
                return 0
            w = sem.WIDTH[to]
            lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if to in sem.SIGNED else (0, (1 << w) - 1)
            return self.wrap(int(min(max(self._TO_INTEGER[mods](x), lo), hi)), w)
        if to == "f64" and frm in ("f32", "f16", "bf16") and not mods:       # exact widening
            x = self.f(a) if frm == "f32" else self.widen(a, frm)
            return self.dbits(np.float64(x))
        if to == "f32" and frm == "f64" and mods == ("rn",):
            with np.errstate(all="ignore"):
                return self.bits(np.float32(self.d(a)))                     # round to nearest even
        if to == "f64" and frm not in sem.FLOATS and mods == ("rn",):
            n = self.num(a, frm)
            if abs(n) > 1 << 53:
                raise sem.Refused(f"cvt.rn.f64.{frm} of {n}, which binary64 does not hold exactly")
            return self.dbits(np.float64(n))
        raise sem.Refused(f"cvt.{'.'.join((*mods, to, frm))} in the concrete runner")

    def fop(self, name, args, mods=(), ty="f32"):
        if ty != "f64":
            return super().fop(name, args, mods, ty)
        if tuple(mods) not in ((), ("rn",)):
            raise sem.Refused(f"{name}.{'.'.join(mods)}.f64 in the concrete runner")
        x = [self.d(a) for a in args]
        with np.errstate(all="ignore"):
            if name == "add": r = x[0] + x[1]
            elif name == "sub": r = x[0] - x[1]
            elif name == "mul": r = x[0] * x[1]
            elif name == "div": r = x[0] / x[1]
            elif name == "neg": r = -x[0]
            elif name == "abs": r = np.abs(x[0])
            elif name == "max": r = np.fmax(x[0], x[1])
            elif name == "min": r = np.fmin(x[0], x[1])
            elif name in ("fma", "mad") and all(np.isfinite(v) for v in x):
                q = Fraction(float(x[0])) * Fraction(float(x[1])) + Fraction(float(x[2]))
                r = np.float64(float(q))                 # one correct rounding of the exact value
            else:
                raise sem.Refused(f"{name}.f64 in the concrete runner")
        return self.dbits(r)


def _thread(kernel, mem):
    regs, label, i = {}, kernel.entry, 0
    dom = Concrete()
    steps = 0
    while True:
        block = kernel.blocks[label]
        jumped = False
        for ins in block.instrs:
            steps += 1
            if steps > 10_000_000:
                raise sem.Refused("too many steps")
            if ins.op[0] == "ret":
                return
            if ins.op[0] == "bra":
                take = True if ins.guard is None else bool(regs[ins.guard]) != ins.negated
                if take:
                    label, jumped = ins.args[0], True
                    break
                continue
            stmt = sem.lower(ins)
            if stmt.value.op == sem.Op.BARRIER:
                yield ins.text
                continue
            sem.execute(stmt, regs, dom, mem)
        if not jumped:
            nxt = [s for s in block.succ]
            label = nxt[-1] if block.instrs and block.instrs[-1].op[0] == "bra" else nxt[0]


def launch(kernel: ptx.Kernel, grid, block, buffers: dict):
    """buffers: parameter name -> float32 array (or an int for an integer parameter)."""
    kernel.check_block(block)
    grid = tuple(grid) + (1,) * (3 - len(grid))
    block = tuple(block) + (1,) * (3 - len(block))
    for bz in range(grid[2]):
        for by in range(grid[1]):
            for bx in range(grid[0]):
                shared = {s: np.zeros(n // 4, np.float32) for s, n in kernel.shared.items()}
                threads = []
                for tz in range(block[2]):
                    for ty in range(block[1]):
                        for tx in range(block[0]):
                            ids = {"%tid.x": tx, "%tid.y": ty, "%tid.z": tz, "%ntid.x": block[0], "%ntid.y": block[1],
                                   "%ntid.z": block[2], "%ctaid.x": bx, "%ctaid.y": by, "%ctaid.z": bz,
                                   "%nctaid.x": grid[0], "%nctaid.y": grid[1], "%nctaid.z": grid[2]}
                            m = _Mem(kernel, buffers, shared, ids)
                            m.shared_base = {s: (1 << 20) * (j + 1) for j, s in enumerate(kernel.shared)}
                            threads.append(_thread(kernel, m))
                live = threads
                while live:
                    at, nxt = set(), []
                    for t in live:
                        try:
                            at.add(next(t))
                            nxt.append(t)
                        except StopIteration:
                            at.add("returned")
                    if len(at) > 1:
                        raise sem.Refused(f"threads of a block disagree at a barrier: {sorted(at)}")
                    live = nxt
