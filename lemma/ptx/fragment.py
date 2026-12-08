"""Run a stretch of a real kernel's PTX for one lane: integers concrete, floats over the reals.

A *fragment claim* starts at a chosen instruction with stated entry registers (the
hypotheses: what the PTX before the fragment computed) and stops at a chosen instruction.
Integers are bit patterns computed with `uop.Bits`, PTX's exact integer semantics;
every branch on them is decided. Floats are Lemma expressions over the reals, as in
`symbolic.Terms`; a branch on a float comparison must be a short diamond and joins as a
real selection (`symbolic.diamond`). Shared memory is a map of concrete byte addresses:
a load of an address nothing defines refuses. Everything else refuses: global memory,
parameters, warp collectives, barriers before the stop, a lane that does not stop.

What the result means is only: from these registers and this memory, the lane leaves
this memory. The hypotheses are not checked against the code before the fragment.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lemma.core import Const

from . import ints
from . import sem
from . import symbolic
from .ints import Unknown, const
from .symbolic import F, FP, I
from .uop import Bits, FLOATS, WIDTH


class Lane(symbolic.Terms):
    """Integers: `I(const(bits), width)`, a concrete bit pattern, through `Bits`. Floats: as
    `symbolic.Terms` reads them (reals). An integer becomes a real only as a constant the
    format holds exactly (`cvt.rn`) or as a float's own constant bits."""

    def __init__(self):
        super().__init__(ints.Ranges({}))
        self.bits = Bits()

    @staticmethod
    def word(x):
        c = x.p.const() if isinstance(x, I) else None
        if c is None or not 0 <= c < 1 << x.w:
            raise Unknown(f"an integer that is not a concrete bit pattern: {x}")
        return c

    def iconst(self, v, w):
        return I(const(Bits.wrap(v, w)), w)

    def iop(self, name, ty, args, mods=()):
        if not all(isinstance(a, I) for a in args):
            raise Unknown(f"{name}.{ty} on a float or predicate")
        w = WIDTH[ty]
        return I(const(self.bits.iop(name, ty, [self.word(a) for a in args], mods)), w)

    def setp(self, cmp, ty, a, b):
        if ty in FLOATS:
            return super().setp(cmp, ty, a, b)
        if not all(isinstance(x, I) for x in (a, b)):
            raise Unknown(f"setp.{cmp}.{ty} of a value that is not a concrete integer")
        return I(const(self.bits.setp(cmp, ty, self.word(a), self.word(b))), 1)

    def pred(self, name, *a):
        if all(isinstance(x, I) for x in a):
            return I(const(self.bits.pred(name, *(self.word(x) for x in a))), 1)
        if all(isinstance(x, FP) for x in a):
            return super().pred(name, *a)
        raise Unknown(f"{name}.pred of an integer and a float predicate")

    def select(self, p, a, b):
        if isinstance(p, I):
            return a if self.word(p) else b
        if isinstance(p, FP):
            return super().select(p, a, b)
        raise Unknown("selp on an unknown predicate")

    def cvt(self, to, frm, a, mods=()):
        if to not in FLOATS and frm not in FLOATS:
            return I(const(self.bits.cvt(to, frm, self.word(a), mods)), WIDTH[to])
        if to in FLOATS and frm not in FLOATS:
            if tuple(mods) != ("rn",):
                raise Unknown(f"cvt.{'.'.join((*mods, to, frm))}")
            n = self.bits.num(self.word(a), frm)
            if abs(n) > {"f32": 1 << 24, "f64": 1 << 53, "f16": 1 << 11, "bf16": 1 << 8}[to]:
                raise Unknown(f"cvt.rn.{to}.{frm} of {n}, which {to} does not hold exactly")
            return F(Const(float(n)))
        return super().cvt(to, frm, a, mods)


@dataclass
class SharedMap:
    """One lane's view of shared memory: byte address -> value (F or 32-bit I)."""
    cells: dict
    special_regs: dict = field(default_factory=dict)
    loads: list = field(default_factory=list)      # byte addresses read
    stores: list = field(default_factory=list)     # (byte address, value) in program order
    blocks: list = field(default_factory=list)     # the blocks the lane ran, in order

    def __post_init__(self):
        self.dom = Lane()

    def special(self, s):
        if s not in self.special_regs:
            raise Unknown(f"{s} is not part of the fragment's hypotheses")
        return self.special_regs[s]

    def symbols(self):
        return {}

    def symbol(self, s):
        raise Unknown(f"symbol {s} in a fragment")

    def param(self, name):
        raise Unknown("parameters are outside a fragment")

    def param_load(self, addr, nbytes):
        raise Unknown("parameters are outside a fragment")

    def cvta(self, op, a):
        raise Unknown("global memory is outside a fragment")

    def _addr(self, base, offset):
        a = Lane.word(base) + offset
        if a % 4:
            raise Unknown(f"shared address {a} is not 4-byte aligned")
        return a

    def load(self, space, base, offset, ins):
        if space != "shared" or ins.op[-1] not in ("b32", "f32", "u32", "s32"):
            raise Unknown(f"only 32-bit shared loads in a fragment: {ins}")
        a = self._addr(base, offset)
        if a not in self.cells:
            raise Unknown(f"shared byte {a} holds nothing the hypotheses state")
        self.loads.append(a)
        return self.cells[a]

    def store(self, space, base, offset, value, ins):
        if space != "shared" or ins.op[-1] not in ("b32", "f32", "u32", "s32"):
            raise Unknown(f"only 32-bit shared stores in a fragment: {ins}")
        if not isinstance(value, (F, I)) or (isinstance(value, I) and value.w != 32):
            raise Unknown(f"a store of {value} in a fragment")
        a = self._addr(base, offset)
        self.cells[a] = value
        self.stores.append((a, value))

    def barrier(self, ins):
        raise Unknown(f"a CTA barrier inside a fragment: {ins}")


def locate(kernel, opcode):
    """The one (block, index) of an instruction spelled `opcode`; refuses if not unique."""
    sites = [(label, k) for label, b in kernel.blocks.items() for k, x in enumerate(b.instrs)
             if ".".join(x.op) == opcode]
    if len(sites) != 1:
        raise Unknown(f"{opcode} occurs {len(sites)} times, not once")
    return sites[0]


def run(kernel, start, regs, mem, stop, limit=100_000):
    """Execute from `start` = (block, index) until an instruction for which `stop(ins)` holds;
    returns its (block, index). `regs` is updated in place."""
    label, pc = start
    dom = mem.dom
    for _ in range(limit):
        block = kernel.blocks[label]
        mem.blocks.append(label)
        nxt = None
        while pc < len(block.instrs):
            ins = block.instrs[pc]
            if stop(ins):
                return label, pc
            if ins.op[0] in ("ret", "exit"):
                raise Unknown("the lane returned inside the fragment")
            if ins.op[0] == "bra":
                if ins.guard is None:
                    nxt = ins.args[0]
                    break
                p = regs.get(ins.guard)
                if isinstance(p, FP):
                    nxt = symbolic.diamond(kernel, block, ins, p, regs, dom, mem)
                    break
                if not isinstance(p, I) or p.w != 1:
                    raise Unknown(f"a branch on {ins.guard}, which holds no decided predicate")
                nxt = ins.args[0] if bool(Lane.word(p)) != ins.negated else block.succ[1]
                break
            sem.step(ins, regs, dom, mem)
            pc += 1
        if nxt is None:
            if len(block.succ) != 1:
                raise Unknown(f"block {label} ends without a single successor")
            nxt = block.succ[0]
        label, pc = nxt, 0
    raise Unknown("the fragment did not reach its stop")
