"""Run one warp of a real kernel's PTX: 32 lanes in lockstep, integers concrete, floats over the reals.

Each lane is a `fragment.Lane`: integers are exact bit patterns (`uop.Bits`), every branch on
them is decided; floats are Lemma expressions over the reals (`symbolic.Terms`), and a branch
on a float comparison must be a short diamond that joins as a real selection
(`symbolic.diamond`). On top of that, the lanes meet at the warp collectives:

  * `shfl.sync.{bfly,down,up,idx}.b32` (`Op.SHFL`, with or without the `|p` destination),
  * `vote.sync.ballot.b32` and `vote.sync.{all,any,uni}.pred` (`Op.VOTE`),
  * `bar.warp.sync` (`Op.WARP_SYNC`).

A *rendezvous* is the only place lanes exchange values: every lane runs on its own until its
next collective, `ret`, or the stop; then all 32 lanes must stand at the same instruction
(block, index), and its member mask must be 0xffffffff in every lane. Anything else (a lane
that returned while others wait, lanes at two different shuffles, a partial mask) refuses:
the executor models a whole converged warp only. The PTX-ISA semantics of the exchange are
`sem.shfl_sync` and `sem.vote_ballot`.

What a shuffle moves. A 32-bit register holds an `F` (a real), a concrete 32-bit `I`, or a
`Half`: `mov.b64 {lo, hi}, %rd` of a 64-bit real splits it into `Half(v, 0)` and `Half(v, 1)`,
which no arithmetic, comparison or store reads (they are neither `F` nor `I`). A shuffle moves
a `Half` intact. `mov.b64 %rd, {lo, hi}` joins two halves back only when `lo` is `Half(v, 0)`
and `hi` is `Half(v, 1)` of the very same `v`: halves in the wrong order, or halves of two
different values (two lanes' values after mismatched shuffles), refuse. Concrete integers split
and join exactly. This is how Scacchi's f64 warp total crosses the warp.

Memory.
  * Global: the kernel's pointer parameters are buffers at distinct concrete addresses. A load
    of a real input buffer at element k is `Read(buf, k)`; of an integer input, its concrete
    value. Every access must be aligned, in bounds and exactly one element wide. A buffer is
    an input (only read) or an output (only written); each output element is stored by at
    most one lane. The stores are collected for the claims.
  * Shared: concrete byte addresses (static `.shared` symbols, or addresses given as entry
    hypotheses). The run is split into *epochs* by `bar.warp.sync`. Inside an epoch a byte
    written by one lane is touched by no other lane: two writers, or a reader and a writer
    from two lanes, refuse as a race, whichever order the lanes are simulated in. A load of a
    byte nothing defines refuses.

What a run means: from these entry registers and memory, the warp leaves these stores. The
stores are checked by `prove`: every claim `stored value = spec value` is derived by Bend
through `vc._flat` (LEMMA_STRICT=1), integer outputs are compared exactly.

Trusted beyond Bend: `canonical_max`. Bend has no associativity or commutativity law for
`max`, so the butterfly's tree `max(max(a, c), max(b, d))` is rewritten into the chain
`max(max(max(a, b), c), d)` of the same leaves before the claim goes to Bend (max over the
reals is associative, commutative and idempotent; see the function). Bend then derives the
chain against the spec's `Max` reduction itself. `Add`/`Mul` trees go to Bend as they are.
"""
from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

os.environ.setdefault("LEMMA_LLM", "0")

from lemma import core
from lemma.core import Const, IConst, Input, Max, Program, Read

from . import fragment
from . import sem
from . import symbolic
from . import vc
from .fragment import Lane
from .ints import Unknown, const
from .lower_ptx import lower
from .ptx import Instr, Pair, Vector
from .symbolic import F, FP, I, MAX_VAR
from .uop import Op, Refused, WIDTH

FULL = 0xFFFFFFFF
LANES = 32
COLLECTIVES = (Op.SHFL, Op.VOTE, Op.WARP_SYNC)
_NO_WARP = (Op.LDMATRIX, Op.MMA, Op.BARRIER, Op.ASYNC_COPY, Op.ASYNC_COMMIT, Op.ASYNC_WAIT)


class WarpRefused(Refused):
    """A warp-level refusal: divergence, a partial mask, a race, a half mismatch."""


class UndefinedShared(WarpRefused):
    """A lane read shared bytes nothing defines. Raised only after every other lane has run
    to the same rendezvous, so that a race on those bytes is reported as the race whatever
    order the lanes are simulated in."""


@dataclass(frozen=True)
class Half:
    """One 32-bit half of a 64-bit real: `part` 0 is the low word, 1 the high word. Neither an
    `F` nor an `I`: only a shuffle, a plain `mov` and the joining `mov.b64` read it."""
    val: object
    part: int


def _width(kernel, reg):
    ty = kernel.reg_types.get(reg)
    if ty is None or ty not in WIDTH:
        raise WarpRefused(f"register {reg} has no declared width")
    return WIDTH[ty]


class WarpLane(Lane):
    """`fragment.Lane` plus the vector moves that split and join 64-bit values."""

    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def vector_mov(self, ins, regs):
        if ins.op[0] != "mov" or len(ins.args) != 2:
            raise WarpRefused(f"vector move {ins}")
        dst, src = ins.args
        if isinstance(dst, Vector) and isinstance(src, str):          # split
            w = _width(self.kernel, src)
            parts = [r for r in dst.regs]
            if src not in regs:
                raise WarpRefused(f"{src} read before it is written")
            v = regs[src]
            n = len(parts)
            if w % n or any(r != "_" and _width(self.kernel, r) != w // n for r in parts):
                raise WarpRefused(f"a split whose parts are not {w}/{n} bits: {ins}")
            if isinstance(v, I) and v.w == w:
                word = Lane.word(v)
                out = [I(const((word >> (k * w // n)) & ((1 << (w // n)) - 1)), w // n) for k in range(n)]
            elif isinstance(v, F) and w == 64 and n == 2:
                out = [Half(v, 0), Half(v, 1)]
            else:
                raise WarpRefused(f"a split of {type(v).__name__} into {n} parts: {ins}")
            for r, x in zip(parts, out):
                if r != "_":
                    regs[r] = x
            return
        if isinstance(dst, str) and isinstance(src, Vector):          # join
            w = _width(self.kernel, dst)
            n = len(src.regs)
            if w % n or any(_width(self.kernel, r) != w // n for r in src.regs):
                raise WarpRefused(f"a join whose parts are not {w}/{n} bits: {ins}")
            for r in src.regs:
                if r not in regs:
                    raise WarpRefused(f"{r} read before it is written")
            vals = [regs[r] for r in src.regs]
            if all(isinstance(x, I) and x.w == w // n for x in vals):
                word = sum(Lane.word(x) << (k * w // n) for k, x in enumerate(vals))
                regs[dst] = I(const(word), w)
                return
            if n == 2 and all(isinstance(x, Half) for x in vals):
                lo, hi = vals
                if (lo.part, hi.part) != (0, 1):
                    raise WarpRefused(f"64-bit halves joined in the wrong order ({{part {lo.part}, part {hi.part}}}): {ins}")
                if lo.val != hi.val:
                    raise WarpRefused(f"64-bit halves of two different values joined: {ins}")
                regs[dst] = lo.val
                return
            raise WarpRefused(f"a join of {[type(x).__name__ for x in vals]}: {ins}")
        raise WarpRefused(f"vector move {ins}")


# --- memory -------------------------------------------------------------------------------------

@dataclass
class Buf:
    """A global buffer behind one pointer parameter. `kind` "real": its elements are the reals
    `Read(name, idx)` (an input) or claims (an output). `kind` "int": concrete integers,
    `data` for an input (bit patterns, one per element, flat), compared exactly as an output."""
    name: str
    shape: tuple
    elem: int                   # bytes per element: 1, 2, 4 or 8
    kind: str = "real"
    out: bool = False
    data: tuple | None = None

    @property
    def size(self):
        return int(np.prod(self.shape))


class WarpMemory:
    """Global buffers, shared memory with per-epoch race checks, and the collected stores."""

    scalar_types = ("b8", "u8", "s8", "b16", "u16", "s16", "b32", "u32", "s32", "f32",
                    "b64", "u64", "s64", "f64")

    def __init__(self, kernel, args, shared=None, special=None):
        self.kernel = kernel
        if args is None:            # a fragment: every parameter access refuses
            args = [None] * len(kernel.params)
        elif len(args) != len(kernel.params):
            raise WarpRefused(f"{kernel.name} takes {len(kernel.params)} parameters, given {len(args)}")
        self.params, self.bufs = {}, {}
        for k, ((pname, ty), a) in enumerate(zip(kernel.params, args)):
            if isinstance(a, Buf):
                if ty not in ("u64", "b64", "s64"):
                    raise WarpRefused(f"buffer {a.name} for the {ty} parameter {pname}")
                ok = a.kind in ("real", "int") and a.elem in (1, 2, 4, 8)
                if a.kind == "real":
                    ok &= a.data is None and a.elem in (2, 4, 8)
                else:
                    ok &= (a.data is None) if a.out else (a.data is not None and len(a.data) == a.size)
                if not ok:
                    raise WarpRefused(f"buffer {a.name} is not a well-formed input or output")
                base = (k + 1) << 32
                self.params[pname] = I(const(base), 64)
                self.bufs[base] = a
            elif a is None:
                self.params[pname] = None
            elif isinstance(a, int):
                self.params[pname] = I(const(a & ((1 << WIDTH[ty]) - 1)), WIDTH[ty]) if ty in WIDTH else None
            else:
                raise WarpRefused(f"argument {a!r} for {pname}")
        # static shared symbols, from address 0 in declaration order, each at its alignment
        self.shared_base, addr = {}, 0
        for sym, n in kernel.shared.items():
            align = kernel.shared_align.get(sym, 4)
            addr = (addr + align - 1) // align * align
            self.shared_base[sym] = addr
            addr += n
        self.special_regs = special or {}
        self.cells = dict(shared or {})              # byte address -> (bytes, value)
        self.writer, self.readers = {}, defaultdict(set)   # this epoch: byte -> lane, byte -> lanes
        self.shared_written = {}                      # address -> (lane, bytes) over the whole run
        self.stores = {}                              # (buffer, flat index) -> (lane, value)
        self.epochs = 1

    # global ------------------------------------------------------------------------------
    def _locate(self, base, offset, nbytes, ins):
        a = Lane.word(base) + offset
        for b, buf in self.bufs.items():
            if b <= a < b + buf.size * buf.elem:
                k, rem = divmod(a - b, buf.elem)
                if rem or nbytes != buf.elem:
                    raise WarpRefused(f"a {nbytes}-byte access at byte {a - b} of {buf.name} "
                                      f"({buf.elem}-byte elements): {ins}")
                return buf, k
        raise WarpRefused(f"global address {a:#x} is in no buffer: {ins}")

    def _idx(self, buf, k):
        return tuple(IConst(int(i)) for i in np.unravel_index(k, buf.shape))

    def global_load(self, lane, base, offset, ins):
        nbytes = _bytes(ins)
        buf, k = self._locate(base, offset, nbytes, ins)
        if buf.out:
            raise WarpRefused(f"a load from the output buffer {buf.name}: {ins}")
        if buf.kind == "real":
            return F(Read(buf.name, self._idx(buf, k)))
        dst = ins.args[0]
        w = _width(self.kernel, dst)
        v = buf.data[k] & ((1 << 8 * nbytes) - 1)
        if ins.op[-1].startswith("s") and v >> (8 * nbytes - 1):
            v -= 1 << 8 * nbytes                     # a signed load sign-extends
        return I(const(v & ((1 << w) - 1)), w)

    def global_store(self, lane, base, offset, value, ins):
        nbytes = _bytes(ins)
        buf, k = self._locate(base, offset, nbytes, ins)
        if not buf.out:
            raise WarpRefused(f"a store to the input buffer {buf.name}: {ins}")
        if buf.kind == "real":
            if isinstance(value, I):
                value = Lane().as_float(value, {4: "f32", 8: "f64"}.get(nbytes, "?"))
            if not isinstance(value, F):
                raise WarpRefused(f"a store of {type(value).__name__} to the real buffer {buf.name}: {ins}")
        elif not (isinstance(value, I) and value.w >= 8 * nbytes):
            raise WarpRefused(f"a store of {type(value).__name__} to the integer buffer {buf.name}: {ins}")
        else:
            value = Lane.word(value) & ((1 << 8 * nbytes) - 1)
        key = (buf.name, k)
        if key in self.stores and self.stores[key][0] != lane:
            raise WarpRefused(f"{buf.name}[{k}] is stored by lanes {self.stores[key][0]} and {lane}")
        self.stores[key] = (lane, value)

    # shared ------------------------------------------------------------------------------
    def _touch(self, lane, a, n, write, ins):
        for b in range(a, a + n):
            w = self.writer.get(b)
            if w is not None and w != lane:
                raise WarpRefused(f"shared race: byte {b} written by lane {w} and "
                                  f"{'written' if write else 'read'} by lane {lane} with no bar.warp.sync between: {ins}")
            if write:
                others = self.readers.get(b, set()) - {lane}
                if others:
                    raise WarpRefused(f"shared race: byte {b} read by lanes {sorted(others)} and written by "
                                      f"lane {lane} with no bar.warp.sync between: {ins}")
                self.writer[b] = lane
            else:
                self.readers[b].add(lane)

    def shared_load(self, lane, base, offset, ins):
        a, n = Lane.word(base) + offset, _bytes(ins)
        if a % n:
            raise WarpRefused(f"shared address {a} is not {n}-byte aligned: {ins}")
        self._touch(lane, a, n, False, ins)
        cell = self.cells.get(a)
        if cell is None or cell[0] != n:
            raise UndefinedShared(f"lane {lane}: shared bytes {a}..{a + n - 1} hold nothing known: {ins}")
        v = cell[1]
        if isinstance(v, I) and not ins.op[-1].startswith("f"):
            w = _width(self.kernel, ins.args[0])
            v = I(const(Lane.word(v) & ((1 << w) - 1)), w) if v.w != w else v
        return v

    def shared_store(self, lane, base, offset, value, ins):
        a, n = Lane.word(base) + offset, _bytes(ins)
        if a % n:
            raise WarpRefused(f"shared address {a} is not {n}-byte aligned: {ins}")
        if isinstance(value, I):
            value = I(const(Lane.word(value) & ((1 << 8 * n) - 1)), 8 * n)
        elif not isinstance(value, F):
            raise WarpRefused(f"a shared store of {type(value).__name__}: {ins}")
        self._touch(lane, a, n, True, ins)
        for b in [b for b, (m, _) in self.cells.items() if b < a + n and a < b + m and (b, m) != (a, n)]:
            del self.cells[b]                       # partly overwritten: nothing known there now
        self.cells[a] = (n, value)
        self.shared_written[a] = (lane, n)

    def close_epoch(self):
        self.writer, self.readers = {}, defaultdict(set)
        self.epochs += 1


def _bytes(ins):
    ty = ins.op[-1]
    return 1 if ty in ("b8", "u8", "s8") else WIDTH[ty] // 8


class LaneMemory:
    """What `sem.step` sees for one lane: the warp's memory, through this lane."""

    def __init__(self, warp_mem, lane):
        self.m, self.lane = warp_mem, lane
        self.scalar_types = warp_mem.scalar_types

    def special(self, s):
        if s in self.m.special_regs:
            v = self.m.special_regs[s]
            return v(self.lane) if callable(v) else v
        table = {"%tid.x": self.lane, "%tid.y": 0, "%tid.z": 0, "%ntid.x": LANES, "%ntid.y": 1, "%ntid.z": 1,
                 "%ctaid.x": 0, "%ctaid.y": 0, "%ctaid.z": 0, "%nctaid.x": 1, "%nctaid.y": 1, "%nctaid.z": 1}
        if s not in table:
            raise WarpRefused(f"special register {s}")
        return I(const(table[s]), 32)

    def symbols(self):
        return self.m.shared_base

    def symbol(self, s):
        if s not in self.m.shared_base:
            raise WarpRefused(f"symbol {s}")
        return I(const(self.m.shared_base[s]), 32)

    def param(self, name):
        raise WarpRefused("parameter access without its width")

    def param_load(self, addr, nbytes):
        if addr.offset or addr.base not in self.m.params or self.m.params[addr.base] is None:
            raise WarpRefused(f"parameter {addr.base}+{addr.offset}")
        v = self.m.params[addr.base]
        if v.w != 8 * nbytes:
            raise WarpRefused(f"a {nbytes}-byte load of the {v.w}-bit parameter {addr.base}")
        return v

    def cvta(self, op, a):
        if not isinstance(a, I) or a.w != 64:
            raise WarpRefused("cvta of a value that is not a concrete 64-bit address")
        return a

    def load(self, space, base, offset, ins):
        if space == "global":
            return self.m.global_load(self.lane, base, offset, ins)
        if space == "shared":
            return self.m.shared_load(self.lane, base, offset, ins)
        raise WarpRefused(f"{space} load: {ins}")

    def store(self, space, base, offset, value, ins):
        if space == "global":
            return self.m.global_store(self.lane, base, offset, value, ins)
        if space == "shared":
            return self.m.shared_store(self.lane, base, offset, value, ins)
        raise WarpRefused(f"{space} store: {ins}")

    def barrier(self, ins):
        raise WarpRefused(f"a CTA barrier in the one-warp executor: {ins}")


# --- the lockstep executor ------------------------------------------------------------------------

@dataclass
class LaneState:
    lane: int
    label: str
    pc: int
    regs: dict
    done: bool = False
    at: tuple | None = None          # (label, pc) of the collective it waits at
    steps: int = 0


@dataclass
class WarpRun:
    lanes: list
    mem: WarpMemory
    counts: Counter = field(default_factory=Counter)
    stopped: tuple | None = None     # the site of the last bar.warp.sync when stopped by max_syncs


class Warp:
    def __init__(self, kernel, args=(), shared=None, special=None, limit=200_000):
        self.kernel = kernel
        self.mem = WarpMemory(kernel, None if args is None else list(args), shared, special)
        self.dom = WarpLane(kernel)
        self.limit = limit

    # one lane, up to its next collective ----------------------------------------------------
    def _advance(self, s, lmem):
        k, dom = self.kernel, self.dom
        while True:
            block = k.blocks[s.label]
            if s.pc >= len(block.instrs):
                if len(block.succ) != 1:
                    raise WarpRefused(f"block {s.label} ends without a single successor")
                s.label, s.pc = block.succ[0], 0
                continue
            s.steps += 1
            if s.steps > self.limit:
                raise WarpRefused(f"lane {s.lane} ran {self.limit} instructions without finishing")
            ins = block.instrs[s.pc]
            if ins.op[0] in ("ret", "exit"):
                s.done = True
                return
            if ins.op[0] == "bra":
                if ins.guard is None:
                    nxt = ins.args[0]
                else:
                    p = s.regs.get(ins.guard)
                    if isinstance(p, FP):
                        nxt = symbolic.diamond(k, block, ins, p, s.regs, dom, lmem)
                    elif isinstance(p, I) and p.w == 1:
                        nxt = ins.args[0] if bool(Lane.word(p)) != ins.negated else block.succ[1]
                    else:
                        raise WarpRefused(f"lane {s.lane}: a branch on {ins.guard}, which holds no decided predicate")
                s.label, s.pc = nxt, 0
                continue
            if ins.guard is not None:
                p = s.regs.get(ins.guard)
                if not (isinstance(p, I) and p.w == 1):
                    raise WarpRefused(f"lane {s.lane}: {ins} guarded by a predicate that is not decided")
                if bool(Lane.word(p)) == ins.negated:
                    s.pc += 1
                    continue
                ins = Instr(ins.op, ins.args, None, False, ins.text)
            op = lower(ins).value.op
            if op in COLLECTIVES:
                if ins is not block.instrs[s.pc]:
                    raise WarpRefused(f"a guarded warp collective: {ins}")
                s.at = (s.label, s.pc)
                return
            if op in _NO_WARP:
                raise WarpRefused(f"{op.value} is outside the warp executor: {ins}")
            sem.step(ins, s.regs, dom, lmem)
            s.pc += 1

    # the rendezvous ---------------------------------------------------------------------------
    def _value(self, s, a, what):
        if isinstance(a, int):
            return I(const(a & FULL), 32)
        if a not in s.regs:
            raise WarpRefused(f"lane {s.lane}: {a} read before it is written ({what})")
        return s.regs[a]

    def _word(self, s, a, what):
        v = self._value(s, a, what)
        if not isinstance(v, I):
            raise WarpRefused(f"lane {s.lane}: the {what} {a} is not a concrete integer")
        return Lane.word(v) & FULL

    def _mask(self, states, a, ins):
        masks = {self._word(s, a, "member mask") for s in states}
        if masks != {FULL}:
            raise WarpRefused(f"a partial or non-uniform member mask {sorted(hex(m) for m in masks)}: "
                              f"the executor models whole converged warps (0xffffffff) only: {ins}")

    def _collective(self, states, ins, run):
        stmt = lower(ins)
        node, dst = stmt.value, stmt.dst
        if node.op == Op.WARP_SYNC:
            self._mask(states, node.src[0], ins)
            self.mem.close_epoch()
            run.counts["bar.warp.sync"] += 1
            return
        if node.op == Op.SHFL:
            a, b, c, m = node.src
            self._mask(states, m, ins)
            if isinstance(a, str) and _width(self.kernel, a) != 32:
                raise WarpRefused(f"shfl.b32 of the {_width(self.kernel, a)}-bit register {a}")
            vals = []
            for s in states:
                v = self._value(s, a, "shuffled value")
                if not (isinstance(v, (F, Half)) or (isinstance(v, I) and v.w == 32)):
                    raise WarpRefused(f"lane {s.lane}: a shuffle of {type(v).__name__} {a}")
                vals.append(v)
            bs = [self._word(s, b, "lane operand") for s in states]
            cs = [self._word(s, c, "clamp operand") for s in states]
            out = sem.shfl_sync(node.arg[0], vals, bs, cs, FULL)
            d, p = (dst.reg, dst.pred) if isinstance(dst, Pair) else (dst, None)
            for s, (v, ok) in zip(states, out):
                s.regs[d] = v
                if p is not None:
                    s.regs[p] = I(const(ok), 1)
            run.counts[f"shfl.{node.arg[0]}"] += 1
            return
        if node.op == Op.VOTE:
            pr, m = node.src
            self._mask(states, m, ins)
            preds = []
            for s in states:
                v = self._value(s, pr, "vote predicate")
                if not (isinstance(v, I) and v.w == 1):
                    raise WarpRefused(f"lane {s.lane}: a vote on {pr}, which is not a decided predicate "
                                      f"({type(v).__name__})")
                preds.append(Lane.word(v))
            word = sem.vote_ballot(preds, FULL)[0]
            mode = node.arg[0]
            for s in states:
                if mode == "ballot":
                    s.regs[dst] = I(const(word), 32)
                else:
                    x = {"all": word == FULL, "any": word != 0, "uni": word in (0, FULL)}[mode]
                    s.regs[dst] = I(const(int(x)), 1)
            run.counts[f"vote.{mode}"] += 1
            return
        raise WarpRefused(f"collective {ins}")

    def run(self, start=None, regs=None, max_syncs=None):
        """Run the warp from `start` = (block, index) (the entry by default) with each lane's
        entry registers `regs(lane)` until every lane returns, or until the `max_syncs`-th
        `bar.warp.sync` rendezvous has been executed."""
        label, pc = start or (self.kernel.entry, 0)
        states = [LaneState(l, label, pc, dict(regs(l)) if regs else {}) for l in range(LANES)]
        lmems = [LaneMemory(self.mem, l) for l in range(LANES)]
        run = WarpRun(states, self.mem)
        while True:
            pending = None
            for s in states:
                if not s.done and s.at is None:
                    try:
                        self._advance(s, lmems[s.lane])
                    except UndefinedShared as exc:
                        pending = pending or exc        # after the other lanes: a race comes first
                        s.at = ("undefined", s.lane)
                    except (Unknown, Refused) as exc:
                        if isinstance(exc, WarpRefused):
                            raise
                        raise WarpRefused(f"lane {s.lane}: {exc}") from exc
            if pending is not None:
                raise pending
            live = [s for s in states if not s.done]
            if not live:
                return run
            if len(live) != LANES:
                gone = [s.lane for s in states if s.done]
                raise WarpRefused(f"divergent warp: lanes {_ranges(gone)} returned while lanes "
                                  f"{_ranges([s.lane for s in live])} wait at {self._site(live[0].at)}")
            sites = Counter(s.at for s in live)
            if len(sites) != 1:
                raise WarpRefused("divergent warp: the lanes wait at different collectives: " + "; ".join(
                    f"lanes {_ranges([s.lane for s in live if s.at == site])} at {self._site(site)}" for site in sites))
            site = live[0].at
            ins = self.kernel.blocks[site[0]].instrs[site[1]]
            self._collective(states, ins, run)
            for s in states:
                s.at, s.pc = None, s.pc + 1
            if max_syncs is not None and lower(ins).value.op == Op.WARP_SYNC \
                    and run.counts["bar.warp.sync"] == max_syncs:
                run.stopped = site
                return run

    def _site(self, site):
        return f"{site[0]}[{site[1]}] `{self.kernel.blocks[site[0]].instrs[site[1]].text.strip()}`"


def _ranges(lanes):
    lanes = sorted(lanes)
    out, i = [], 0
    while i < len(lanes):
        j = i
        while j + 1 < len(lanes) and lanes[j + 1] == lanes[j] + 1:
            j += 1
        out.append(str(lanes[i]) if i == j else f"{lanes[i]}-{lanes[j]}")
        i = j + 1
    return ",".join(out)


# --- claims ---------------------------------------------------------------------------------------

def _is_max2(e):
    """max(a, b) as `symbolic.fop` builds it: a one-term `Max` over MAX_VAR whose body does not
    mention MAX_VAR."""
    return (isinstance(e, Max) and e.var == MAX_VAR and e.size == 1
            and core.subst(e.body, {MAX_VAR: IConst(0)}) == e.body)


def _leaf_key(e):
    """Reads at constant indices first, by tensor then indices; then every other leaf in the
    order the tree has it (the sort is stable); constants last, by value."""
    if isinstance(e, Read) and all(isinstance(i, IConst) for i in e.idx):
        return (0, e.tensor, tuple(i.value for i in e.idx), 0.0)
    if isinstance(e, Const):
        return (2, "", (), e.value)
    return (1, "", (), 0.0)


def canonical_max(e):
    """TRUSTED. `e` with every maximal tree of binary maxima (`_is_max2`) replaced by the left
    chain max(max(max(l1, l2), l3), ...) of its distinct leaves, ordered by `_leaf_key`
    (reads at constant indices by tensor then indices, other leaves as the tree orders them,
    constants last). `prove` applies it to both sides of a claim, so a spec's own binary
    max(t, c) and the kernel's meet in the same order.
    Exact over the reals: max is associative and commutative (so a tree is the max of its
    leaves, in any order and grouping) and idempotent (a repeated leaf adds nothing). Leaves
    are compared as syntax trees with `==`; no leaf is dropped unless it equals a kept one."""
    if _is_max2(e):
        leaves, stack = [], [e]
        while stack:
            x = stack.pop()
            if _is_max2(x):
                stack += [x.body, x.init]
            else:
                leaves.append(canonical_max(x))
        distinct = []
        for x in leaves:
            if x not in distinct:
                distinct.append(x)
        distinct.sort(key=_leaf_key)
        out = distinct[0]
        for x in distinct[1:]:
            out = Max(MAX_VAR, 1, x, out)
        return out
    if isinstance(e, (core.Add, core.Mul)):
        return type(e)(canonical_max(e.a), canonical_max(e.b))
    if isinstance(e, core.Neg):
        return core.Neg(canonical_max(e.a))
    if isinstance(e, core.Fn):
        return core.Fn(e.name, canonical_max(e.a))
    if isinstance(e, core.Reduction):
        return type(e)(e.var, e.size, canonical_max(e.body), canonical_max(e.init))
    if isinstance(e, core.Select):
        return core.Select(e.i, e.j, canonical_max(e.a), canonical_max(e.b))
    return e


@dataclass
class Spec:
    """What the warp must store. `real[name] = (shape, f)`: element idx (a tuple of ints) of the
    real output `name` is `f(idx)`, a Lemma expression over `inputs`. `ints[name] = {idx: v}`:
    the exact integers of an integer output. Exactly these elements must be stored."""
    inputs: list
    real: dict = field(default_factory=dict)
    ints: dict = field(default_factory=dict)


@dataclass
class Verdict:
    proved: bool
    reason: str
    claims: int = 0           # Bend claims derived (distinct (stored, spec) pairs)
    stores: int = 0           # real elements those claims cover
    int_stores: int = 0       # integer elements compared exactly
    seconds: float = 0.0


def global_claims(run, spec):
    """(claims, integer stores checked): one claim per real element, the stored value against
    spec, after checking that the warp stored exactly the spec's elements of every output."""
    bufs = {b.name: b for b in run.mem.bufs.values()}
    stored = defaultdict(dict)
    for (name, k), (_, v) in run.mem.stores.items():
        stored[name][tuple(int(i) for i in np.unravel_index(k, bufs[name].shape))] = v
    claims, nint = [], 0
    names = set(spec.real) | set(spec.ints)
    for name in stored:
        if name not in names:
            raise WarpRefused(f"the warp stores {name}, which the spec does not define")
    for name, (shape, f) in spec.real.items():
        want = set(np.ndindex(*shape))
        got = set(stored.get(name, {}))
        if got != want:
            raise WarpRefused(f"{name}: elements {sorted(got ^ want)[:6]} are stored but not specified, "
                              f"or specified but not stored")
        for idx in sorted(want):
            claims.append((f"{name}_{'_'.join(map(str, idx))}", stored[name][idx].e, f(idx)))
    for name, table in spec.ints.items():
        got = stored.get(name, {})
        want = {tuple(k) if isinstance(k, tuple) else (k,): v for k, v in table.items()}
        if set(got) != set(want):
            raise WarpRefused(f"{name}: integer elements {sorted(set(got) ^ set(want))[:6]} "
                              f"stored but not specified, or specified but not stored")
        elem = bufs[name].elem
        for idx, v in want.items():
            if got[idx] != v & ((1 << 8 * elem) - 1):
                raise WarpRefused(f"{name}{list(idx)} = {got[idx]}, the spec says {v}")
            nint += 1
    return claims, nint


def prove(inputs, claims, timeout=600, nint=0):
    """Every claim (name, stored, spec) derived by Bend through `vc._flat` (LEMMA_STRICT=1),
    each distinct (stored, spec) pair as its own program, the stored side after
    `canonical_max` on both sides. The verdict counts the distinct claims Bend derived."""
    t0 = time.time()
    spec = Program(list(inputs), [], [])
    distinct = {}
    for name, got, want in claims:
        got, want = canonical_max(got), canonical_max(want)
        distinct.setdefault((got, want), (name, (), (), got, want))
    for claim in distinct.values():
        try:
            result, _, _ = vc._flat(spec, [claim], timeout)
        except Exception as exc:                        # an unsupported claim is not a proof
            return Verdict(False, f"refused: {claim[0]}: {type(exc).__name__}: {exc}"[:300],
                           seconds=time.time() - t0)
        if not (result.ok and result.claim):
            return Verdict(False, f"refused: Bend did not derive {claim[0]} ({(result.reason or '')[:120]})",
                           seconds=time.time() - t0)
    return Verdict(True, f"PROVED: Bend derived {len(distinct)} distinct claims for {len(claims)} stores"
                   + (f", {nint} integer stores exact" if nint else ""),
                   len(distinct), len(claims), nint, time.time() - t0)


def verify(kernel, args, spec, timeout=600, **run_kw):
    """Run one warp of `kernel` on `args` and prove its global stores against `spec`. Returns
    a Verdict; any refusal (warp, memory or Bend) is a Verdict with proved False."""
    t0 = time.time()
    try:
        run = Warp(kernel, args).run(**run_kw)
        claims, nint = global_claims(run, spec)
    except (Unknown, Refused) as exc:
        return Verdict(False, f"refused: {exc}", seconds=time.time() - t0)
    v = prove(spec.inputs, claims, timeout, nint)
    v.seconds = time.time() - t0
    return v
