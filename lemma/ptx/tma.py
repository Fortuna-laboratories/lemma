"""Hopper `sm_90` TMA (`cp.async.bulk.tensor`) and `mbarrier` tile transfers: a fail-closed
finite-launch verifier.

The literal PTX reader (`ptx.py`) reads the module; this file decodes the asynchronous
family, runs every thread of every CTA of one fixed launch, and hands the stored values to
Bend. Integers and addresses are concrete (`uop.Bits`); floating-point data are Lemma
real-number terms (`lemma.core`), read as the repository's other PTX domains read them.

    reader      flatten_asm_scopes, decode           which instructions, which operands
    contract    TensorMap, Launch                    what the host promises (CUtensorMap)
    model       MBarrier, _Cta, _Thread              phases, transaction bytes, happens-before
    claim       propose (untrusted), check (trusted), prove_claims (Bend, LEMMA_STRICT=1)

Soundness rules (each refusal raises `TmaRefused` with its stage):

* A TMA reserves its destination at issue and publishes it only when its mbarrier phase
  completes. A lane may read TMA-written shared memory only after its *own*
  `mbarrier.try_wait.parity` returned true for that phase (or a later one of the barrier,
  if the word has not been rewritten since).
* Transfers complete lazily: the scheduler completes the oldest in-flight transfer only when
  no lane can otherwise make progress. A read that a missing or wrong wait lets through
  therefore meets an in-flight destination.
* `try_wait.parity p` returns true iff the barrier's current phase parity differs from p
  (PTX ISA, mbarrier.test_wait/try_wait). Each lane must observe a barrier's phases in order,
  one at a time: a wait that returns for a phase the lane already observed (parity not
  flipped) or that skips a phase is refused.
* Transaction bytes: one thread per phase announces them (`arrive.expect_tx`) and issues the
  transfers, after its own announcement; the bytes issued in a phase never exceed the bytes
  announced, and the phase completes only when every announced byte arrived. Too few bytes
  announced is refused at issue, too many deadlocks the waiters and is refused.
* Happens-before (vector clocks): `bar.sync` joins every lane; a phase completion carries the
  join of its arrivals and transfer issues; a successful wait acquires it. A TMA must be
  ordered after every earlier read and write of its destination (no stage refill while
  another lane may still read it, no two unordered transfers to one word), a barrier's
  initialisation must be ordered before any other use, and a phase may complete only after
  every lane that observed the previous phase did so.
* Exactly-once global stores, bounds and alignment on every access, no TMA in flight at exit,
  and the same stored values whichever lane `elect.sync` elects, for each lane in
  `verify(elect_lanes=...)` (lanes 0 and 31 by default; the tests also run all 32).

The value claim: per CTA, the stored values form a box. An untrusted proposer generalises
them to one expression over the box's coordinates; `check` (trusted) instantiates it at every
element and compares it with the executed term modulo the laws of real addition (associative,
commutative, x + 0 = x), x * 0 = 0 and the meaning of a finite `Sum`. Bend then proves each
CTA's expression equal to the spec (`prove.check` under LEMMA_STRICT=1, which refuses any
accept without a derived claim).
"""
from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from math import gcd, prod

import numpy as np

from lemma import core, prove
from lemma.core import Add, Const, Def, Fn, IBin, IConst, IVar, Mul, Neg, Program, Read, Sum
from . import lower_ptx
from . import ptx
from . import sem
from .ptx import Instr, Mem, Pair, TensorRef, Vector
from .uop import Bits, FLOATS, Op, Refused, WIDTH


class TmaRefused(Exception):
    def __init__(self, stage, reason):
        super().__init__(f"{stage}: {reason}")
        self.stage, self.reason = stage, reason


def refuse(stage, reason):
    raise TmaRefused(stage, reason)


# --- reader ---------------------------------------------------------------------------------

_ASM = re.compile(r"//[ \t]*begin inline asm[ \t]*\n(.*?)//[ \t]*end inline asm", re.S)
_SCOPE = re.compile(r"\A\s*\{[ \t]*\n(.*)\n[ \t]*\}\s*\Z", re.S)
_U64_SCALAR = re.compile(r"\.shared\s+\.align\s+(\d+)\s+\.[bu]64\s+([\w$]+)\s*;")


def flatten_asm_scopes(text: str) -> str:
    """Inline-asm scopes as NVRTC prints them (`// begin inline asm` ... `// end inline asm`)
    holding `{ .reg ...; LABEL: ...; }`: their local registers and labels become fresh
    `%tmaN_*` / `$tmaN_*` names and the braces go, so the block reader sees ordinary
    statements. A scope that nests, or any other shape, is left as is (and the reader
    refuses it). A 64-bit shared scalar (`.shared .align 8 .u64 bar;`, an mbarrier) is read
    as eight bytes."""
    counter = itertools.count()

    def one(m):
        scope = _SCOPE.fullmatch(m[1])
        if not scope:
            return m[0]
        body = scope[1]
        if re.search(r"[{}]", re.sub(r"\{[^{}\n]*\}", "", body)):   # only one-line vector operands
            return m[0]
        n = next(counter)
        names, lines = {}, []
        for line in body.splitlines():
            stmt = line.strip()
            if not stmt:
                continue
            if d := re.fullmatch(r"\.reg\s+\.(\w+)\s+(%?\w+)\s*;", stmt):
                new = f"%tma{n}_{d[2].lstrip('%')}"
                names[d[2]] = new
                lines.append(f".reg .{d[1]} {new};")
            elif lab := re.fullmatch(r"([A-Za-z_]\w*):", stmt):
                names[lab[1]] = f"$tma{n}_{lab[1]}"
                lines.append(f"{names[lab[1]]}:")
            else:
                lines.append(stmt)
        out = []
        for line in lines:
            if not line.startswith((".reg", "$tma")):
                for old, new in names.items():
                    line = re.sub(rf"(?<![\w%$.]){re.escape(old)}(?!\w)", new, line)
            out.append(line)
        return "\n".join(out) + "\n"

    text = _ASM.sub(one, text)
    return _U64_SCALAR.sub(lambda m: f".shared .align {m[1]} .b8 {m[2]}[8];", text)


def read_module(text: str) -> dict:
    return ptx.read_module(flatten_asm_scopes(text))


@dataclass(frozen=True)
class AsyncOp:
    """A decoded member of the asynchronous family. `kind` is one of
    mbar_init, mbar_arrive, mbar_try_wait, tma_load, elect, fence_init, cvta_param."""
    kind: str
    args: tuple
    rank: int = 0


_SPACE = ("shared", "shared::cta")
_ARRIVE_SEM = ((), ("release", "cta"))
_WAIT_SEM = ((), ("acquire", "cta"))
_FAMILY = ("mbarrier", "cp", "elect", "fence", "cvta")


def _reg_or_int(a):
    return isinstance(a, (str, int)) and a != "_"


@lru_cache(maxsize=4096)
def decode(ins: Instr) -> AsyncOp | None:
    """The asynchronous family, in exactly the spellings below; None for every other
    instruction (ordinary lowering, `lower_ptx.lower`, decides those). Any other spelling of
    mbarrier, bulk copy, elect or fence is refused, never guessed."""
    op, a = ins.op, ins.args
    name = op[0]
    if name not in _FAMILY:
        return None
    if name == "cp" and op[1:3] != ("async", "bulk"):
        return None                      # cp.async (Ampere) lowers in lower_ptx
    if name == "cvta" and op != ("cvta", "param", "u64"):
        return None
    if ins.guard and name != "elect":
        raise Refused(f"guarded asynchronous instruction {ins}")
    if name == "mbarrier":
        kind = op[1]
        if kind == "init" and op[2:] in ((s, "b64") for s in _SPACE) and len(a) == 2 \
                and isinstance(a[0], Mem) and _reg_or_int(a[1]):
            return AsyncOp("mbar_init", a)
        if kind == "arrive":
            expect = op[2:3] == ("expect_tx",)
            rest = op[3 if expect else 2:]
            sem_, tail = rest[:-2], rest[-2:]
            if sem_ in _ARRIVE_SEM and len(tail) == 2 and tail[0] in _SPACE and tail[1] == "b64" \
                    and len(a) == (3 if expect else 2) and isinstance(a[0], str) and isinstance(a[1], Mem) \
                    and (not expect or _reg_or_int(a[2])):
                return AsyncOp("mbar_arrive", (a[0], a[1], a[2] if expect else 0))
        if kind == "try_wait" and op[2:3] == ("parity",):
            rest = op[3:]
            sem_, tail = rest[:-2], rest[-2:]
            if sem_ in _WAIT_SEM and len(tail) == 2 and tail[0] in _SPACE and tail[1] == "b64" and len(a) == 3 \
                    and isinstance(a[0], str) and isinstance(a[1], Mem) and _reg_or_int(a[2]):
                return AsyncOp("mbar_try_wait", a)
        raise Refused(f"unsupported mbarrier form {ins}")
    if name == "cp":
        # cp.async.bulk.tensor.{1d,2d}.{shared::cluster,shared::cta}.global[.tile]
        #   .mbarrier::complete_tx::bytes [dst], [map, {coords}], [mbar]
        if (len(op) in (8, 9) and op[2:4] == ("bulk", "tensor") and op[4] in ("1d", "2d")
                and op[5] in ("shared::cluster", "shared::cta") and op[6] == "global"
                and op[7:] in (("mbarrier::complete_tx::bytes",), ("tile", "mbarrier::complete_tx::bytes"))
                and len(a) == 3 and isinstance(a[0], Mem) and isinstance(a[1], TensorRef)
                and isinstance(a[2], Mem) and len(a[1].coords) == int(op[4][0])):
            return AsyncOp("tma_load", a, int(op[4][0]))
        raise Refused(f"unsupported bulk copy {ins}")
    if name == "elect":
        if op == ("elect", "sync") and len(a) == 2 and isinstance(a[0], Pair) and _reg_or_int(a[1]) \
                and not ins.guard:
            return AsyncOp("elect", a)
        raise Refused(f"unsupported elect {ins}")
    if name == "fence":
        if op == ("fence", "mbarrier_init", "release", "cluster") and not a:
            return AsyncOp("fence_init", ())
        raise Refused(f"unsupported fence {ins}")
    if name == "cvta":
        if len(a) == 2 and isinstance(a[0], str) and isinstance(a[1], str):
            return AsyncOp("cvta_param", a)
        raise Refused(f"cvta.param operands {ins}")
    return None


def lower(ins: Instr):
    """Parse-and-lower entry point for one instruction: an `AsyncOp` for the asynchronous
    family, the ordinary typed micro-op (`lower_ptx.lower`) otherwise. `lower_ptx` itself
    is unchanged and keeps refusing the family, so the other verifiers stay fail-closed."""
    return decode(ins) or lower_ptx.lower(ins)


# --- host contract -------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorMap:
    """The CUtensorMap a kernel parameter holds (`cuTensorMapEncodeTiled`), as the host
    promises it. Dimensions are listed innermost first, as the driver API and the PTX
    coordinate vector `{x, y}` list them: `dims=(W, H)` is the row-major spec tensor
    `tensor[H, W]`. Only the dense float32 tiled form without interleave, swizzle or element
    strides is modelled; out-of-bounds box elements are filled with zeros
    (CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE). The global base is a buffer the launch binds to the
    spec input `tensor`."""
    tensor: str
    dims: tuple
    box: tuple
    strides: tuple = ()          # bytes, for dims[1:], as cuTensorMapEncodeTiled takes them
    elem_bytes: int = 4
    dtype: str = "f32"
    element_strides: tuple = ()
    interleave: str = "none"
    swizzle: str = "none"
    oob_fill: str = "zero"

    def __post_init__(self):
        rank = len(self.dims)
        if rank not in (1, 2) or len(self.box) != rank:
            refuse("contract", f"tensor map rank {rank} (box {self.box}) not modelled")
        if self.dtype != "f32" or self.elem_bytes != 4:
            refuse("contract", "only CU_TENSOR_MAP_DATA_TYPE_FLOAT32 is modelled")
        if (self.interleave, self.swizzle, self.oob_fill) != ("none", "none", "zero"):
            refuse("contract", "interleave, swizzle and NaN fill are not modelled")
        if any(s != 1 for s in self.element_strides):
            refuse("contract", "element strides other than 1 are not modelled")
        if any(not 1 <= d <= 1 << 32 for d in self.dims):
            refuse("contract", f"global dimensions {self.dims}")
        if any(not 1 <= b <= 256 for b in self.box):
            refuse("contract", f"box dimensions {self.box} outside 1..256")
        if self.box[0] * self.elem_bytes % 16:
            refuse("contract", f"inner box extent {self.box[0] * self.elem_bytes} bytes is not a multiple of 16")
        dense = tuple(self.elem_bytes * prod(self.dims[:i + 1]) for i in range(rank - 1))
        strides = self.strides or dense
        if len(strides) != rank - 1 or any(s % 16 or s >= 1 << 40 for s in strides):
            refuse("contract", f"global strides {strides} must be multiples of 16 bytes below 2^40")
        if strides != dense:
            refuse("contract", f"global strides {strides} are not the dense row-major strides {dense}")

    @property
    def shape(self):                 # the spec tensor's shape, outermost first
        return tuple(reversed(self.dims))

    @property
    def box_bytes(self):             # complete_tx counts the whole box, zero-filled part included
        return prod(self.box) * self.elem_bytes

    def tile(self, coords):
        """The box at `coords` (innermost first) in shared-memory order, innermost fastest:
        a read of the spec tensor in bounds, a zero outside."""
        out = []
        for offset in itertools.product(*(range(b) for b in reversed(self.box))):
            g = tuple(c + o for c, o in zip(reversed(coords), offset))      # outermost first
            if all(0 <= x < d for x, d in zip(g, self.shape)):
                out.append(Read(self.tensor, tuple(IConst(x) for x in g)))
            else:
                out.append(Const(0.0))
        return out


@dataclass(frozen=True)
class Buffer:
    """A pointer parameter bound to a spec tensor (input: read only; output: written once)."""
    tensor: str


@dataclass
class Launch:
    entry: str
    grid: tuple
    block: tuple
    args: list                       # per parameter, in order: TensorMap | Buffer | int


# --- domain ----------------------------------------------------------------------------------

class _Reals(Bits):
    """Concrete integers (sem.Bits); float32 data as real-number terms. Integer arithmetic on
    data, float comparisons and conversions between data and integers are refused: control
    flow and addresses never depend on tensor values."""

    def fconst(self, bits, kind="f32"):
        if kind != "f32":
            raise Refused(f"{kind} immediate")
        return Const(float(Bits.f(bits)))

    def iop(self, name, ty, args, mods=()):
        if not all(isinstance(a, int) for a in args):
            raise Refused(f"integer {name}.{ty} on data or an opaque value")
        return super().iop(name, ty, args, mods)

    def setp(self, cmp, ty, a, b):
        if ty in FLOATS or not (isinstance(a, int) and isinstance(b, int)):
            raise Refused(f"data-dependent comparison setp.{cmp}.{ty}")
        return super().setp(cmp, ty, a, b)

    def setp_flags(self, cmp, ty, a, b, flags):
        raise Refused(f"comparison setp.{cmp}.{'.'.join(flags)}.{ty}")

    def select(self, p, a, b):
        if p not in (0, 1):
            raise Refused("selp on an undecided predicate")
        return a if p else b

    def pred(self, name, a, b=None):
        if not isinstance(a, int) or not (b is None or isinstance(b, int)):
            raise Refused(f"{name}.pred on a non-predicate")
        return super().pred(name, a, b)

    def cvt(self, to, frm, a, mods=()):
        if to in FLOATS or frm in FLOATS:
            if to == frm == "f32" and tuple(mods) in ((), ("rn",)) and isinstance(a, core.Expr):
                return a
            raise Refused(f"cvt.{'.'.join((*mods, to, frm))} on data")
        if not isinstance(a, int):
            raise Refused(f"cvt.{to}.{frm} of an opaque value")
        return super().cvt(to, frm, a, mods)

    def fop(self, name, args, mods=(), ty="f32"):
        if ty != "f32" or tuple(mods) not in ((), ("rn",), ("ftz",), ("rn", "ftz")):
            raise Refused(f"{name}.{'.'.join(mods)}.{ty} in the real-number domain")
        if not all(isinstance(x, core.Expr) for x in args):
            raise Refused(f"{name}.f32 on an integer or an address")
        if name == "add":
            return Add(*args)
        if name == "sub":
            return Add(args[0], Neg(args[1]))
        if name == "mul":
            return Mul(*args)
        if name in ("fma", "mad"):
            return Add(Mul(args[0], args[1]), args[2])
        if name == "neg":
            return Neg(args[0])
        raise Refused(f"{name}.f32 in the real-number domain")


@dataclass(frozen=True)
class _Opaque:
    """A value with no modelled meaning (the state token of mbarrier.arrive)."""
    why: str


# --- model -----------------------------------------------------------------------------------

SHARED_BASE = 0x400
PARAM_BASE = 1 << 44          # .param-space address of an aggregate parameter
GENERIC_PARAM = 1 << 45       # its generic address (cvta.param)
GLOBAL_STRIDE = 1 << 40       # buffer k lives at (k + 1) << 40


@dataclass
class MBarrier:
    """One `mbarrier` object: (init_count, current_phase_parity, expected_tx_bytes,
    arrived_tx_bytes, pending_tma_writes) plus the bookkeeping the checks need."""
    addr: int
    init_count: int
    init_clock: np.ndarray
    phase: int = 0                   # completed phases; the current phase's parity is phase & 1
    pending_arrivals: int = 0
    expected_tx_bytes: int = 0       # announced by arrive.expect_tx in the current phase
    arrived_tx_bytes: int = 0        # complete_tx of transfers finished in the current phase
    issued_tx_bytes: int = 0         # bytes of transfers issued in the current phase
    pending_tma_writes: list = field(default_factory=list)
    issuer: int | None = None        # the one thread announcing and issuing this phase's bytes
    phase_clock: np.ndarray = None
    completed: list = field(default_factory=list)    # completion clock of each finished phase
    observers: dict = field(default_factory=dict)    # phase -> [(tid, epoch)]

    def __post_init__(self):
        self.pending_arrivals = self.init_count
        self.phase_clock = np.zeros_like(self.init_clock)

    @property
    def current_phase_parity(self):
        return self.phase & 1

    @property
    def state(self):
        return (self.init_count, self.current_phase_parity, self.expected_tx_bytes, self.arrived_tx_bytes,
                len(self.pending_tma_writes))


@dataclass
class _Tma:
    serial: int
    tid: int
    barrier: int
    phase: int
    words: list                      # shared word addresses, in box order
    values: list
    nbytes: int
    done: bool = False


@dataclass
class _Word:
    value: object = None
    write: tuple | None = None       # ("tma", barrier, phase) | ("st", tid, epoch)
    pending: _Tma | None = None
    reads: dict = field(default_factory=dict)          # tid -> epoch since the last write
    tma_ever: bool = False


class _Thread:
    def __init__(self, tid, nthreads, cta):
        self.tid, self.cta = tid, cta
        self.vc = np.zeros(nthreads, dtype=np.int64)
        self.vc[tid] = 1
        self.observed = {}               # barrier -> last observed phase
        self.expect_phase = {}           # barrier -> phase of this thread's last expect_tx
        self.regs = {}
        self.state, self.info = "run", None
        self.steps = 0

    def tick(self):
        self.vc[self.tid] += 1

    def epoch(self):
        return int(self.vc[self.tid])


def _leq(a, b):
    return bool(np.all(a <= b))


class _Cta:
    def __init__(self, run, ctaid):
        self.run, self.ctaid = run, ctaid
        self.n = prod(run.launch.block)
        self.words: dict[int, _Word] = {}
        self.barriers: dict[int, MBarrier] = {}
        self.inflight: list[_Tma] = []
        self.serial = itertools.count()
        self.threads = [_Thread(t, self.n, self) for t in range(self.n)]
        self.fenced = set()

    # shared layout -----------------------------------------------------------------------
    def shared_symbol(self, addr, nbytes, what):
        for sym, (base, size) in self.run.shared.items():
            if base <= addr and addr + nbytes <= base + size:
                return sym
        refuse("memory", f"{what} at shared address {addr:#x} (+{nbytes}) outside every shared array")

    def word(self, addr, what):
        if addr % 4:
            refuse("memory", f"{what}: misaligned shared address {addr:#x}")
        self.shared_symbol(addr, 4, what)
        for b in self.barriers:
            if b <= addr < b + 8:
                refuse("memory", f"{what}: data access to the mbarrier object at {b:#x}")
        return self.words.setdefault(addr, _Word())

    # mbarrier ----------------------------------------------------------------------------
    def barrier(self, th, addr, what):
        b = self.barriers.get(addr)
        if b is None:
            refuse("protocol", f"{what} on {addr:#x}, which is not an initialised mbarrier")
        if not _leq(b.init_clock, th.vc):
            refuse("protocol", f"thread {th.tid}: {what} before mbarrier.init at {addr:#x} is ordered before it "
                               "(missing CTA barrier after the initialisation)")
        return b

    def init(self, th, addr, count):
        if addr % 8:
            refuse("protocol", f"mbarrier at {addr:#x} is not 8-byte aligned")
        self.shared_symbol(addr, 8, "mbarrier.init")
        if addr in self.barriers:
            refuse("protocol", f"mbarrier at {addr:#x} initialised twice")
        if any(w in self.words for w in (addr, addr + 4)):
            refuse("protocol", f"mbarrier.init at {addr:#x} over shared data")
        if not 1 <= count < 1 << 20:
            refuse("protocol", f"mbarrier expected arrival count {count}")
        self.barriers[addr] = MBarrier(addr, count, th.vc.copy())
        th.tick()

    def arrive(self, th, addr, tx):
        b = self.barrier(th, addr, "mbarrier.arrive")
        if tx:
            if b.issuer not in (None, th.tid):
                refuse("protocol", f"arrive.expect_tx on {addr:#x} by threads {b.issuer} and {th.tid} in phase "
                                   f"{b.phase}: the transaction bytes of one phase are announced by several threads "
                                   "(missing single-thread / elect.sync guard on the TMA issue)")
            if not 0 < tx < 1 << 20:
                refuse("protocol", f"expect_tx byte count {tx}")
            b.issuer = th.tid
            b.expected_tx_bytes += tx
            th.expect_phase[addr] = b.phase
        if b.pending_arrivals == 0:
            refuse("protocol", f"thread {th.tid}: arrival on {addr:#x} beyond its init count {b.init_count} in phase "
                               f"{b.phase} (an unguarded arrive by several threads?)")
        b.pending_arrivals -= 1
        b.phase_clock = np.maximum(b.phase_clock, th.vc)
        th.tick()
        self.try_complete(b)

    def try_complete(self, b):
        if b.pending_arrivals or b.arrived_tx_bytes != b.expected_tx_bytes:
            return
        assert b.issued_tx_bytes == b.arrived_tx_bytes and all(t.done for t in b.pending_tma_writes)
        clock = b.phase_clock
        for tid, epoch in b.observers.get(b.phase - 1, ()):
            if epoch > clock[tid]:
                refuse("protocol", f"mbarrier {b.addr:#x} completes phase {b.phase} before thread {tid}'s wait on "
                                   f"phase {b.phase - 1} is ordered before it (stage refilled without a consumer "
                                   "release)")
        for t in b.pending_tma_writes:
            for addr, value in zip(t.words, t.values):
                w = self.words[addr]
                assert w.pending is t
                w.pending, w.value, w.write = None, value, ("tma", b.addr, b.phase)
        b.completed.append(clock)
        b.phase += 1
        b.pending_arrivals = b.init_count
        b.expected_tx_bytes = b.arrived_tx_bytes = b.issued_tx_bytes = 0
        b.pending_tma_writes = []
        b.issuer = None
        b.phase_clock = np.zeros_like(clock)

    def try_wait(self, th, addr, parity):
        b = self.barrier(th, addr, "mbarrier.try_wait.parity")
        if parity not in (0, 1):
            refuse("protocol", f"phase parity operand {parity}")
        if b.current_phase_parity == parity:
            return False
        seen = b.phase - 1
        last = th.observed.get(addr, -1)
        if seen == -1:
            refuse("protocol", f"thread {th.tid}: try_wait.parity {parity} on {addr:#x} returns before phase 0 "
                               "completed (wrong parity bit)")
        if seen <= last:
            refuse("protocol", f"thread {th.tid}: try_wait.parity {parity} on {addr:#x} returns for phase {seen}, "
                               f"which it already observed: the parity bit was not flipped (stale phase)")
        if seen != last + 1:
            refuse("protocol", f"thread {th.tid}: try_wait.parity on {addr:#x} skips phase {last + 1} "
                               f"(observes {seen})")
        th.vc = np.maximum(th.vc, b.completed[seen])
        th.observed[addr] = seen
        b.observers.setdefault(seen, []).append((th.tid, th.epoch()))
        th.tick()
        return True

    def tma(self, th, dst, tmap, coords, addr):
        b = self.barrier(th, addr, "cp.async.bulk.tensor")
        if dst % 128:
            refuse("memory", f"TMA destination {dst:#x} is not 128-byte aligned")
        nbytes = tmap.box_bytes
        sym = self.shared_symbol(dst, nbytes, "TMA destination")
        words = [dst + 4 * i for i in range(nbytes // 4)]
        for a in words:
            w = self.word(a, "TMA destination")
            if w.pending is not None:
                refuse("protocol", f"thread {th.tid}: TMA into {sym}+{a - self.run.shared[sym][0]} while the transfer "
                                   f"of thread {w.pending.tid} into it is still in flight (duplicate TMA issue: "
                                   "missing single-thread / elect.sync guard, or a stage refilled too early)")
            if w.write and w.write[0] == "tma":
                done = self.barriers[w.write[1]].completed[w.write[2]]
                if not _leq(done, th.vc):
                    refuse("protocol", f"thread {th.tid}: TMA into {sym} is not ordered after the earlier TMA write "
                                       "of the same words (conflicting TMA writes)")
            elif w.write:
                refuse("memory", f"TMA into {sym} over words written by st.shared (no proxy fence is modelled)")
            for tid, epoch in w.reads.items():
                if tid != th.tid and epoch > th.vc[tid]:
                    refuse("protocol", f"thread {th.tid}: TMA refills {sym} while thread {tid} may still read it "
                                       "(missing CTA barrier before the stage is reused)")
        if b.issuer not in (None, th.tid):
            refuse("protocol", f"TMA on mbarrier {addr:#x} issued by threads {b.issuer} and {th.tid} in one phase "
                               "(missing single-thread / elect.sync guard)")
        if th.expect_phase.get(addr) != b.phase:
            refuse("protocol", f"thread {th.tid}: TMA complete_tx on {addr:#x} in phase {b.phase} without its own "
                               "arrive.expect_tx in that phase")
        if b.issued_tx_bytes + nbytes > b.expected_tx_bytes:
            refuse("protocol", f"TMA bytes {b.issued_tx_bytes + nbytes} exceed the expect_tx bytes "
                               f"{b.expected_tx_bytes} of phase {b.phase} on {addr:#x} (expect_tx byte count mismatch)")
        t = _Tma(next(self.serial), th.tid, addr, b.phase, words, tmap.tile(coords), nbytes)
        for a in words:
            w = self.words[a]
            w.pending, w.reads, w.tma_ever = t, {}, True
        b.issued_tx_bytes += nbytes
        self.run.tma_count += 1
        b.pending_tma_writes.append(t)
        b.phase_clock = np.maximum(b.phase_clock, th.vc)
        th.tick()
        self.inflight.append(t)

    def complete_oldest(self):
        if not self.inflight:
            return False
        t = self.inflight.pop(0)
        t.done = True
        b = self.barriers[t.barrier]
        b.arrived_tx_bytes += t.nbytes
        self.try_complete(b)
        return True

    # data ----------------------------------------------------------------------------------
    def load(self, th, addr):
        w = self.word(addr, "ld.shared")
        if w.pending is not None:
            refuse("protocol", f"thread {th.tid}: ld.shared at {addr:#x} reads a TMA destination before its transfer "
                               "completed (missing or wrong mbarrier wait)")
        if w.write is None:
            refuse("memory", f"thread {th.tid}: ld.shared at {addr:#x} reads uninitialised shared memory")
        if w.write[0] == "tma":
            _, bar, phase = w.write
            if th.observed.get(bar, -1) < phase:
                refuse("protocol", f"thread {th.tid}: ld.shared at {addr:#x} reads TMA data of mbarrier {bar:#x} phase "
                                   f"{phase} without waiting on that phase")
        elif w.write[1] != th.tid and w.write[2] > th.vc[w.write[1]]:
            refuse("memory", f"thread {th.tid}: ld.shared at {addr:#x} races a store by thread {w.write[1]}")
        w.reads[th.tid] = th.epoch()
        return w.value

    def store(self, th, addr, value):
        w = self.word(addr, "st.shared")
        if w.pending is not None or w.tma_ever:
            refuse("memory", f"thread {th.tid}: st.shared at {addr:#x} into a TMA destination")
        if w.write and w.write[1] != th.tid and w.write[2] > th.vc[w.write[1]]:
            refuse("memory", f"thread {th.tid}: st.shared at {addr:#x} races a store by thread {w.write[1]}")
        for tid, epoch in w.reads.items():
            if tid != th.tid and epoch > th.vc[tid]:
                refuse("memory", f"thread {th.tid}: st.shared at {addr:#x} races a read by thread {tid}")
        w.value, w.write, w.reads = value, ("st", th.tid, th.epoch()), {}

    def bar_sync(self):
        joined = np.maximum.reduce([t.vc for t in self.threads])
        for t in self.threads:
            t.vc = joined.copy()
            t.tick()


class _ThreadMem:
    """What `sem.execute` asks of memory for the value instructions it runs."""

    def __init__(self, run, th):
        self.run, self.th = run, th

    def symbols(self):
        return self.run.symbols

    def symbol(self, name):
        return self.run.symbols[name]

    def special(self, name):
        th = self.th
        launch = self.run.launch
        tid = np.unravel_index(th.tid, tuple(reversed(launch.block)))[::-1]
        ctaid = th.cta.ctaid
        reg, axis = name[1:].split(".")
        i = "xyz".index(axis)
        return int({"tid": tid, "ntid": launch.block, "ctaid": ctaid, "nctaid": launch.grid}[reg][i])

    def cvta(self, op, value):
        if not isinstance(value, int):
            raise Refused("cvta of a non-address")
        return value


class _Run:
    """One launch: the parameter and shared layouts, the CTAs one after another, and the
    global stores."""

    def __init__(self, kernel, launch, spec, elect=0, budget=200_000):
        self.k, self.launch, self.spec, self.elect, self.budget = kernel, launch, spec, elect, budget
        if len(launch.args) != len(kernel.params):
            refuse("contract", f"{len(launch.args)} arguments for {len(kernel.params)} parameters")
        if kernel.maxntid and prod(launch.block) > prod(kernel.maxntid):
            refuse("contract", f"block {launch.block} outside .maxntid {kernel.maxntid}")
        if len(launch.block) != 3 or len(launch.grid) != 3:
            refuse("contract", "grid and block are (x, y, z)")
        if kernel.extern_shared:
            refuse("contract", "dynamic shared memory is not modelled")
        self.params, self.maps, self.buffers = {}, {}, {}
        self.symbols = {}
        shapes = {i.name: i.shape for i in spec.inputs}
        shapes.update({d.name: d.shape for d in spec.defs})
        outputs = set(spec.outputs)
        for k, ((name, ty), arg) in enumerate(zip(kernel.params, launch.args)):
            if isinstance(arg, TensorMap):
                if kernel.aggregates.get(name) != (128, 64):
                    refuse("contract", f"tensor map {name} must be a .param .align 64 .b8 [128] (a __grid_constant__ "
                                       "CUtensorMap)")
                if shapes.get(arg.tensor) != arg.shape or arg.tensor in outputs:
                    refuse("contract", f"tensor map of {arg.tensor}{arg.shape}: not a spec input of that shape")
                self.symbols[name] = PARAM_BASE + (k << 12)
                self.maps[GENERIC_PARAM + (k << 12)] = arg
            elif isinstance(arg, Buffer):
                if ty != "u64" or arg.tensor not in shapes:
                    refuse("contract", f"pointer parameter {name} bound to {arg.tensor}")
                base = (k + 1) * GLOBAL_STRIDE
                self.params[name] = base
                self.buffers[base] = (arg.tensor, shapes[arg.tensor], arg.tensor in outputs)
            elif isinstance(arg, int) and ty in WIDTH and ty not in FLOATS:
                self.params[name] = Bits.wrap(arg, WIDTH[ty])
            else:
                refuse("contract", f"argument {arg!r} for parameter {name} ({ty})")
        self.shared, base = {}, SHARED_BASE
        for sym, size in kernel.shared.items():
            align = kernel.shared_align[sym]
            base = -(-base // align) * align
            self.shared[sym] = (base, size)
            self.symbols[sym] = base
            base += size
        self.stores = {}
        self.tma_count = 0
        self.dom = _Reals()
        self.has_elect = any(i.op[0] == "elect" for b in kernel.blocks.values() for i in b.instrs)

    # global memory ---------------------------------------------------------------------------
    def _buffer(self, addr, nbytes, what):
        for base, (name, shape, out) in self.buffers.items():
            if base <= addr < base + GLOBAL_STRIDE:
                off = addr - base
                if off % nbytes or off + nbytes > 4 * prod(shape):
                    refuse("memory", f"{what} at {name}+{off}: misaligned or out of bounds ({shape})")
                return name, shape, out, off // 4
        refuse("memory", f"{what} at {addr:#x}: not a bound buffer")

    def global_load(self, th, addr):
        name, shape, out, flat = self._buffer(addr, 4, "ld.global")
        if out:
            refuse("memory", f"ld.global from the output {name}")
        return Read(name, tuple(IConst(int(x)) for x in np.unravel_index(flat, shape)))

    def global_store(self, th, addr, value):
        name, shape, out, flat = self._buffer(addr, 4, "st.global")
        if not out:
            refuse("memory", f"st.global into the input {name}")
        if not isinstance(value, core.Expr):
            refuse("memory", f"st.global of a non-data value into {name}")
        index = tuple(int(x) for x in np.unravel_index(flat, shape))
        key = (name, index)
        if key in self.stores:
            refuse("coverage", f"{name}{list(index)} stored twice (CTA {self.stores[key][1]} and {th.cta.ctaid})")
        self.stores[key] = (value, th.cta.ctaid, th.tid)

    # one thread ------------------------------------------------------------------------------
    def thread(self, th):
        """Run one lane as a generator. It yields ("bar", site), ("wait", barrier, parity),
        ("elect", site) when it must wait for other lanes or for a transfer."""
        k, regs, dom, mem = self.k, th.regs, self.dom, _ThreadMem(self, th)
        cta = th.cta
        label = k.entry
        while True:
            block = k.blocks[label]
            nxt = block.succ[0] if block.succ else None
            for pc, ins in enumerate(block.instrs):   # without a jump, fall through to succ[0]
                th.steps += 1
                if th.steps > self.budget:
                    refuse("reader", f"thread {th.tid} exceeded {self.budget} instructions")
                site = (label, pc)
                name = ins.op[0]
                if name == "ret" or name == "exit":
                    return
                if name == "bra":
                    if ins.guard:
                        p = regs.get(ins.guard)
                        if p not in (0, 1):
                            refuse("reader", f"branch on an undecided predicate: {ins}")
                        nxt = block.succ[0] if bool(p) != ins.negated else block.succ[1]
                    else:
                        nxt = block.succ[0]
                    break
                if ins.guard:
                    p = regs.get(ins.guard)
                    if p not in (0, 1):
                        refuse("reader", f"undecided guard: {ins}")
                    if bool(p) == ins.negated:
                        continue
                    ins = Instr(ins.op, ins.args, None, False, ins.text)
                try:
                    op = decode(ins)
                except Refused as e:
                    refuse("reader", str(e))
                if op is None:
                    yield from self.ordinary(th, ins, site, regs, dom, mem)
                    continue
                if op.kind == "mbar_try_wait":
                    pred, addr, parity = op.args
                    following = block.instrs[pc + 1] if pc + 1 < len(block.instrs) else None
                    if not (pc == 0 and len(block.instrs) == 2 and following.op == ("bra",)
                            and following.guard == pred and following.negated and following.args == (label,)):
                        refuse("reader", f"mbarrier.try_wait outside the spin-wait idiom "
                                         f"`L: try_wait p; @!p bra L`: {ins}")
                    b = self.addr(regs, addr, "u32")
                    ph = self.value(regs, parity, "u32")
                    while not cta.try_wait(th, b, ph):
                        yield ("wait", b, ph)
                    regs[pred] = 1
                    nxt = block.succ[1]
                    break
                yield from self.asynchronous(th, op, ins, site, regs)
            if nxt is None:
                refuse("reader", f"falls off the end of {label}")
            label = nxt

    def value(self, regs, a, ty):
        if isinstance(a, int):
            return Bits.wrap(a, WIDTH[ty])
        if a in regs:
            v = regs[a]
            if not isinstance(v, int):
                refuse("reader", f"{a} holds no integer")
            return v
        refuse("reader", f"{a} read before it is written")

    def addr(self, regs, m, ty="u32"):
        if m.base in regs:
            return self.value(regs, m.base, ty) + m.offset
        if m.base in self.symbols:
            return self.symbols[m.base] + m.offset
        refuse("reader", f"address base {m.base} read before it is written")

    def asynchronous(self, th, op, ins, site, regs):
        cta = th.cta
        if op.kind == "mbar_init":
            cta.init(th, self.addr(regs, op.args[0]), self.value(regs, op.args[1], "u32"))
        elif op.kind == "fence_init":
            pass                          # orders the init for the cluster; the CTA barrier orders it here
        elif op.kind == "mbar_arrive":
            state, m, tx = op.args
            cta.arrive(th, self.addr(regs, m), self.value(regs, tx, "u32") if tx else 0)
            if state != "_":
                regs[state] = _Opaque("mbarrier state token")
        elif op.kind == "tma_load":
            dst, ref, bar = op.args
            where = self.value(regs, ref.base, "u64")
            tmap = self.maps.get(where)
            if tmap is None:
                refuse("contract", f"TMA tensor map operand {where:#x} is not the generic address of a bound "
                                   "__grid_constant__ CUtensorMap parameter")
            if op.rank != len(tmap.dims):
                refuse("contract", f"{op.rank}d TMA on a rank-{len(tmap.dims)} tensor map")
            coords = tuple(Bits.signed(self.value(regs, c, "s32"), 32) for c in ref.coords)
            cta.tma(th, self.addr(regs, dst), tmap, coords, self.addr(regs, bar))
        elif op.kind == "elect":
            mask = self.value(regs, op.args[1], "u32")
            if mask != 0xFFFFFFFF:
                refuse("protocol", f"elect.sync with membermask {mask:#x}: only the whole warp is modelled")
            leader = yield ("elect", site)
            dst = op.args[0]
            regs[dst.reg] = leader
            regs[dst.pred] = int(th.tid % 32 == leader)
        elif op.kind == "cvta_param":
            v = self.value(regs, op.args[1], "u64")
            if not PARAM_BASE <= v < GENERIC_PARAM:
                refuse("reader", f"cvta.param of a non-parameter address: {ins}")
            regs[op.args[0]] = v - PARAM_BASE + GENERIC_PARAM
        else:
            refuse("reader", f"unhandled {op.kind}")

    def ordinary(self, th, ins, site, regs, dom, mem):
        try:
            stmt = lower_ptx.lower(ins)
        except Refused as e:
            refuse("reader", str(e))
        node = stmt.value
        if node.op == Op.BARRIER:
            yield ("bar", site)
            return
        if node.op in (Op.LOAD, Op.STORE):
            space, ty = node.arg[0], node.dtype
            m = node.src[0]
            if space == "param":
                if node.op != Op.LOAD or m.offset or m.base not in self.params:
                    refuse("reader", f"parameter access {ins}")
                regs[stmt.dst] = self.params[m.base]
                return
            if ty != "f32":
                refuse("reader", f"{ins}: only f32 data accesses are modelled")
            data = stmt.dst if node.op == Op.LOAD else node.src[1]
            regs_ = data.regs if isinstance(data, Vector) else (data,)
            base = self.addr(regs, m, "u64" if space == "global" else "u32")
            if isinstance(data, Vector) and base % (4 * len(regs_)):
                refuse("memory", f"misaligned vector access {ins}")
            if space == "shared":
                if node.op == Op.LOAD:
                    vals = [th.cta.load(th, base + 4 * i) for i in range(len(regs_))]
                    regs.update(zip(regs_, vals))
                else:
                    for i, r in enumerate(regs_):
                        th.cta.store(th, base + 4 * i, self.data(regs, r))
            elif space == "global":
                if node.op == Op.LOAD:
                    regs.update((r, self.global_load(th, base + 4 * i)) for i, r in enumerate(regs_))
                else:
                    for i, r in enumerate(regs_):
                        self.global_store(th, base + 4 * i, self.data(regs, r))
            else:
                refuse("reader", f"state space of {ins}")
            return
        if node.op not in (Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.MOD, Op.MIN, Op.MAX, Op.BITAND, Op.BITOR,
                           Op.BITXOR, Op.NOT, Op.SHL, Op.SHR, Op.FMA, Op.UNARY, Op.CMP, Op.WHERE, Op.CAST,
                           Op.BITCAST):
            refuse("reader", f"{node.op.value} is not modelled with TMA: {ins}")
        try:
            sem.execute(stmt, regs, dom, mem)
        except Refused as e:
            refuse("reader", f"{ins}: {e}")
        if False:
            yield

    def data(self, regs, r):
        if isinstance(r, tuple):
            return self.dom.fconst(r[1])
        if r not in regs:
            refuse("reader", f"{r} read before it is written")
        return regs[r]

    # the CTA scheduler ------------------------------------------------------------------------
    def cta(self, ctaid):
        cta = _Cta(self, ctaid)
        gens = [self.thread(th) for th in cta.threads]
        pending_send = [None] * cta.n

        def step(i):
            th = cta.threads[i]
            try:
                th.state, *th.info = gens[i].send(pending_send[i])
            except StopIteration:
                th.state, th.info = "done", None
            pending_send[i] = None

        for i in range(cta.n):
            step(i)
        while True:
            progressed = False
            for i, th in enumerate(cta.threads):
                if th.state == "run" or (th.state == "wait" and
                                         cta.barriers[th.info[0]].current_phase_parity != th.info[1]):
                    step(i)
                    progressed = True
            live = [t for t in cta.threads if t.state != "done"]
            if not live:
                break
            if all(t.state == "bar" for t in live):
                if len(live) != cta.n:
                    refuse("protocol", "bar.sync after some threads exited")
                if len({tuple(t.info) for t in live}) != 1:
                    refuse("protocol", "threads meet different bar.sync instructions")
                cta.bar_sync()
                for t in live:
                    t.state = "run"
                continue
            for w in range(0, cta.n, 32):
                lanes = cta.threads[w:w + 32]
                if all(t.state == "elect" for t in lanes) and len(lanes) == 32:
                    if len({tuple(t.info) for t in lanes}) != 1:
                        refuse("protocol", f"warp {w // 32} meets different elect.sync instructions")
                    leader = self.elect
                    for t in lanes:
                        pending_send[t.tid] = leader
                        t.state = "run"
                    progressed = True
            if progressed:
                continue
            if cta.complete_oldest():
                continue
            self.deadlock(cta, live)
        if cta.inflight:
            refuse("protocol", f"CTA {ctaid} exits with {len(cta.inflight)} TMA transfer(s) in flight")
        return cta

    def deadlock(self, cta, live):
        for b in cta.barriers.values():
            if b.pending_arrivals == 0 and b.expected_tx_bytes > b.issued_tx_bytes:
                refuse("protocol", f"deadlock: mbarrier {b.addr:#x} phase {b.phase} expects {b.expected_tx_bytes} "
                                   f"transaction bytes but only {b.issued_tx_bytes} were transferred "
                                   "(expect_tx byte count mismatch)")
        states = {}
        for t in live:
            states.setdefault((t.state, tuple(t.info)), []).append(t.tid)
        detail = "; ".join(f"{s}{info} x{len(tids)} (first {tids[0]})" for (s, info), tids in states.items())
        barriers = ", ".join(f"{b.addr:#x} phase {b.phase} state {b.state}" for b in cta.barriers.values())
        refuse("protocol", f"deadlock in CTA {cta.ctaid}: {detail}; barriers: {barriers}")

    def run(self):
        for z, y, x in itertools.product(*(range(g) for g in reversed(self.launch.grid))):
            self.cta((x, y, z))
        return self.stores


# --- claims ------------------------------------------------------------------------------------

ZERO = ("c", 0.0)


def _ieval(e, env):
    if isinstance(e, IConst):
        return e.value
    if isinstance(e, IVar):
        if e.name not in env:
            refuse("template", f"unbound index variable {e.name}")
        return env[e.name]
    if isinstance(e, IBin):
        a, b = _ieval(e.a, env), _ieval(e.b, env)
        if e.op == "+":
            return a + b
        if e.op == "*":
            return a * b
        if e.op in ("//", "%") and b > 0:
            return a // b if e.op == "//" else a % b
    refuse("template", f"index expression {e}")


def canon(e, env=None):
    """The value of a closed real term modulo associativity and commutativity of +, x + 0 = x,
    x * 0 = 0 * x = 0, -0 = 0 and sum[k:n](f) = f(0) + ... + f(n-1). Trusted."""
    env = env or {}
    leaves = []

    def walk(x, env):
        if isinstance(x, Add):
            walk(x.a, env)
            walk(x.b, env)
        elif isinstance(x, Sum):
            walk(x.init, env)
            n = x.size if isinstance(x.size, int) else _ieval(x.size, env)
            for v in range(n):
                walk(x.body, {**env, x.var: v})
        else:
            c = leaf(x, env)
            if c != ZERO:
                leaves.extend(c[1] if c[0] == "+" else (c,))

    def leaf(x, env):
        if isinstance(x, Const):
            return ("c", float(x.value))
        if isinstance(x, Read):
            return ("r", x.tensor, tuple(_ieval(i, env) for i in x.idx))
        if isinstance(x, Mul):
            a, b = canon(x.a, env), canon(x.b, env)
            return ZERO if ZERO in (a, b) else ("*", a, b)
        if isinstance(x, Neg):
            a = canon(x.a, env)
            return ZERO if a == ZERO else ("-", a)
        if isinstance(x, Fn):
            return ("fn", x.name, canon(x.a, env))
        refuse("template", f"term {type(x).__name__} outside the checked fragment")

    walk(e, env)
    if not leaves:
        return ZERO
    if len(leaves) == 1:
        return leaves[0]
    return ("+", tuple(sorted(leaves, key=repr)))


def subst_closed(e, env):
    """e with the index variables of `env` replaced by their numbers."""
    return core.subst(e, {k: IConst(v) for k, v in env.items()})


def check(template, elements, names):
    """Trusted: `template` (over the index variables `names`) instantiated at every element's
    coordinates has the element's executed value."""
    for coords, value in elements.items():
        env = dict(zip(names, coords))
        if canon(template, env) != canon(value):
            refuse("template", f"the proposed expression differs from the executed value at {coords}")


# untrusted proposer -------------------------------------------------------------------------

def _skeleton(x, slots):
    """x with every literal index replaced by a slot; the literals in order into `slots`."""
    if isinstance(x, Read):
        slots.extend(i.value for i in x.idx)
        return ("r", x.tensor, len(x.idx))
    if isinstance(x, Const):
        return ("c", x.value)
    if isinstance(x, Mul):
        return ("*", _skeleton(x.a, slots), _skeleton(x.b, slots))
    if isinstance(x, Neg):
        return ("-", _skeleton(x.a, slots))
    if isinstance(x, Fn):
        return ("fn", x.name, _skeleton(x.a, slots))
    raise ValueError(type(x).__name__)


def _rebuild(skel, slots):
    kind = skel[0]
    if kind == "r":
        return Read(skel[1], tuple(next(slots) for _ in range(skel[2])))
    if kind == "c":
        return Const(skel[1])
    if kind == "*":
        return Mul(_rebuild(skel[1], slots), _rebuild(skel[2], slots))
    if kind == "-":
        return Neg(_rebuild(skel[1], slots))
    return Fn(skel[1], _rebuild(skel[2], slots))


def _leaves(e):
    out = []

    def walk(x):
        if isinstance(x, Add):
            walk(x.a)
            walk(x.b)
        elif isinstance(x, Mul) and (canon(x.a) == ZERO or canon(x.b) == ZERO):
            pass
        elif not (isinstance(x, Const) and x.value == 0):
            out.append(x)
    walk(e)
    return out


def _items(e, min_sum):
    """One element's value as ordered items: ("leaf", skel, slots) or ("sum", skel, n,
    intercepts, slopes) for a group of same-shaped leaves whose literals are affine in a
    running index."""
    groups = {}
    for x in _leaves(e):
        slots = []
        skel = _skeleton(x, slots)
        groups.setdefault(skel, []).append(tuple(slots))
    items = []
    for skel in sorted(groups, key=repr):
        members = sorted(groups[skel])
        n = len(members)
        found = None
        if n >= min_sum:
            for s in range(len(members[0])):
                vals = sorted(m[s] for m in members)
                d = vals[1] - vals[0]
                if d and all(v == vals[0] + d * k for k, v in enumerate(vals)):
                    order = sorted(members, key=lambda m: m[s])
                    inter = order[0]
                    slope = tuple(order[1][j] - order[0][j] for j in range(len(inter)))
                    if all(m[j] == inter[j] + slope[j] * k for k, m in enumerate(order) for j in range(len(inter))):
                        found = ("sum", skel, n, inter, slope)
                        break
        if found:
            items.append(found)
        else:
            items.extend(("leaf", skel, m) for m in members)
    return items


def _affine(values, coords, names):
    """Fit value = c0 + sum c_d * coord_d over all points, or None."""
    origin = next((v for c, v in zip(coords, values) if not any(c)), None)
    if origin is None:
        return None
    coef = []
    for d in range(len(names)):
        unit = next((v for c, v in zip(coords, values) if c[d] == 1 and not any(c[:d] + c[d + 1:])), None)
        coef.append(0 if unit is None else unit - origin)
    if any(v != origin + sum(cd * x for cd, x in zip(coef, c)) for c, v in zip(coords, values)):
        return None
    return origin, tuple(coef)


def _iexpr(const, terms):
    e = None
    for coef, var in terms:
        if coef == 0:
            continue
        t = var if coef == 1 else IBin("*", IConst(coef), var)
        e = t if e is None else IBin("+", e, t)
    if e is None:
        return IConst(const)
    return e if const == 0 else IBin("+", e, IConst(const))


def propose(elements, names, tile=None, min_sum=4):
    """Untrusted: one expression over `names` for every element of a box, or None. Literal
    indices are fitted as affine functions of the coordinates; a sum is written as the kernel
    tiles it (`tile` terms per step), so the claim is not the spec verbatim."""
    coords = list(elements)
    per = [_items(elements[c], min_sum) for c in coords]
    shape = [tuple(it[:2] if it[0] == "leaf" else (it[0], it[1], it[2], it[4]) for it in items) for items in per]
    if len(set(shape)) != 1:
        return None
    vars_ = tuple(IVar(n) for n in names)
    out = []
    for j, item in enumerate(per[0]):
        width = len(item[2]) if item[0] == "leaf" else len(item[3])
        fits = []
        for s in range(width):
            vals = [items[j][2][s] if item[0] == "leaf" else items[j][3][s] for items in per]
            fit = _affine(vals, coords, names)
            if fit is None:
                return None
            fits.append(fit)
        if item[0] == "leaf":
            slots = iter(_iexpr(c0, zip(cs, vars_)) for c0, cs in fits)
            out.append(_rebuild(item[1], slots))
            continue
        _, skel, n, _, slope = item

        def body(k, base=0):
            return _rebuild(skel, iter(_iexpr(c0 + sl * base, [*zip(cs, vars_), *(((sl, k),) if sl else ())])
                                       for (c0, cs), sl in zip(fits, slope)))
        if tile and gcd(n, tile) > 1 and n > gcd(n, tile):
            # Bend splits a sum into equal tiles quickly and a ragged remainder slowly
            # (~40 s a claim at n = 56): tile at gcd(n, tile), e.g. 7 x 8 for a 16-wide K loop
            # over K = 56 whose last box is half zero-filled.
            tile = gcd(n, tile)
            q, r = divmod(n, tile)
            t, kk = IVar("t"), IVar("kk")
            # sum over tiles t of sum over kk of body(tile * t + kk): expand body(k) with k = tile*t + kk
            inner = _rebuild(skel, iter(_iexpr(c0, [*zip(cs, vars_), *(((sl * tile, t), (sl, kk)) if sl else ())])
                                        for (c0, cs), sl in zip(fits, slope)))
            out.append(Sum("t", q, Sum("kk", tile, inner)))
            if r:
                out.append(Sum("kr", r, body(IVar("kr"), q * tile)))
        else:
            out.append(Sum("k", n, body(IVar("k"))))
    if not out:
        return Const(0.0)
    e = out[0]
    for x in out[1:]:
        e = Add(e, x)
    return e


# --- verdict ------------------------------------------------------------------------------------

@dataclass
class Report:
    entry: str
    ok: bool = False
    stage: str = ""
    reason: str = ""
    claims: list = field(default_factory=list)       # claim names given to Bend
    derived: int = 0                                 # claims Bend derived (not accepted verbatim)
    identical: list = field(default_factory=list)
    stores: int = 0
    ctas: int = 0
    tmas: int = 0
    elect_runs: int = 1
    bend: object = None

    def __str__(self):
        if self.ok:
            return (f"{self.entry}: PROVED in Bend, {len(self.claims)} claims ({self.derived} derived), "
                    f"{self.stores} stores, {self.ctas} CTAs, {self.tmas} TMA transfers")
        return f"{self.entry}: REFUSED [{self.stage}] {self.reason}"


def _boxes(stores, out, shape):
    by_cta = {}
    for (name, index), (value, ctaid, _) in stores.items():
        if name == out:
            by_cta.setdefault(ctaid, {})[index] = value
    seen = sum(len(v) for v in by_cta.values())
    if seen != prod(shape):
        refuse("coverage", f"{out}: {seen} of {prod(shape)} elements stored")
    boxes = []
    for ctaid in sorted(by_cta, key=lambda c: c[::-1]):
        elems = by_cta[ctaid]
        lo = tuple(min(i[d] for i in elems) for d in range(len(shape)))
        hi = tuple(max(i[d] for i in elems) + 1 for d in range(len(shape)))
        if prod(h - l for l, h in zip(lo, hi)) != len(elems):
            refuse("coverage", f"CTA {ctaid}'s stores to {out} do not form a box")
        local = {tuple(i - l for i, l in zip(idx, lo)): v for idx, v in elems.items()}
        boxes.append((ctaid, lo, tuple(h - l for l, h in zip(lo, hi)), local))
    return boxes


def prove_claims(spec, out, boxes, tile, timeout):
    want_def = spec.get(out)
    names = tuple(f"u{d}" for d in range(len(want_def.shape)))
    wants, gots = [], []
    for ctaid, lo, extent, local in boxes:
        template = propose(local, names, tile)
        if template is None:
            refuse("template", f"no affine expression covers CTA {ctaid}'s stores to {out}")
        check(template, local, names)
        sub = {v: (IVar(n) if o == 0 else IBin("+", IVar(n), IConst(o))) for v, n, o in zip(want_def.vars, names, lo)}
        claim = f"{out}_cta_{'_'.join(map(str, ctaid))}"
        wants.append(Def(claim, names, extent, core.subst(want_def.body, sub)))
        gots.append(Def(claim, names, extent, template))
    a = Program(list(spec.inputs), [*(d for d in spec.defs if d.name != out), *wants], [d.name for d in wants])
    b = Program(list(spec.inputs), gots, [d.name for d in gots])
    os.environ["LEMMA_STRICT"] = "1"
    return prove.check(a, b, timeout=timeout), [d.name for d in wants]


def verify(text, launch, spec, *, tile=None, timeout=300, elect_lanes=(0, 31)):
    """Read, run and prove one launch of the PTX module `text` against `spec` (one output).
    Never raises for a refusal: the report says which stage refused and why."""
    rep = Report(launch.entry)
    try:
        try:
            kernels = read_module(text)
        except ptx.Unreadable as e:
            refuse("reader", f"unreadable PTX: {e}")
        if launch.entry not in kernels:
            refuse("reader", f"no entry {launch.entry}")
        kernel = kernels[launch.entry]
        if len(spec.outputs) != 1:
            refuse("contract", "one spec output per launch")
        runs = []
        for lane in elect_lanes:
            if not 0 <= lane < 32:
                refuse("contract", f"elect.sync lane {lane}")
            run = _Run(kernel, launch, spec, lane)
            runs.append(run.run())
            rep.tmas = run.tma_count
            if not run.has_elect:
                break
        rep.elect_runs = len(runs)
        if any(r.keys() != runs[0].keys() or any(canon(r[k][0]) != canon(runs[0][k][0]) for k in r)
               for r in runs[1:]):
            refuse("protocol", "the stored values depend on which lane elect.sync elects")
        stores = runs[0]
        out = spec.outputs[0]
        shape = spec.get(out).shape
        boxes = _boxes(stores, out, shape)
        rep.stores, rep.ctas = len(stores), prod(launch.grid)
        result, rep.claims = prove_claims(spec, out, boxes, tile, timeout)
        rep.bend, rep.identical = result, list(result.identical or [])
        if not (result.ok and result.claim):
            refuse("bend", result.reason)
        rep.derived = len([c for c in rep.claims if c not in rep.identical])
        rep.ok = True
    except TmaRefused as e:
        rep.stage, rep.reason = e.stage, e.reason
    except Refused as e:                  # a decoding or domain refusal outside a thread
        rep.stage, rep.reason = "reader", str(e)
    return rep


# --- NVRTC --------------------------------------------------------------------------------------

def compile_sm90(source, name="tma.cu"):
    """PTX for `compute_90` from NVRTC, as Lemma loads it (no GPU needed)."""
    from pathlib import Path
    import cupy
    from cupy.cuda import nvrtc
    options = ["--std=c++17", "--gpu-architecture=compute_90"]
    if cupy.cuda.get_cuda_path():
        options.append("-I" + str(Path(cupy.cuda.get_cuda_path()) / "include"))
    program = nvrtc.createProgram(source, name, (), ())
    try:
        nvrtc.compileProgram(program, options)
        return nvrtc.getPTX(program).decode().removesuffix("\0")
    except nvrtc.NVRTCError as exc:
        raise RuntimeError(nvrtc.getProgramLog(program).strip() or str(exc)) from exc
    finally:
        nvrtc.destroyProgram(program)
