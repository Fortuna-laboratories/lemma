"""Spin-waits on a flag (multi-GPU step 2, MULTI_GPU_STEP2.md): recognized on the CFG.

A wait region is one of two shapes, as NVRTC emits them for an inline-asm acquire:

* **Loop only.** A block H that loops on itself and holds exactly

      ld.acquire.sys.global.u32 r, [a]
      setp.ne.{s32,u32,b32} p, r, v          (or setp.eq p, r, v and @!p)
      @p bra H

  and is entered from one other block. It is left to its fall-through block X.
* **Load, then loop.** The block that falls into such an H ends with the same acquire of
  the same address, `setp.eq p0, r0, v` (or `setp.ne` and `@!p0`) with the same v, and
  `@p0 bra X`, the very block H is left to. The region then starts at that first acquire.

`a` (its base register) and `v` (an immediate or a register) are not written in the
region. The region is not a counted loop: the symbolic explorer runs it as one step
(`symbolic.explore`), the cutpoint's summary. Every register it does not write keeps its
value, it stores nothing and makes no barrier, and it is left only to X, on an edge taken
when the acquire just executed read v. The registers it writes are unavailable after it.
Partial correctness: a run that spins forever proves nothing and claims nothing.

A self-loop block that spins on any other load (`ld.volatile`, `ld.relaxed`, a `.cta` or
`.gpu` acquire), or that leaves on another condition, is a bad wait: the explorer refuses
it with the reason when it reaches it. Wait heads, good or bad, are not cycle heads for the
VC (`vc._cycle_heads`) or loops for the proposer (`infer_loops.natural_loops`).
"""
from __future__ import annotations

from dataclasses import dataclass

from .ptx import Mem

_TYPES = ("u32", "b32", "s32")
ACQUIRE = ("ld", "acquire", "sys", "global")


@dataclass(frozen=True)
class Wait:
    head: str                  # H, the block that loops on itself
    exit: str                  # X, the block the region is left to
    address: Mem               # [a], read by every acquire of the region
    value: object              # v: an int (its 32-bit pattern) or a register
    written: frozenset         # the registers the region writes (unavailable after it)
    first: tuple | None = None  # (block, index of its acquire): the load before the loop
    load: str = ""             # the acquire, as written (diagnostics)


@dataclass(frozen=True)
class Bad:
    head: str
    address: Mem | None        # what it reads, when it reads one address
    why: str                   # the reason, without the buffer's name


@dataclass(frozen=True)
class Regions:
    heads: dict                # H -> Wait (both shapes)
    firsts: dict               # (block, index) -> Wait (the load-then-loop shape)
    bad: dict                  # H -> Bad

    def all_heads(self) -> set:
        return set(self.heads) | set(self.bad)


def _load(ins):
    """(destination, address, op) of a 32-bit integer global load of one register, or None."""
    if ins.op[0] != "ld" or ins.op[-1] not in _TYPES or "global" not in ins.op or ins.guard:
        return None
    if len(ins.args) != 2 or not isinstance(ins.args[0], str) or not isinstance(ins.args[1], Mem):
        return None
    return ins.args[0], ins.args[1], ".".join(ins.op)


def _value(v):
    """v of `setp r, v` as the region keeps it: a register, or an immediate's 32-bit pattern."""
    if isinstance(v, int):
        return v & 0xFFFFFFFF
    return v if isinstance(v, str) and v.startswith("%") else None


def _test(setp, bra, r, taken_on_equal):
    """The value v of `setp p, r, v; @p bra` when the jump is taken exactly when r != v
    (taken_on_equal False: the jump goes round the wait) or exactly when r == v (True: the
    jump leaves it), else None."""
    if setp.op[0] != "setp" or len(setp.op) != 3 or setp.op[2] not in _TYPES or setp.guard:
        return None
    if len(setp.args) != 3 or setp.args[1] != r or bra.guard != setp.args[0]:
        return None
    v = _value(setp.args[2])
    if v is None or v == r:
        return None
    taken_on_ne = (setp.op[1] == "ne") != bra.negated if setp.op[1] in ("ne", "eq") else None
    if taken_on_ne is None or taken_on_ne == taken_on_equal:
        return None
    return v


def find(kernel) -> Regions:
    """The wait regions of `kernel`, and its bad waits."""
    heads, firsts, bad = {}, {}, {}
    preds = {}
    for label, b in kernel.blocks.items():
        for s in b.succ:
            preds.setdefault(s, []).append(label)
    for label, b in kernel.blocks.items():
        if label not in b.succ:
            continue
        loads = [(i, x) for i, x in enumerate(b.instrs) if x.op[0] == "ld"]
        strong = [x for _, x in loads if len(x.op) > 1 and x.op[1] in ("acquire", "relaxed", "volatile")]
        if not strong:
            continue                     # no flag load: an ordinary loop, the VC's business
        if len(b.instrs) != 3 or len(loads) != 1 or loads[0][0] != 0:
            bad[label] = Bad(label, None, f"a spin-wait at {label} that is not `ld.acquire.sys.global.u32 r, [a]; "
                                          f"setp.ne r, v; @p bra {label}` alone")
            continue
        ld, setp, bra = b.instrs
        got = _load(ld)
        if got is None:
            bad[label] = Bad(label, None, f"the spin-wait at {label} loads with {'.'.join(ld.op)}")
            continue
        r, address, op = got
        if ld.op[:-1] != ACQUIRE:
            scope = next((s for s in ("cta", "gpu") if s in ld.op), None)
            why = f"reads it with {op}, not ld.acquire.sys"
            if scope:
                why += f" (scope .{scope} does not hold the peer GPU)"
            bad[label] = Bad(label, address, f"the spin-wait at {label} {why}")
            continue
        if bra.op[0] != "bra" or not bra.args or bra.args[0] != label or len(b.succ) != 2 or b.succ[0] != label:
            bad[label] = Bad(label, address, f"the spin-wait at {label} does not jump back to itself")
            continue
        v = _test(setp, bra, r, taken_on_equal=False)
        if v is None or address.base in (r, setp.args[0]):
            bad[label] = Bad(label, address, f"the spin-wait at {label} leaves on a condition other than the "
                                             "flag reading v (`setp.ne r, v; @p bra` back to it)")
            continue
        others = [p for p in preds.get(label, ()) if p != label]
        if len(others) != 1 or label == kernel.entry:
            bad[label] = Bad(label, address, f"the spin-wait at {label} is entered from {len(others)} blocks, "
                                             "not one")
            continue
        exit_ = b.succ[1]
        written = {r, setp.args[0]}
        w = Wait(label, exit_, address, v, frozenset(written), None, ld.text)
        # load, then loop: the block before falls into H after the same acquire
        before = kernel.blocks[others[0]]
        tail = before.instrs[-3:]
        if (len(tail) == 3 and len(before.succ) == 2 and before.succ[1] == label and before.succ[0] == exit_
                and tail[2].op[0] == "bra" and tail[2].args and tail[2].args[0] == exit_
                and _load(tail[0]) is not None and tail[0].op[:-1] == ACQUIRE):
            r0, a0, _ = _load(tail[0])
            v0 = _test(tail[1], tail[2], r0, taken_on_equal=True)
            if a0 == address and v0 == v and not {r0, tail[1].args[0]} & {address.base, v}:
                w = Wait(label, exit_, address, v, frozenset(written | {r0, tail[1].args[0]}),
                         (before.label, len(before.instrs) - 3), ld.text)
                firsts[w.first] = w
        if v in w.written:
            bad[label] = Bad(label, address, f"the spin-wait at {label} compares with {v}, which it writes")
            firsts.pop(w.first, None)
            continue
        heads[label] = w
    return Regions(heads, firsts, bad)
