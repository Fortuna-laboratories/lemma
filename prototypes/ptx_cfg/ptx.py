"""PTX as nvcc wrote it, read literally: a kernel is basic blocks of instructions and jumps.

Nothing here knows what an instruction means (that is `sem.py`) or what a loop is: a
block ends at a label, a branch or `ret`, and its successors are the branch target and,
unless the block ends in an unconditional jump or `ret`, the block after it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


class Unreadable(Exception):
    pass


@dataclass(frozen=True)
class Mem:
    """`[base+offset]`: base is a register or a symbol (shared memory, a parameter)."""
    base: str
    offset: int


@dataclass(frozen=True)
class Instr:
    op: tuple[str, ...]            # "add.s64" -> ("add", "s64")
    args: tuple                    # registers and symbols as str, immediates as int, float bits as ("f32", bits), Mem
    guard: str | None = None       # "@%p1" -> "%p1"
    negated: bool = False          # "@!%p1"
    text: str = ""

    def __str__(self):
        return self.text


@dataclass
class Block:
    label: str
    instrs: list[Instr]
    succ: list[str] = field(default_factory=list)


@dataclass
class Kernel:
    name: str
    params: list[tuple[str, str]]          # (name, type)
    shared: dict[str, int]                 # symbol -> bytes
    blocks: dict[str, Block]               # in text order
    entry: str


_ENTRY = re.compile(r"\.entry\s+(\w+)\s*\((.*?)\)\s*\{(.*)\}", re.S)
_PARAM = re.compile(r"\.param\s+\.(\w+)(?:\s+\.ptr)?(?:\s+\.align\s+\d+)?\s+(\w+)")
_SHARED = re.compile(r"\.shared\s+\.align\s+\d+\s+\.b8\s+(\w+)\[(\d+)\]")
_INSTR = re.compile(r"(?:@(!?)(%\w+)\s+)?([\w.]+)\s*(.*)")


def _operand(s: str):
    s = s.strip()
    if s.startswith("["):
        inner = s[1:-1].replace(" ", "")
        m = re.fullmatch(r"([%\w$]+)(?:\+(-?\d+))?", inner)
        if not m:
            raise Unreadable(f"address {s}")
        return Mem(m.group(1), int(m.group(2) or 0))
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"0[fF][0-9a-fA-F]{8}", s):
        return ("f32", int(s[2:], 16))
    if re.fullmatch(r"[%$]?[\w.]+", s):
        return s
    raise Unreadable(f"operand {s}")


def read(text: str) -> Kernel:
    text = re.sub(r"//[^\n]*", "", text)
    entries = _ENTRY.findall(text)
    if len(entries) != 1:
        raise Unreadable("one .entry per module")
    name, params, body = entries[0]
    kernel = Kernel(name, [(p, t) for t, p in _PARAM.findall(params)], {}, {}, "")
    label, instrs, order = "%entry", [], []

    def close(next_label):
        nonlocal label, instrs
        if instrs or label == "%entry":
            kernel.blocks[label] = Block(label, instrs)
            order.append(label)
        elif label is not None and label.startswith("$"):   # two labels in a row: an empty block falls through
            kernel.blocks[label] = Block(label, [])
            order.append(label)
        label, instrs = next_label, []

    for stmt in re.split(r";|\n", body):
        stmt = stmt.strip()
        while (m := re.match(r"(\$\w+):\s*", stmt)):
            close(m.group(1))
            stmt = stmt[m.end():]
        if not stmt or stmt.startswith(".pragma"):
            continue
        if stmt.startswith(".reg") or stmt.startswith(".local"):
            if stmt.startswith(".local"):
                raise Unreadable("local memory")
            continue
        if stmt.startswith(".shared"):
            m = _SHARED.fullmatch(stmt)
            if not m:
                raise Unreadable(stmt)
            kernel.shared[m.group(1)] = int(m.group(2))
            continue
        m = _INSTR.fullmatch(stmt)
        if not m:
            raise Unreadable(stmt)
        neg, guard, op, rest = m.groups()
        args = tuple(_operand(a) for a in re.split(r",(?![^\[]*\])", rest) if a.strip()) if rest.strip() else ()
        ins = Instr(tuple(op.split(".")), args, guard, neg == "!", stmt)
        instrs.append(ins)
        if ins.op[0] in ("bra", "ret", "exit"):
            close(f"%after{len(order)}")
    close(None)

    kernel.entry = order[0]
    for i, lab in enumerate(order):
        b = kernel.blocks[lab]
        last = b.instrs[-1] if b.instrs else None
        if last and last.op[0] == "bra":
            b.succ.append(last.args[0])
            if last.guard is None:
                continue
        if last and last.op[0] in ("ret", "exit") and last.guard is None:
            continue
        if i + 1 < len(order):
            b.succ.append(order[i + 1])
        else:
            raise Unreadable("falls off the end")
    for b in kernel.blocks.values():
        for s in b.succ:
            if s not in kernel.blocks:
                raise Unreadable(f"jump to {s}")
    # drop empty fall-through blocks made after a terminator that nothing jumps to
    targets = {s for b in kernel.blocks.values() for s in b.succ} | {kernel.entry}
    kernel.blocks = {k: v for k, v in kernel.blocks.items() if k in targets}
    return kernel
