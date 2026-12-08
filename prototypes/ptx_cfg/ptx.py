"""PTX as nvcc wrote it, read literally: a kernel is basic blocks of instructions and jumps.

Nothing here knows what an instruction means (that is `sem.py`) or what a loop is: a
block ends at a label, a branch or `ret`, and its successors are the branch target and,
unless the block ends in an unconditional jump or `ret`, the block after it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import prod


class Unreadable(Exception):
    pass


@dataclass(frozen=True)
class Mem:
    """`[base+offset]`: base is a register or a symbol (shared memory, a parameter)."""
    base: str
    offset: int


@dataclass(frozen=True)
class Vector:
    """Registers in PTX vector order (low word first for mov)."""
    regs: tuple[str, ...]


@dataclass(frozen=True)
class Pair:
    """`%r|%p`: a value register and a predicate register, the two destinations of
    `shfl.sync` (the predicate says whether the source lane was in range)."""
    reg: str
    pred: str


@dataclass(frozen=True)
class TensorRef:
    """`[%rd, {%r1, %r2}]`: a tensor-map address and its coordinates, innermost first
    (the source operand of `cp.async.bulk.tensor`). The reader gives no meaning to it."""
    base: str
    coords: tuple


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
    maxntid: tuple[int, ...] = ()
    shared_align: dict[str, int] = field(default_factory=dict)
    reg_types: dict[str, str] = field(default_factory=dict)
    ptr_align: dict[str, int] = field(default_factory=dict)
    version: str | None = None
    target: str | None = None
    aggregates: dict[str, tuple[int, int]] = field(default_factory=dict)  # bytes, alignment
    extern_shared: dict[str, int] = field(default_factory=dict)  # symbol -> alignment
    minnctapersm: int | None = None

    def check_block(self, block):
        if not 1 <= len(block) <= 3 or min(block) < 1:
            raise Unreadable(f"invalid block {block}")
        if self.maxntid and prod(block) > prod(self.maxntid):
            raise Unreadable(f"block {block} outside .maxntid {self.maxntid}")


_ENTRY = re.compile(r"\.entry\s+(\w+)\s*\(([^()]*)\)\s*"
                    r"(?:\.maxntid\s+(\d+(?:\s*,\s*\d+){0,2})\s*)?(?:\.minnctapersm\s+([1-9]\d*)\s*)?\{(.*)\}\s*\Z", re.S)
_PRELUDE = re.compile(r"\s*(?:\.version\s+(?P<version>\d+\.\d+)\s+\.target\s+(?P<target>sm_\w+)\s+\.address_size\s+64\s+)?"
                      r"(?:\.extern\s+\.shared\s+\.align\s+(?P<align>\d+)\s+\.b8\s+(?P<extern>\w+)\[\];\s*)?"
                      r"(?:\.visible\s+)?")
_PARAM = re.compile(r"\.param\s+\.(\w+)(?:\s+(\.ptr))?(?:\s+\.align\s+(\d+))?\s+(\w+)")
_SHARED = re.compile(r"\.shared\s+\.align\s+(\d+)\s+\.b8\s+([\w$]+)\[(\d+)\]")
# A scalar in shared memory: one element of a 32-bit type, read as a one-element array.
_SHARED_SCALAR = re.compile(r"\.shared\s+\.align\s+(\d+)\s+\.(?:f32|b32|u32|s32)\s+([\w$]+)")
_REG = re.compile(r"\.reg\s+\.(\w+)\s+(%\w+)(?:<(\d+)>)?")
# `::` joins qualifier parts (`.shared::cta`, `.mbarrier::complete_tx::bytes`); each
# dot-separated token keeps them, so no existing opcode spelling changes.
_INSTR = re.compile(r"(?:@(!?)(%\w+)\s+)?([a-z]\w*(?:\.\w+(?:::\w+)*)*)\s*(.*)")


def _alignment(token):
    n = int(token or 1)
    if n < 1 or n & (n - 1):
        raise Unreadable(f"invalid alignment {n}")
    return n


def _operand(s: str):
    s = s.strip()
    if s.startswith("{"):
        # `_` is the sink: that element of a destination vector is discarded
        if not re.fullmatch(r"\{\s*(?:%\w+|_)(?:\s*,\s*(?:%\w+|_))+\s*\}", s):
            raise Unreadable(f"vector {s}")
        return Vector(tuple(re.findall(r"%\w+|(?<![\w%])_(?!\w)", s)))
    if s.startswith("[") and (m := re.fullmatch(r"\[\s*(%\w+)\s*,\s*\{([^{}]*)\}\s*\]", s)):
        coords = tuple(_operand(c) for c in m[2].split(","))
        if not all(isinstance(c, (str, int)) for c in coords):
            raise Unreadable(f"tensor coordinates {s}")
        return TensorRef(m[1], coords)
    if s.startswith("["):
        m = re.fullmatch(r"\[([%\w$]+)(?:\+(-?\d+))?\]", s.replace(" ", ""))
        if not m:
            raise Unreadable(f"address {s}")
        return Mem(m.group(1), int(m.group(2) or 0))
    if m := re.fullmatch(r"(%\w+)\|(%\w+)", s):
        return Pair(m[1], m[2])
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"0[fF][0-9a-fA-F]{8}", s):
        return ("f32", int(s[2:], 16))
    if re.fullmatch(r"0[dD][0-9a-fA-F]{16}", s):
        return ("f64", int(s[2:], 16))
    if re.fullmatch(r"[%$]?[\w.]+", s):
        return s
    raise Unreadable(f"operand {s}")


def read_instruction(stmt: str) -> Instr:
    m = _INSTR.fullmatch(stmt)
    if not m:
        raise Unreadable(stmt)
    neg, guard, op, rest = m.groups()
    # split at commas outside {} and [] (a tensor operand `[%rd, {%r1, %r2}]` holds both)
    args = tuple(_operand(a) for a in re.split(r",(?![^{}]*\})(?![^\[\]]*\])", rest)) if rest else ()
    if any(isinstance(a, Vector) and "_" in a.regs for a in args[1:]) or (
            args and isinstance(args[0], Vector) and "_" in args[0].regs and op.split(".")[0] != "mov"):
        raise Unreadable(f"the sink `_` stands only in a destination vector of mov: {stmt}")
    if any(isinstance(a, Pair) for a in args[1:]):
        raise Unreadable(f"a d|p pair is a destination only: {stmt}")
    ins = Instr(tuple(op.split(".")), args, guard, neg == "!", stmt)
    if ins.op[0] == "bra" and (op not in ("bra", "bra.uni") or len(args) != 1 or not isinstance(args[0], str)):
        raise Unreadable(stmt)
    if ins.op[0] in ("ret", "exit") and (guard or args or len(ins.op) != 1):
        raise Unreadable(stmt)
    return ins


_ENTRY_START = re.compile(r"(?:\.visible\s+)?\.entry\b")


def _entries(text: str):
    """The module prelude and each `.entry` as its own text, split at brace depth zero.
    Only whitespace and `.visible` may stand between entries."""
    starts = [m.start() for m in _ENTRY_START.finditer(text)]
    if not starts:
        raise Unreadable("expected one supported .entry")
    chunks, pos = [], starts[0]
    prelude = text[:pos]
    while pos < len(text):
        m = _ENTRY_START.match(text, pos)
        if not m:
            raise Unreadable(f"unsupported module text {text[pos:pos + 40]!r}")
        brace = text.find("{", m.end())
        if brace < 0:
            raise Unreadable("entry without a body")
        depth, i = 0, brace
        for i in range(brace, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                break
        else:
            raise Unreadable("unterminated entry")
        chunks.append(text[m.end() - len(".entry"):i + 1])
        pos = i + 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
    return prelude, chunks


def read_module(text: str) -> dict[str, Kernel]:
    """Every `.entry` of a module, by name, in text order. Each kernel is read exactly as
    `read` reads a single-entry module, with the module's shared prelude."""
    text = re.sub(r"//[^\n]*", "", text)
    prelude, chunks = _entries(text)
    out = {}
    for chunk in chunks:
        kernel = _read_entry(prelude + ".visible " + chunk)
        if kernel.name in out:
            raise Unreadable(f"duplicate entry {kernel.name}")
        out[kernel.name] = kernel
    return out


def read(text: str, entry: str | None = None) -> Kernel:
    """One kernel. Without `entry` the module must have exactly one."""
    kernels = read_module(text)
    if entry is None:
        if len(kernels) != 1:
            raise Unreadable("expected one supported .entry")
        return next(iter(kernels.values()))
    if entry not in kernels:
        raise Unreadable(f"no .entry {entry}")
    return kernels[entry]


def _read_entry(text: str) -> Kernel:
    entry = _ENTRY.search(text)
    if len(re.findall(r"\.entry\b", text)) != 1 or not entry:
        raise Unreadable("expected one supported .entry")
    header = _PRELUDE.fullmatch(text[:entry.start()])
    if not header:
        raise Unreadable("unsupported module header")
    name, params, maxntid, minncta, body = entry.groups()
    kernel = Kernel(name, [], {}, {}, "")
    kernel.version, kernel.target = header["version"], header["target"]
    if header["extern"]:
        kernel.extern_shared[header["extern"]] = _alignment(header["align"])
    kernel.minnctapersm = int(minncta) if minncta else None
    if maxntid:
        kernel.maxntid = tuple(map(int, maxntid.split(",")))
    for decl in params.split(",") if params.strip() else ():
        agg = re.fullmatch(r"\.param\s+\.align\s+(\d+)\s+\.b8\s+(\w+)\[([1-9]\d*)\]", decl.strip())
        if agg:
            kernel.aggregates[agg[2]] = int(agg[3]), _alignment(agg[1])
            kernel.params.append((agg[2], "b8[]"))
            continue
        m = _PARAM.fullmatch(decl.strip())
        if not m:
            raise Unreadable(f"parameter {decl.strip()}")
        ty, ptr, align, param = m.groups()
        alignment = _alignment(align)
        kernel.params.append((param, ty))
        if ptr:
            kernel.ptr_align[param] = alignment
    if len(dict(kernel.params)) != len(kernel.params):
        raise Unreadable("duplicate parameter")
    # nvcc puts individual inline-asm instructions in private scopes. Unwrap only
    # a single instruction without declarations, nested scopes or labels.
    body = re.sub(r"(?m)^[ \t]*\{\s*([a-z][\w.]*[ \t]+[^{};:\n]+;)\s*\}[ \t]*$", r"\1", body)
    label, instrs, order = "%entry", [], []

    def close(next_label):
        nonlocal label, instrs
        if label in kernel.blocks:
            raise Unreadable(f"duplicate label {label}")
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
        if not stmt or stmt == '.pragma "nounroll"':
            continue
        if m := _REG.fullmatch(stmt):
            ty, prefix, count = m.groups()
            names = (f"{prefix}{i}" for i in range(int(count))) if count else (prefix,)
            for reg in names:
                if reg in kernel.reg_types:
                    raise Unreadable(f"duplicate register {reg}")
                kernel.reg_types[reg] = ty
            continue
        if stmt.startswith(".shared"):
            m = _SHARED.fullmatch(stmt)
            scalar = _SHARED_SCALAR.fullmatch(stmt)
            if not (m or scalar):
                raise Unreadable(stmt)
            m = m or scalar
            if m[2] in kernel.shared or m[2] in kernel.extern_shared:
                raise Unreadable(stmt)
            kernel.shared[m[2]] = int(m[3]) if m is not scalar else 4
            kernel.shared_align[m[2]] = _alignment(m[1])
            continue
        ins = read_instruction(stmt)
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
