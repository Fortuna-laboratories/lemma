"""Check Scacchi's one-board 9x9 bf16 launch against an ordered word-level spec.

The claim is equality of operation trees for arbitrary input words and arbitrary
observation bytes. Floating instructions have the same opaque interpretation
on both sides. Input buffers are immutable, aligned and disjoint from outputs.
"""
import argparse
from collections import Counter
from functools import cache, partial
from pathlib import Path

import ptx
import vc
from bounded import Address, Words
from sem import Refused


PTX = Path(__file__).parent / "k/stem_kernel.ptx"
SIDE, CH, BLOCK, GRID = 9, 128, 256, 6
ROWS = SIDE * SIDE
WEIGHTS = 36 * CH
ABI = ("obs", "w", "vec", "rows", "side", "cells", "xo", "zo", "zq", "qinv", "d_boards")
# Bytes accessible and base alignment, both part of the launch contract.
BUFFERS = {"obs": (ROWS * 4, 4), "w": (WEIGHTS * 2, 2), "vec": (52 * CH * 4, 4),
           "xo": (ROWS * CH * 2, 16), "zo": (ROWS * CH * 2, 16)}


def output(term, row, n):
    """Spec in tensor coordinates. Keep every PTX rounding point and the +0 initial value."""
    y, x = divmod(row, SIDE)
    acc = 0  # binary32 positive-zero bits
    for tap in range(9):
        dy, dx = divmod(tap, 3)
        yy, xx = y + dy - 1, x + dx - 1
        if 0 <= yy < SIDE and 0 <= xx < SIDE:
            for c in range(4):
                zero = term("byte-zero", "obs", (yy * SIDE + xx) * 4 + c)
                weight = term("cvt.f32.bf16", term("w", n * 36 + tap * 4 + c))
                acc = term("if", zero, acc, term("add.f32", weight, acc))

    def bf(v):
        return term("cvt.f32.bf16", term("cvt.rn.bf16.f32", v))

    v = bf(term("add.f32", bf(acc), term("vec", n)))
    centered = term("sub.f32", v, term("vec", CH + n))
    bn = bf(term("fma.rn.f32", centered, term("vec", 2 * CH + n), term("vec", 3 * CH + n)))
    return term("cvt.rn.bf16.f32", v), term("cvt.rn.bf16.f32", term("max.f32", bn, 0))


class Tile:
    """Shared stores up to the barrier, then shared reads and disjoint global outputs."""
    scalar_types = ("b16", "b32")

    def __init__(self, kernel, written):
        self.written = written
        self.dom = Words()
        self.expected = cache(partial(output, self.dom.term))
        self.ws, = kernel.shared
        self.phase = 0
        self.shared = {}
        self.ids = {}
        values = {buf: Address("generic", buf) for buf in BUFFERS}
        values.update(rows=ROWS, side=SIDE, cells=ROWS, zq=0, qinv=0, d_boards=0)
        self.params = {p: values[name] for (p, _), name in zip(kernel.params, ABI, strict=True)}

    def special(self, reg):
        return self.ids[reg]

    def symbols(self):
        return (self.ws,)

    def symbol(self, name):
        return Address("shared", name)

    def param(self, name):
        return self.params[name]

    def cvta(self, op, ptr):
        if not isinstance(ptr, Address) or ptr.space != "generic":
            raise Refused("cvta.to.global needs a global buffer parameter")
        return Address("global", ptr.buf, ptr.offset)

    def address(self, space, ptr, offset, size):
        if not isinstance(ptr, Address) or ptr.space != space:
            raise Refused(f"invalid {space} address")
        length, align = (4 * WEIGHTS, 16) if space == "shared" else BUFFERS[ptr.buf]
        start = ptr.offset + offset
        if align % size or start % size or start < 0 or start + size > length:
            raise Refused(f"{ptr.buf}: misaligned or out-of-bounds {size}-byte access at {start}")
        return ptr.buf, start

    def load(self, space, ptr, offset, ins):
        size = 2 if ins.op[-1] == "b16" else 4
        buf, start = self.address(space, ptr, offset, size)
        if (buf, size) == ("w", 2):
            return self.dom.term("w", start // 2)
        if (buf, size) == ("vec", 4):
            return self.dom.term("vec", start // 4)
        if (buf, size) == ("obs", 4):
            return self.dom.term("bytes", buf, start)
        raise Refused(f"unsupported {size}-byte read of {buf}")

    def store(self, space, ptr, offset, value, ins):
        buf, start = self.address(space, ptr, offset, 4)
        if buf != self.ws or self.phase or start in self.shared:
            raise Refused(f"unexpected or duplicate shared store at {start}")
        self.shared[start] = value

    def seal(self):
        for k in range(36):
            for n in range(CH):
                value = self.dom.term("cvt.f32.bf16", self.dom.term("w", n * 36 + k))
                if self.shared.get(4 * (k * CH + n)) is not value:
                    raise Refused(f"shared tile differs at tap/channel index {k}, output channel {n}")
        self.phase = 1

    def vector_access(self, ins, regs, ptr, offset):
        buf, start = self.address(ins.op[1], ptr, offset, 16)
        if not self.phase:
            raise Refused("vector access before CTA barrier")
        if ins.op[0] == "ld":
            if buf != self.ws:
                raise Refused("vector load outside the shared tile")
            for i, r in enumerate(ins.args[0].regs):
                regs[r] = self.shared[start + i * 4]
        else:
            if buf not in ("xo", "zo"):
                raise Refused(f"store to {buf}")
            for i, r in enumerate(ins.args[1].regs):
                pair = regs[r]
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise Refused("output word is not a packed bf16 pair")
                for j, value in enumerate(pair):
                    element = start // 2 + i * 2 + j
                    row, n = divmod(element, CH)
                    xo, zo = self.expected(row, n)
                    if value is not (xo if buf == "xo" else zo):
                        raise Refused(f"{buf}[{row},{n}] differs from the ordered stem expression")
                    if element in self.written[buf]:
                        raise Refused(f"second writer to {buf}[{row},{n}]")
                    self.written[buf].add(element)


def verify(kernel, *, grid_x=GRID):
    types = ["u32" if name in ("rows", "side", "cells") else "u64" for name in ABI]
    if [ty for _, ty in kernel.params] != types or len(dict(kernel.params)) != len(ABI):
        raise Refused("stem parameter ABI")
    for (param, ty), name in zip(kernel.params, ABI):
        align = kernel.ptr_align.get(param)
        if (align is not None) != (ty == "u64"):
            raise Refused(f"stem pointer ABI for {name}")
        if name in BUFFERS and BUFFERS[name][1] % align:
            raise Refused(f"stem pointer alignment for {name}")
    if list(kernel.shared.values()) != [WEIGHTS * 4]:
        raise Refused("stem shared tile size")
    if next(iter(kernel.shared_align.values())) % 16:
        raise Refused("shared tile needs 16-byte alignment")

    written = {"xo": set(), "zo": set()}
    reached = vc.verify_one_barrier(kernel, grid_x=grid_x, block_x=BLOCK, make_mem=lambda: Tile(kernel, written))
    for buf, elements in written.items():
        if len(elements) != ROWS * CH:
            raise Refused(f"{buf}: {ROWS * CH - len(elements)} bf16 elements unwritten")
    return reached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", nargs="?", type=Path, default=PTX)
    parser.add_argument("--grid", type=int, choices=(4, 6), default=GRID,
                        help="CTAs selected by Scacchi's SM cap (default 6)")
    parser.add_argument("--inventory", action="store_true", help="count every static opcode in the entry")
    args = parser.parse_args()
    try:
        kernel = ptx.read(args.ptx.read_text())
        if args.inventory:
            counts = Counter(".".join(i.op) for b in kernel.blocks.values() for i in b.instrs)
            print(f"{len(kernel.blocks)} blocks, {counts.total()} instructions, {len(counts)} opcode forms")
            for op, count in sorted(counts.items()):
                print(f"{op:32s} {count}")
        else:
            reached = verify(kernel, grid_x=args.grid)
            print(f"Checked {len(reached)}/{len(kernel.blocks)} blocks at {args.grid} CTAs x {BLOCK} threads.")
            print(f"Each CTA staged {WEIGHTS} weights at barrier 0. "
                  f"All {ROWS * CH} bf16 elements of each of xo and zo match the ordered PTX expressions, "
                  "one writer each.")
    except (ptx.Unreadable, Refused, KeyError) as exc:
        parser.exit(1, f"refused: {exc}\n")


if __name__ == "__main__":
    main()
