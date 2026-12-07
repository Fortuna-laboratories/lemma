"""Check Scacchi's one-board 9x9 bf16 launch against Lemma's traced binary-image stem.

The word check preserves every rounding point for arbitrary observation bytes.
The tensor claim assumes binary observations and interprets floats over the reals.
Input buffers are immutable, aligned and disjoint from outputs.
"""
import argparse
import hashlib
from collections import Counter
from functools import cache, partial
from pathlib import Path

import ptx
import stem_claim
import wordproof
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

    def __init__(self, kernel, written, stores, proofs):
        self.written = written
        self.stores = stores
        self.lift = stores.lifter()
        self.dom = Words(proofs)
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
        self.dom.proofs.accesses.add((ptr.offset, offset, start, size, length))
        return ptr.buf, start

    def load(self, space, ptr, offset, ins):
        size = 2 if ins.op[-1] == "b16" else 4
        buf, start = self.address(space, ptr, offset, size)
        self.dom.proofs.elements.add((start, 0, size, start // size))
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
        self.dom.proofs.phases.add((self.phase, 0))
        self.shared[start] = value

    def seal(self):
        self.dom.proofs.sequence(sorted(self.shared), range(0, 4 * WEIGHTS, 4))
        for k in range(36):
            for n in range(CH):
                value = self.dom.term("cvt.f32.bf16", self.dom.term("w", n * 36 + k))
                start = 4 * (k * CH + n)
                if self.shared.get(start) is not value:
                    raise Refused(f"shared tile differs at tap/channel index {k}, output channel {n}")
                self.dom.proofs.layout.add((self.shared[start].args[0].args[0], n, 36, k))
                self.dom.proofs.layout.add((start // 4, k, CH, n))
        self.phase = 1

    def vector_access(self, ins, regs, ptr, offset):
        buf, start = self.address(ins.op[1], ptr, offset, 16)
        self.dom.proofs.phases.add((self.phase, 1))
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
                    self.dom.proofs.elements.add((start, i * 4 + j * 2, 2, element))
                    self.dom.proofs.layout.add((element, row, CH, n))
                    self.stores.record(buf, self.lift(value, row, n))
                    self.written[buf].add(element)


def verify_claim(kernel, *, grid_x=GRID, div36=wordproof.DIV36, tensor_spec=stem_claim.stem, timeout=60):
    """Check a parsed graph, or parse exact PTX bytes and bind their digest to the verdict."""
    digest = None
    if isinstance(kernel, bytes):
        digest = hashlib.sha256(kernel).hexdigest()
        kernel = ptx.read(kernel.decode("utf-8"))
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

    proofs = wordproof.Replay()
    stores = stem_claim.Stores(proofs)
    written = {"xo": set(), "zo": set()}
    reached = vc.verify_one_barrier(kernel, grid_x=grid_x, block_x=BLOCK,
                                    make_mem=lambda: Tile(kernel, written, stores, proofs))
    for buf, elements in written.items():
        if len(elements) != ROWS * CH:
            raise Refused(f"{buf}: {ROWS * CH - len(elements)} bf16 elements unwritten")
        proofs.sequence(sorted(elements), range(ROWS * CH))
    return vc.stem_verdict(reached, proofs, div36, stem_claim.trace(tensor_spec), stores,
                           (grid_x, BLOCK), digest, timeout)


def verify(kernel, **kwargs):
    """Compatibility entry point. Returns visited blocks only after both Bend gates pass."""
    return verify_claim(kernel, **kwargs).reached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", nargs="?", type=Path, default=PTX)
    parser.add_argument("--grid", type=int, choices=(4, 6), default=GRID,
                        help="CTAs selected by Scacchi's SM cap (default 6)")
    parser.add_argument("--inventory", action="store_true", help="count every static opcode in the entry")
    parser.add_argument("--div36", type=Path, default=wordproof.DIV36, help="division proof to replay")
    args = parser.parse_args()
    try:
        source = args.ptx.read_bytes()
        if args.inventory:
            kernel = ptx.read(source.decode("utf-8"))
            counts = Counter(".".join(i.op) for b in kernel.blocks.values() for i in b.instrs)
            print(f"{len(kernel.blocks)} blocks, {counts.total()} instructions, {len(counts)} opcode forms")
            for op, count in sorted(counts.items()):
                print(f"{op:32s} {count}")
        else:
            verdict = verify_claim(source, grid_x=args.grid, div36=args.div36)
            print(f"Checked {len(verdict.reached)} blocks at {args.grid} CTAs x {BLOCK} threads.")
            print(f"Each CTA staged {WEIGHTS} weights at barrier 0. "
                  f"All {ROWS * CH} bf16 elements of each of xo and zo match the ordered PTX expressions, "
                  "one writer each.")
            print(f"Bend checked the division and sparse-fold certificates and {verdict.word_laws} closed word equations. "
                  f"All {verdict.stencil_laws} stencil coordinates checked. Bend derived ret0 and ret1 against the traced binary-observation stem over reals.")
            print(f"PTX sha256 {verdict.ptx_sha256}\n"
                  f"Traced spec sha256 {verdict.spec_sha256}\n"
                  f"Bend claim sha256 {hashlib.sha256(verdict.result.claim.encode()).hexdigest()}")
    except (ptx.Unreadable, Refused, KeyError, OSError, UnicodeError) as exc:
        parser.exit(1, f"refused: {exc}\n")


if __name__ == "__main__":
    main()
