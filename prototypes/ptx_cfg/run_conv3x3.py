"""Finite-launch convolution proof under the PTX bf16 MMA operand contract.

The board geometry is a parameter (`Geometry`): the side, the number of boards, the taps
and padding of the convolution the outputs must equal, and the tile shape the compiled
kernel uses. Scacchi's kernel reads rows, side and cells at run time (`ConvShape`), so
one compiled PTX serves every board size; the CTA count follows from the rows. The 9x9
single board is `NINE`. Everything else in the checker (cp.async staging, ldmatrix
addressing, the MMA fragment law, the epilogue) is independent of the geometry.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import ptx
import sem
import vc
from bounded import Address, AsyncShared, Words
from sem import Refused

PTX = Path(__file__).parent / "k/conv3x3_kernel.ptx"


@dataclass(frozen=True)
class Geometry:
    side: int = 9          # board side
    boards: int = 1        # boards in the batch, row = board * cells + cell
    k: int = 3             # taps per side of the convolution the outputs must equal
    pad: int = 1           # zero padding: tap (dy, dx) reads cell (y + dy - pad, x + dx - pad)
    channels: int = 128    # input and output channels (compiled into the kernel)
    bm: int = 64           # rows per CTA (the kernel's MT = 2)
    bk: int = 32           # K elements per pipeline stage
    stages: int = 3
    threads: int = 256
    smem: int = 49152      # dynamic shared bytes per CTA

    @property
    def cells(self):
        return self.side * self.side

    @property
    def rows(self):
        return self.boards * self.cells

    @property
    def kdim(self):
        return self.k * self.k * self.channels

    @property
    def kiters(self):
        return self.kdim // self.bk

    @property
    def grid(self):
        return -(-self.rows // self.bm)

    @property
    def stage_bytes(self):
        return (self.bm + self.channels) * self.bk * 2

    @property
    def sizes(self):
        """Bytes of each buffer the launch binds."""
        rows = self.rows * self.channels * 2
        return {"input": rows, "weight": self.channels * self.kdim * 2, "x": rows, "z": rows,
                **dict.fromkeys(("bias", "mean", "scale", "beta"), self.channels * 4)}


NINE = Geometry()


def require(condition, reason):
    if not condition:
        raise Refused(reason)


class ConvWords(Words):
    def pred(self, name, a, b=None):
        if name == "not" and a in (0, 1):
            return 1 - a
        return super().pred(name, a, b)

    def setp(self, cmp, ty, a, b):
        if isinstance(a, Address) and a.space == "generic" and not a.offset and b == 0:
            require(ty == "b64" and cmp in ("eq", "ne"), "unsupported pointer comparison")
            return int(cmp == "ne")
        return super().setp(cmp, ty, a, b)

    def iop(self, name, ty, args, mods=()):
        for value in args:
            if isinstance(value, Address):
                w = 32 if value.space == "shared" else 64
                require(name == "add" and ty == f"s{w}", "unsupported pointer arithmetic")
        return super().iop(name, ty, args, mods)


def swizzle(row, chunk):
    return 64 * row + 16 * (chunk ^ ((row >> 1) & 3))


@lru_cache(maxsize=65536)
def input_pair(g, row, k):
    """The two input halfwords that column k, k + 1 of the implicit GEMM's row `row`
    reads: tap k // channels of the zero-padded convolution, channel k % channels."""
    tap, c = divmod(k, g.channels)
    dy, dx = divmod(tap, g.k)
    board, cell = divmod(row, g.cells)
    y, x = divmod(cell, g.side)
    y, x = y + dy - g.pad, x + dx - g.pad
    if row >= g.rows or not (0 <= y < g.side and 0 <= x < g.side):
        return (0, 0)
    i = (board * g.cells + g.side * y + x) * g.channels + c
    return (("input", i), ("input", i + 1))


def output(term, row, n, residual, g=NINE):
    def rounded(v):
        return term("cvt.rn.bf16.f32", v)

    def bf(v):
        return term("cvt.f32.bf16", rounded(v))

    acc = term("conv-prefix", row, n, g.kdim)
    v = bf(term("add.f32", term("bias", n), bf(term("mul.f32", 0x3f800000, acc))))
    if residual:
        v = bf(term("add.f32", v, term("cvt.f32.bf16", term("x", row * g.channels + n))))
    centered = term("sub.f32", v, term("mean", n))
    bn = bf(term("fma.rn.f32", centered, term("scale", n), term("beta", n)))
    return rounded(v), rounded(term("max.f32", bn, 0))


class Tile:
    scalar_types = ("b32",)

    def __init__(self, kernel, bx, residual, written, g=NINE):
        self.bx, self.residual, self.written, self.g = bx, residual, written, g
        self.dom = ConvWords()
        self.shared_name, = kernel.extern_shared
        ptr = lambda buf: Address("generic", buf)
        fields = [ptr(s) for s in ("bias", "mean", "scale", "beta")]
        fields += [ptr("x") if residual else 0] * 2 + [ptr("z"), 0, 0]
        self.params = dict(zip(dict(kernel.params), ((ptr("input"),), (ptr("weight"),),
                                                      (g.rows, g.side, g.cells), fields), strict=True))
        self.shape = kernel.params[2][0]
        self.shared = AsyncShared(g.threads)
        self.x_reads = set()
        self.ld_count, self.mma_count = [0] * 8, [0] * 8
        self.expected = lru_cache(maxsize=8192)(lambda r, n: output(self.dom.term, r, n, residual, g))

    def param_load(self, mem, size):
        width = 4 if mem.base == self.shape else 8
        require(size == width and mem.offset % width == 0, "aggregate field width")
        return self.params[mem.base][mem.offset // width]

    def symbols(self):
        return (self.shared_name,)

    def symbol(self, name):
        return Address("shared", name)

    def special(self, name):
        return {"%tid.x": self.tid, "%ctaid.x": self.bx}[name]

    def cvta(self, op, ptr):
        if ptr == 0:
            # Result of a conversion outside the space is unspecified. Carry an
            # opaque base through dead address arithmetic; no access observes it.
            return Address("invalid", "null")
        require(isinstance(ptr, Address) and ptr.space == "generic", "cvta source")
        return Address("global", ptr.buf, ptr.offset)

    def address(self, ptr, offset, size, space):
        require(isinstance(ptr, Address) and ptr.space == space, f"invalid {space} address")
        start = ptr.offset + offset
        length = self.g.smem if space == "shared" else self.g.sizes[ptr.buf]
        require(0 <= start <= length - size and start % size == 0, "access alignment or bounds")
        return start

    def async_step(self, ins, regs):
        tid = self.tid
        if ins.op[-1] == "commit_group":
            self.shared.commit(tid)
            return
        if ins.op[-1] == "wait_group":
            self.shared.wait(tid, ins.args[0])
            return
        dst, src, width, count = ins.args
        count = regs[count] if isinstance(count, str) else count
        require(width == 16 and count in (0, 16), "async copy width")
        start = self.address(regs[dst.base], dst.offset, 16, "shared")
        ptr = regs[src.base]
        source = self.address(ptr, src.offset, 16, "generic")
        require(ptr.buf in ("input", "weight"), "async source")
        halves = [(ptr.buf, source // 2 + i) for i in range(8)] if count else [0] * 8
        self.shared.copy(tid, start, halves)

    def barrier(self):
        self.shared.barrier()
        self.x_reads.clear()

    def warp(self, ins, start, lanes):
        warp = start // 32
        if ins.op[0] == "ldmatrix":
            self.ldmatrix(ins, warp, lanes)
        else:
            self.mma(ins, warp, lanes)

    def ldmatrix(self, ins, warp, lanes):
        dst, src = ins.args
        stage, site = divmod(self.ld_count[warp], 8)
        half, tile = divmod(site, 4)
        rows = []
        for lane, regs in enumerate(lanes):
            if tile < 2:
                row = warp // 4 * 32 + tile * 16 + lane % 16
                offset = swizzle(row, 2 * half + lane // 16)
            else:
                col = warp % 4 * 32 + (tile - 2) * 16 + lane % 8 + lane // 16 * 8
                offset = self.g.bm * 64 + swizzle(col, 2 * half + lane // 8 % 2)
            addr = self.address(regs[src.base], src.offset, 16, "shared")
            require(addr == stage % self.g.stages * self.g.stage_bytes + offset, "ldmatrix swizzled row address")
            # Collective reads are distributed across the warp. Treat every
            # such read as foreign to every subsequent writer until bar.sync.
            rows.append([self.shared.read(addr + 2 * i, -2) for i in range(8)])
        sem.ldmatrix_x4(lanes, dst, rows)
        self.ld_count[warp] += 1

    def mma(self, ins, warp, lanes):
        # Induction hint from the dynamic instruction number. Validate every
        # A, B and C fragment before naming ANY output by its tensor prefix.
        step, tile = divmod(self.mma_count[warp], 8)
        k = step * 16
        g = self.g
        require(k < g.kdim, "extra mma")
        row0 = self.bx * g.bm + warp // 4 * 32 + tile // 4 * 16
        col0 = warp % 4 * 32 + tile % 4 * 8
        def product(rows, columns, acc):
            for m, vector in enumerate(rows):
                for i in range(0, 16, 2):
                    require(tuple(vector[i:i + 2]) == input_pair(g, row0 + m, k + i), "mma A fragment")
            for n, vector in enumerate(columns):
                base = (col0 + n) * g.kdim + k
                require(all(v == ("weight", base + i) for i, v in enumerate(vector)), "mma B fragment")
            for m in range(16):
                for n in range(8):
                    row, col = row0 + m, col0 + n
                    require(acc[m][n] == ((row, col, k) if k else 0), "mma C prefix")
                    prefix = (row, col, k + 16)
                    acc[m][n] = self.dom.term("conv-prefix", *prefix) if k == g.kdim - 16 else prefix
            return acc

        sem.mma_bf16(ins, lanes, product)
        self.mma_count[warp] += 1

    def load(self, space, ptr, offset, ins):
        start = self.address(ptr, offset, 4, "global")
        require(ins.op == ("ld", "global", "b32") and space == "global" and ptr.buf in ("bias", "mean", "scale", "beta"), "scalar load")
        return self.dom.term(ptr.buf, start // 4)

    def store(self, space, ptr, offset, value, ins):
        addr = self.address(ptr, offset, 4, "shared")
        require(space == "shared" and isinstance(value, tuple) and len(value) == 2, "bf16 pair store")
        for i, v in enumerate(value):
            self.shared.write(addr + 2 * i, self.tid, v)

    def vector_access(self, ins, regs, ptr, offset):
        load = ins.op[0] == "ld"
        vec = ins.args[0 if load else 1].regs
        halves = ins.op[-1] == "b16"
        size = len(vec) * (2 if halves else 4)
        space = ins.op[1]
        addr = self.address(ptr, offset, size, space)
        for j, reg in enumerate(vec):
            off = addr + j * (2 if halves else 4)
            if space == "shared" and load:
                v = self.shared.read(off, self.tid)
                regs[reg] = v if halves else (v, self.shared.read(off + 2, self.tid))
            elif space == "shared":
                pair = (0, 0) if regs[reg] == 0 else regs[reg]
                require(isinstance(pair, tuple) and len(pair) == 2, "shared vector word")
                for i, v in enumerate(pair):
                    self.shared.write(off + 2 * i, self.tid, v)
            elif load:
                require(ptr.buf == "x" and self.residual and off // (self.g.bm * self.g.channels * 2) == self.bx,
                        "residual partition")
                indices = (off // 2, off // 2 + 1)
                require(all(i not in self.written["x"] for i in indices), "read overwritten residual")
                self.x_reads.update(indices)
                regs[reg] = tuple(self.dom.term("x", i) for i in indices)
            else:
                require(ptr.buf in self.written and off // (self.g.bm * self.g.channels * 2) == self.bx, "output partition")
                pair = regs[reg]
                require(isinstance(pair, tuple) and len(pair) == 2, "output pair")
                for i, v in enumerate(pair, off // 2):
                    row, n = divmod(i, self.g.channels)
                    require(v is self.expected(row, n)[ptr.buf == "z"], f"{ptr.buf}[{row},{n}] expression")
                    require(i not in self.written[ptr.buf], "duplicate output")
                    require(ptr.buf != "x" or i not in self.x_reads, "in-place residual race")
                    self.written[ptr.buf].add(i)

    def finish(self):
        self.shared.finish()
        per = self.g.kiters * (self.g.bk // 16)     # k-steps of 16 per warp
        require(self.mma_count == [per * 8] * 8 and self.ld_count == [per * 4] * 8, "warp coverage")


def verify(kernel, residual, g=NINE):
    require((kernel.version, kernel.target) == ("9.3", "sm_120a"), "PTX version or target")
    require(set(kernel.reg_types.values()) <= {"pred", "b16", "b32", "b64"}, "register type")
    require([t for _, t in kernel.params] == ["u64", "u64", "b8[]", "b8[]"], "parameter ABI")
    p, w, shape, ep = dict(kernel.params)
    require(kernel.ptr_align == {p: 1, w: 1} and kernel.aggregates == {shape: (12, 4), ep: (72, 8)},
            "parameter layout")
    require(list(kernel.extern_shared.values()) == [128] and not kernel.shared, "dynamic shared ABI")
    require(kernel.maxntid == (g.threads,) and kernel.minnctapersm == 2, "launch directives")
    written = {"z": set()}
    if residual:
        written["x"] = set()
    for bx in range(g.grid):
        vc.verify_collectives(kernel, g.threads, Tile(kernel, bx, residual, written, g))
    require(all(len(s) == g.rows * g.channels for s in written.values()), "incomplete output")


def inventory(kernel):
    counts = Counter()
    sites = []
    for label, block in kernel.blocks.items():
        for pc, ins in enumerate(block.instrs):
            counts[".".join(ins.op)] += 1
            if ins.op[0] in ("bar", "cp", "ldmatrix", "mma"):
                sites.append(f"{label}[{pc}] {ins}")
    print(f"PTX {kernel.version}, {kernel.target}, maxntid={kernel.maxntid}, minnctapersm={kernel.minnctapersm}")
    print(f"External shared symbol and alignment: {kernel.extern_shared}")
    for name, ty in kernel.params:
        print(name, ty, kernel.aggregates.get(name, kernel.ptr_align.get(name)))
    print(f"{len(kernel.blocks)} blocks, {sum(counts.values())} instructions, {len(counts)} forms")
    for op, count in sorted(counts.items()):
        print(f"{count:4} {op}")
    print(*sites, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path, default=PTX, nargs="?")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--mode", choices=("both", "plain", "residual"), default="both")
    parser.add_argument("--side", type=int, default=9, help="board side (default 9)")
    parser.add_argument("--boards", type=int, default=1, help="boards in the batch (default 1)")
    args = parser.parse_args()
    try:
        kernel = ptx.read(args.ptx.read_text())
        if args.inventory:
            inventory(kernel)
        else:
            for residual in (False, True):
                if args.mode in ("both", "residual" if residual else "plain"):
                    g = Geometry(side=args.side, boards=args.boards)
                    verify(kernel, residual, g)
                    print(f"PASS residual={residual}, {args.boards} board(s) of {args.side}x{args.side}, "
                          f"{g.grid} CTAs, {g.rows * g.channels} bf16 elements per output")
    except (Refused, ptx.Unreadable, KeyError) as error:
        parser.exit(1, f"REFUSED {error}\n")
