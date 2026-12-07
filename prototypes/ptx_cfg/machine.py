"""Run a PTX kernel on the CPU, thread by thread, with the semantics in `sem.py`.

A reader test, not a proof: it shows the literal reading computes what the GPU computes
on small shapes. Every buffer is a float32 array at its own base address; shared memory
is one array per block. Threads of a block run until each reaches the same `bar.sync`
(or all return), then go on together.
"""
from __future__ import annotations

import numpy as np

import ptx
import sem

GLOBAL = 1 << 40          # buffer i lives at (i + 1) * GLOBAL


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

    def load(self, space, base, offset, ins):
        arr, off = self._where(space, base + offset)
        if off % 4:
            raise sem.Refused("misaligned")
        return int(arr.view(np.uint32).reshape(-1)[off // 4])

    def store(self, space, base, offset, value, ins):
        arr, off = self._where(space, base + offset)
        arr.view(np.uint32).reshape(-1)[off // 4] = value

    def barrier(self, ins):
        raise _Barrier(ins)


class _Barrier(Exception):
    pass


def _thread(kernel, mem):
    regs, label, i = {}, kernel.entry, 0
    dom = sem.Bits()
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
