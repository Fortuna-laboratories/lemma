"""Run CUDA kernels.  Optional: needs cupy (which compiles through NVRTC)."""
from __future__ import annotations

import numpy as np

from . import core, cuda, prove, reduction
from .core import Program

BLOCK = 256


def available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class GpuProgram:
    """Compile once, then launch in dependency order on every call."""

    def __init__(self, src: str, prog: Program, *, cooperative: bool = False):
        import cupy as cp
        self.cp = cp
        self.prog = prog
        self.source = src            # the text NVRTC compiles
        self.sigs = cuda.signatures(src)
        self.module = cp.RawModule(code='extern "C" {\n' + src + "\n}\n", options=("--std=c++14",))
        self.launches = []
        scheduled = []
        for name, reads, n in self.sigs:
            d = prog.get(name)
            plan = reduction.row_reduction(d, prog) if cooperative and d is not None else None
            if plan is not None and reduction.certified(plan[0], prove.bend_binary()):
                width, square = plan
                kernel = cp.RawKernel(reduction.source(width, square), "lemma_row_sum")
                reads = list(dict.fromkeys(core.reads_of(d.body)))
                grid, block = n, width   # a whole block owns each output row
                scheduled.append(name)
            else:
                kernel = self.module.get_function(name)
                grid, block = (n + BLOCK - 1) // BLOCK, BLOCK
            self.launches.append((name, reads, n, kernel, grid, block))
        self.cooperative_names = tuple(scheduled)

    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        cp = self.cp
        bufs = {}
        for i in self.prog.inputs:
            a = np.asarray(inputs[i.name])
            if i.kind == "index":
                if i.bound is not None and a.size and (a.min() < 0 or a.max() >= i.bound):
                    raise IndexError(f"input {i.name}: values must be in [0, {i.bound})")
                bufs[i.name] = cp.asarray(a.reshape(-1), dtype=cp.int32)
            else:
                bufs[i.name] = cp.asarray(a.reshape(-1), dtype=cp.float32)
        for name, reads, n, kernel, grid, block in self.launches:
            out = cp.empty(n, dtype=cp.float32)
            kernel((grid,), (block,), (out, *[bufs[r] for r in reads]))
            bufs[name] = out
        return {name: cp.asnumpy(bufs[name]) for name in self.prog.outputs}
