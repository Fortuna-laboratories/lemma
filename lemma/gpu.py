"""Run CUDA kernels.  Optional: needs cupy (which compiles through NVRTC)."""
from __future__ import annotations

import re

import numpy as np

from . import cuda
from .core import Program

BLOCK = 256


def available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class GpuProgram:
    """A program's kernels, compiled once, launched in order on every call.
    The text compiled here is the text the front-end lifted and Bend checked."""

    def __init__(self, src: str, prog: Program):
        import cupy as cp
        self.cp = cp
        self.prog = prog
        self.sigs = cuda.signatures(src)
        self.module = cp.RawModule(code='extern "C" {\n' + src + "\n}\n", options=("--std=c++14",))
        self.kernels = [self.module.get_function(name) for name, _, _ in self.sigs]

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
        for (name, reads, n), k in zip(self.sigs, self.kernels):
            out = cp.empty(n, dtype=cp.float32)
            k(((n + BLOCK - 1) // BLOCK,), (BLOCK,), (out, *[bufs[r] for r in reads]))
            bufs[name] = out
        return {name: cp.asnumpy(bufs[name]) for name in self.prog.outputs}
