"""Run CUDA kernels.  Optional: needs cupy (which compiles through NVRTC)."""
from __future__ import annotations

import numpy as np

from . import core, cuda, prove, reduction
from .core import Program

BLOCK = 256
_TO_DEVICE, _TO_HOST = 1, 2          # cudaMemcpyKind
_CHUNK = 16384                       # elements staged before their upload is started


def available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class _Packed:
    """Buffers of one element type, side by side in a single device allocation,
    with a page-locked host mirror. One copy moves all of them."""

    def __init__(self, cp, sizes: dict[str, int], dtype):
        self.cp, self.dtype = cp, np.dtype(dtype)
        self.offset, total = {}, 0
        for name, n in sizes.items():
            self.offset[name] = total
            total += n
        self.sizes, self.total = dict(sizes), total
        self.nbytes = total * self.dtype.itemsize
        # A kernel never sees a null pointer, even for an empty program interface.
        self.device = cp.empty(max(total, 1), dtype=self.dtype)
        self.pinned = cp.cuda.alloc_pinned_memory(max(self.nbytes, self.dtype.itemsize))
        self.host = np.frombuffer(self.pinned, dtype=self.dtype, count=max(total, 1))
        self.views = {name: self.device[off:off + sizes[name]] for name, off in self.offset.items()}

    def slot(self, name: str) -> np.ndarray:
        off = self.offset[name]
        return self.host[off:off + self.sizes[name]]

    def copy(self, kind: int, span: tuple[int, int] | None = None, stream: int | None = None) -> None:
        """Move the elements in `span` (all of them by default) to the device or back.
        With a `stream` the copy is only queued there: the host mirror is page-locked,
        so it must stay as it is until that stream has caught up."""
        lo, hi = (0, self.total) if span is None else span
        if hi > lo:
            item = self.dtype.itemsize
            src, dst = self.host.ctypes.data + lo * item, self.device.data.ptr + lo * item
            if kind == _TO_HOST:
                src, dst = dst, src
            if stream is None:
                self.cp.cuda.runtime.memcpy(dst, src, (hi - lo) * item, kind)
            else:
                self.cp.cuda.runtime.memcpyAsync(dst, src, (hi - lo) * item, kind, stream)


class GpuProgram:
    """Compile once, then launch in dependency order on every call.

    Storage is laid out once, too. The inputs are staged in page-locked host
    memory and reach the device in one copy per element type; every kernel
    writes its own persistent buffer; the outputs come back in one copy.
    Buffers never overlap, which is what the front-end assumes of a kernel's
    parameters.

    With `immutable_inputs` set, an input array that is the very object passed
    on the previous call is not uploaded again: its elements are still on the
    device. That holds for the arrays Lemma's tensors own, which are never
    written after they are made, so weights that do not change stay resident.
    It is off for callers who may write into the arrays they pass."""

    immutable_inputs = False

    def __init__(self, src: str, prog: Program, *, cooperative: bool = False, plan=None):
        import cupy as cp
        self.cp = cp
        self.prog = prog
        self.source = src            # the text NVRTC compiles
        self.launches = []           # (name, the buffers it is passed, kernel, grid, block)
        scheduled = []
        if plan is not None:
            # The candidate chose its own launches (`kernels.lift`): run exactly those.
            # Its text is compiled as it stands, as C++, and NVRTC is asked for each
            # kernel's linked name: a helper may then share a name with a CUDA built-in
            # of another signature, as it may for clang.
            names = tuple(dict.fromkeys(launch.kernel for launch in plan.launches))
            self.module = cp.RawModule(code=src, options=("--std=c++14",), name_expressions=names)
            produced = dict(plan.buffers)
            for launch in plan.launches:
                self.launches.append((launch.kernel, launch.args, self.module.get_function(launch.kernel),
                                      launch.grid, launch.block))
        else:
            # One kernel per tensor, named after it: thread i computes element i.
            self.module = cp.RawModule(code='extern "C" {\n' + src + "\n}\n", options=("--std=c++14",))
            self.sigs = cuda.signatures(src)
            produced = {name: n for name, _, n in self.sigs}
            for name, reads, n in self.sigs:
                d = prog.get(name)
                reduce = reduction.row_reduction(d, prog) if cooperative and d is not None else None
                if reduce is not None and reduction.certified(reduce[0], prove.bend_binary()):
                    width, square = reduce
                    kernel = cp.RawKernel(reduction.source(width, square), "lemma_row_sum")
                    reads = list(dict.fromkeys(core.reads_of(d.body)))
                    grid, block = n, width   # a whole block owns each output row
                    scheduled.append(name)
                else:
                    kernel = self.module.get_function(name)
                    grid, block = (n + BLOCK - 1) // BLOCK, BLOCK
                self.launches.append((name, (name, *reads), kernel, grid, block))
        self.cooperative_names = tuple(scheduled)

        read = {r for _, args, *_ in self.launches for r in args} | set(prog.outputs)
        self.inputs = [i for i in prog.inputs if i.name in read]
        self.reals = _Packed(cp, {i.name: core._size(i.shape) for i in self.inputs if i.kind != "index"}, np.float32)
        self.indices = _Packed(cp, {i.name: core._size(i.shape) for i in self.inputs if i.kind == "index"}, np.int32)
        self.results = _Packed(cp, {name: produced[name] for name in prog.outputs if name in produced}, np.float32)
        self.scratch = _Packed(cp, {name: n for name, n in produced.items() if name not in self.results.sizes},
                               np.float32)
        self.uploaded: dict[str, object] = {}     # input -> the array whose elements the device holds
        buffers = {**self.reals.views, **self.indices.views, **self.scratch.views, **self.results.views}
        self.calls = [(kernel, (grid,), (block,), tuple(buffers[a] for a in args))
                      for _, args, kernel, grid, block in self.launches]

    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        stream = self.cp.cuda.get_current_stream()
        try:
            self._upload(inputs)
        except BaseException:
            stream.synchronize()         # queued copies still read the host mirror
            self.uploaded.clear()        # and what was staged but never queued is not on the device
            raise
        for kernel, grid, block, args in self.calls:
            kernel(grid, block, args)
        if stream.ptr:
            stream.synchronize()         # only the default stream makes the copy below wait
        self.results.copy(_TO_HOST)      # a blocking copy: every upload and every launch has finished
        out = {name: self.results.slot(name).copy() for name in self.results.sizes}
        for name in self.prog.outputs:   # an output that is an input passed straight through
            if name not in out:
                kind = self.reals if name in self.reals.sizes else self.indices
                out[name] = kind.slot(name).astype(np.float32)
        return out

    def preload(self, inputs: dict[str, np.ndarray]) -> None:
        """Put these inputs on the device ahead of a call. With `immutable_inputs`, a
        call that is then given the same arrays uploads nothing."""
        stream = self.cp.cuda.get_current_stream()
        try:
            self._upload(inputs)
        except BaseException:
            stream.synchronize()
            self.uploaded.clear()
            raise
        stream.synchronize()

    def _upload(self, inputs) -> None:
        # Uploads are queued on the stream the kernels run on, a stretch at a time, so the
        # device copies what is staged while the host stages the rest and issues the launches.
        stream = self.cp.cuda.get_current_stream().ptr
        staged = {id(self.reals): None, id(self.indices): None}        # the span of each pack not yet queued
        for i in self.inputs:
            given = inputs[i.name]
            pack = self.indices if i.kind == "index" else self.reals
            span = staged[id(pack)]
            if self.immutable_inputs and self.uploaded.get(i.name) is given:
                if span is not None:                                   # do not copy this one along
                    pack.copy(_TO_DEVICE, span, stream)
                    staged[id(pack)] = None
                continue
            a = np.asarray(given)
            if i.kind == "index" and i.bound is not None and a.size and (a.min() < 0 or a.max() >= i.bound):
                raise IndexError(f"input {i.name}: values must be in [0, {i.bound})")
            pack.slot(i.name)[:] = a.reshape(-1)
            self.uploaded[i.name] = given
            lo = pack.offset[i.name]
            hi = lo + pack.sizes[i.name]
            span = (lo, hi) if span is None else (span[0], hi)         # inputs are staged in buffer order
            if span[1] - span[0] >= _CHUNK:
                pack.copy(_TO_DEVICE, span, stream)
                span = None
            staged[id(pack)] = span
        for pack in (self.reals, self.indices):
            if staged[id(pack)] is not None:
                pack.copy(_TO_DEVICE, staged[id(pack)], stream)
