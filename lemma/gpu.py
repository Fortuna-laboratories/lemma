"""Run CUDA kernels.  Optional: needs cupy (which compiles through NVRTC)."""
from __future__ import annotations

import numpy as np

from . import core, cuda, prove, reduction
from .core import Program

BLOCK = 256
_TO_DEVICE, _TO_HOST = 1, 2          # cudaMemcpyKind
_CHUNK = 16384                       # elements staged before their upload is started
_DIRECT = 1 << 22                    # an input of this many elements is not mirrored on the host
_ABSENT = object()


def available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class Resident:
    """The elements of one tensor that a compiled call left on the device: `n` elements
    of `alloc` from `offset` on. Nothing writes them again (each call's results get an
    allocation of their own), so the next call can read them where they are."""
    __slots__ = ("alloc", "offset", "n", "stream")

    def __init__(self, alloc, offset: int, n: int, stream):
        self.alloc, self.offset, self.n, self.stream = alloc, offset, n, stream

    @property
    def ptr(self) -> int:
        return self.alloc.data.ptr + self.offset * 4

    def download(self, shape, dtype) -> np.ndarray:
        import cupy as cp
        host = np.empty(max(self.n, 1), dtype=np.float32)
        self.stream.synchronize()            # the launches that write it were queued there
        if self.n:
            cp.cuda.runtime.memcpy(host.ctypes.data, self.ptr, self.n * 4, _TO_HOST)
        return host[:self.n].astype(dtype, copy=False).reshape(shape)


class ResidentIndex(Resident):
    """Indices on the device, as 32-bit integers: what a kernel takes as an index input."""
    __slots__ = ()

    def download(self, shape, dtype) -> np.ndarray:
        import cupy as cp
        host = np.empty(max(self.n, 1), dtype=np.int32)
        self.stream.synchronize()
        if self.n:
            cp.cuda.runtime.memcpy(host.ctypes.data, self.ptr, self.n * 4, _TO_HOST)
        return host[:self.n].astype(np.intp).reshape(shape)


# Not part of any proof: trusted runtime code, as the copies to and from the device are. A
# number becomes the nearest index inside the axis (a half goes to the even neighbour, as
# on the host): anything that is not a number above zero becomes 0, and anything at or past
# the end becomes the last.
_AS_INDEX = """
extern "C" __global__ void lemma_as_index(int* out, const float* x, int n, int bound) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    int k = v > 0.0f ? (v < 2147483520.0f ? (int)rintf(v) : bound - 1) : 0;
    out[i] = k < bound ? k : bound - 1;
}
"""
_as_index_kernel = None


def as_index(values: Resident, bound: int) -> ResidentIndex:
    """The numbers a compiled call left on the device, as indices in [0, bound), made on
    the device: nothing is downloaded and the host does not wait. See `Tensor.as_index`."""
    import cupy as cp
    global _as_index_kernel
    if _as_index_kernel is None:
        _as_index_kernel = cp.RawKernel(_AS_INDEX, "lemma_as_index")
    out = cp.empty(max(values.n, 1), dtype=np.int32)
    if values.n:
        _as_index_kernel(((values.n + 255) // 256,), (256,),
                         (out, np.uint64(values.ptr), np.int32(values.n), np.int32(bound)))
    return ResidentIndex(out, 0, values.n, cp.cuda.get_current_stream())


class _Packed:
    """Buffers of one element type, side by side in a single device allocation,
    with a page-locked host mirror. One copy moves all of them.

    The buffers named in `direct` have no place in the mirror: they are the large
    inputs, a model's weights, which reach the device once, straight from the
    array they are in (`put`). A mirror of them would be a second copy of the
    model in host memory, and page-locked. They lie after the mirrored buffers."""

    def __init__(self, cp, sizes: dict[str, int], dtype, direct=frozenset()):
        self.cp, self.dtype = cp, np.dtype(dtype)
        self.direct = frozenset(direct) & set(sizes)
        self.offset, total = {}, 0
        for name, n in sizes.items():
            if name not in self.direct:
                self.offset[name] = total
                total += n
        self.mirrored = total
        for name, n in sizes.items():
            if name in self.direct:
                self.offset[name] = total
                total += n
        self.sizes, self.total = dict(sizes), total
        self.nbytes = total * self.dtype.itemsize
        # A kernel never sees a null pointer, even for an empty program interface.
        self.device = cp.empty(max(total, 1), dtype=self.dtype)
        self.pinned = cp.cuda.alloc_pinned_memory(max(self.mirrored, 1) * self.dtype.itemsize)
        self.host = np.frombuffer(self.pinned, dtype=self.dtype, count=max(self.mirrored, 1))
        self.views = {name: self.device[off:off + sizes[name]] for name, off in self.offset.items()}

    def slot(self, name: str) -> np.ndarray:
        if name in self.direct:
            raise KeyError(f"{name} has no host mirror")
        off = self.offset[name]
        return self.host[off:off + self.sizes[name]]

    def put(self, name: str, values: np.ndarray) -> None:
        """Copy a buffer without a mirror to the device, from the array it is in. The
        copy has finished when this returns; the caller sees to it that nothing queued
        on the device still reads the old contents."""
        source = np.ascontiguousarray(values, dtype=self.dtype).reshape(-1)
        if source.size != self.sizes[name]:
            raise ValueError(f"{name}: {source.size} elements for a buffer of {self.sizes[name]}")
        item = self.dtype.itemsize
        self.cp.cuda.runtime.memcpy(self.device.data.ptr + self.offset[name] * item, source.ctypes.data,
                                    source.size * item, _TO_DEVICE)

    def copy(self, kind: int, span: tuple[int, int] | None = None, stream: int | None = None) -> None:
        """Move the mirrored elements in `span` (all of them by default) to the device or
        back. With a `stream` the copy is only queued there: the host mirror is
        page-locked, so it must stay as it is until that stream has caught up."""
        lo, hi = (0, self.mirrored) if span is None else span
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
        self.reals = _Packed(cp, {i.name: core._size(i.shape) for i in self.inputs if i.kind != "index"}, np.float32,
                             direct={i.name for i in self.inputs if core._size(i.shape) >= _DIRECT})
        self.indices = _Packed(cp, {i.name: core._size(i.shape) for i in self.inputs if i.kind == "index"}, np.int32)
        self.results = _Packed(cp, {name: produced[name] for name in prog.outputs if name in produced}, np.float32)
        self.scratch = _Packed(cp, {name: n for name, n in produced.items() if name not in self.results.sizes},
                               np.float32)
        self.uploaded: dict[str, object] = {}     # input -> the array whose elements the device holds
        self.pending = None          # an event after the last uploads `resident` queued from the host mirror
        buffers = {**self.reals.views, **self.indices.views, **self.scratch.views, **self.results.views}
        self.calls = [(kernel, (grid,), (block,), tuple(buffers[a] for a in args))
                      for _, args, kernel, grid, block in self.launches]
        # For `resident`: where each launch argument lives, as (pack or None for the
        # results, offset in elements). Inputs may instead be found where a call left them.
        where = {}
        for pack in (self.reals, self.indices, self.scratch):
            for name, off in pack.offset.items():
                where[name] = (pack, off)
        for name, off in self.results.offset.items():
            where[name] = (None, off)
        self.arguments = [(kernel, (grid,), (block,), tuple((a, *where[a]) for a in args))
                          for _, args, kernel, grid, block in self.launches]
        self.direct = self._parameter_blocks()

    def _parameter_blocks(self):
        """For `resident`: every launch with its parameter block laid out once, the way the
        driver takes it (an array of pointers to the argument values). A call then fills in
        only the arguments whose address can change, an input found where an earlier call
        left it and the results, and hands the block to the driver. None when this CuPy
        does not expose what that needs; `resident` then launches through CuPy's own call."""
        import ctypes
        try:
            from cupy_backends.cuda.api.driver import launchKernel
        except ImportError:
            return None
        inputs = {i.name for i in self.inputs}
        blocks = []
        for kernel, (grid,), (block,), args in self.arguments:
            function = getattr(getattr(kernel, "kernel", kernel), "ptr", None)   # a RawKernel wraps its Function
            if not isinstance(function, int):
                return None
            values = (ctypes.c_uint64 * len(args))()
            params = (ctypes.c_void_p * len(args))(*(ctypes.addressof(values) + 8 * k for k in range(len(args))))
            moving = []              # (slot, an input's name or None for a result, where it is otherwise)
            for k, (name, pack, off) in enumerate(args):
                if pack is None:
                    moving.append((k, None, off * 4))
                else:
                    values[k] = pack.device.data.ptr + off * pack.dtype.itemsize
                    if name in inputs:
                        moving.append((k, name, values[k]))
            blocks.append((function, grid, block, values, params, ctypes.addressof(params), tuple(moving)))
        return launchKernel, getattr(self.cp.cuda.runtime, "_ensure_context", None), blocks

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
        self.pending = None
        if stream.ptr:
            stream.synchronize()         # only the default stream makes the copy below wait
        self.results.copy(_TO_HOST)      # a blocking copy: every upload and every launch has finished
        out = {name: self.results.slot(name).copy() for name in self.results.sizes}
        for name in self.prog.outputs:   # an output that is an input passed straight through
            if name not in out:
                kind = self.reals if name in self.reals.sizes else self.indices
                held = np.asarray(self.uploaded[name]).reshape(-1) if name in kind.direct else kind.slot(name)
                out[name] = held.astype(np.float32)
        return out

    def resident(self, inputs: dict) -> dict:
        """Like a call, but the results stay on the device: each output is a `Resident`
        in an allocation of this call's own, and is downloaded only if it is read. An
        input may be a `Resident` from an earlier call: its kernels then read it in place."""
        cp = self.cp
        stream = cp.cuda.get_current_stream()
        found = {n: g.ptr for n, g in inputs.items() if isinstance(g, Resident)}
        try:
            self._upload({n: g for n, g in inputs.items() if n not in found})
        except BaseException:
            stream.synchronize()
            self.uploaded.clear()
            raise
        out = cp.empty(max(self.results.total, 1), dtype=np.float32)
        base = out.data.ptr
        if self.direct is not None:
            launch, ensure_context, blocks = self.direct
            if ensure_context is not None:
                ensure_context()
            queue = stream.ptr
            for function, grid, block, values, _, params, moving in blocks:
                for slot, name, where in moving:
                    values[slot] = base + where if name is None else found.get(name, where)
                launch(function, grid, 1, 1, block, 1, 1, 0, queue, params, 0)
        else:
            for kernel, grid, block, args in self.arguments:
                kernel(grid, block, tuple(np.uint64(found[a] if a in found else
                                                     base + off * 4 if pack is None else
                                                     pack.device.data.ptr + off * pack.dtype.itemsize)
                                          for a, pack, off in args))
        self.pending = stream.record()   # nothing waited for the uploads: the next one must
        results = {name: Resident(out, off, self.results.sizes[name], stream)
                   for name, off in self.results.offset.items()}
        for name in self.prog.outputs:   # an output that is an input passed straight through
            if name not in results:
                results[name] = inputs[name]
        return results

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
            pack = self.indices if i.kind == "index" else self.reals
            span = staged[id(pack)]
            given = inputs.get(i.name, _ABSENT)
            if given is _ABSENT or (self.immutable_inputs and self.uploaded.get(i.name) is given):
                # Not uploaded: still on the device, or (`resident`) read where a call left it.
                if span is not None:                                   # do not copy this one along
                    pack.copy(_TO_DEVICE, span, stream)
                    staged[id(pack)] = None
                continue
            if self.pending is not None:  # the host mirror may still be on its way to the device
                self.pending.synchronize()
                self.pending = None
            if i.name in pack.direct:
                # A large input: no mirror. Nothing queued may still be reading the buffer.
                self.cp.cuda.get_current_stream().synchronize()
                pack.put(i.name, np.asarray(given))
                self.uploaded[i.name] = given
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
