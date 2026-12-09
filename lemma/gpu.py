"""Run CUDA kernels.  Optional: needs cupy (which compiles through NVRTC)."""
from __future__ import annotations

import numpy as np

from . import core, cuda
from .core import Program

BLOCK = 256
_TO_DEVICE, _TO_HOST = 1, 2          # cudaMemcpyKind
_CHUNK = 16384                       # elements staged before their upload is started
_DIRECT = 1 << 22                    # an input of this many elements is not mirrored on the host
_ABSENT = object()
_NUMBER = object()                   # in a launch's argument list: an `int` passed by value, not a buffer
_UPDATED = object()                  # ... an input that the launches update in place: its storage is set per call
_CAST = object()                     # ... a buffer of another element type (`_Typed`): its storage is fixed

# Element types an exact-PTX launch (`LEMMA_PTX_VERIFY=1`) may store a buffer as, besides
# float and int, by the CUDA name the proof's buffer contract certified
# (`symbolic.buffer_contract`): kind, the numpy type that holds the bits.
# bfloat16 has no numpy type; its 16 bits are held as uint16 (`_to_bf16`, `_from_bf16`).
TYPED = {"half": ("real", np.float16), "__half": ("real", np.float16), "double": ("real", np.float64),
         "__nv_bfloat16": ("real", np.uint16),
         "signed char": ("index", np.int8), "unsigned char": ("index", np.uint8),
         "short": ("index", np.int16), "unsigned short": ("index", np.uint16)}


class Consumed(RuntimeError):
    """The elements were on the device and a later call updated them in place."""


def _alone(updated, spans: dict) -> set:
    """Which of the inputs a call updates lie on the device in memory that no other input
    of the call lies in. `spans` gives, for every input that is on the device, the bytes it
    occupies as (first, one past the last). Only these are updated where they are."""
    return {name for name in updated if name in spans and not any(
        other != name and first < spans[name][1] and spans[name][0] < last
        for other, (first, last) in spans.items())}


def _aligned(n: int) -> int:
    """n elements, rounded up to a multiple of four: 16 bytes of float32 or int32."""
    return -(-n // 4) * 4


def available() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def device_arch() -> str | None:
    """The current device as an NVRTC virtual architecture (compute_XY), or None."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return f"compute_{cp.cuda.Device().compute_capability}"
    except Exception:
        pass
    return None


def cuda_path() -> str | None:
    """The CUDA toolkit cupy found (its headers and libraries), or None."""
    try:
        import cupy
        return cupy.cuda.get_cuda_path() or None
    except Exception:
        return None


def nvrtc_ptx(source: str, name: str, options, names=()) -> tuple[str, dict[str, str]]:
    """PTX text from NVRTC for `source`, and each of `names` (C++ name expressions) keyed by
    the lowered symbol it compiles to. A compile error raises RuntimeError with NVRTC's log.
    The one place the PTX verifier reaches NVRTC (through cupy), so `lemma.ptx` imports no
    array library."""
    from cupy_backends.cuda.libs import nvrtc
    program = nvrtc.createProgram(source, name, (), ())
    try:
        for n in names:
            nvrtc.addNameExpression(program, n)
        nvrtc.compileProgram(program, list(options))
        symbols = {nvrtc.getLoweredName(program, n): n for n in names}
        return nvrtc.getPTX(program).decode().removesuffix("\0"), symbols
    except nvrtc.NVRTCError as exc:
        raise RuntimeError(nvrtc.getProgramLog(program).strip() or str(exc)) from exc
    finally:
        nvrtc.destroyProgram(program)


def nvrtc_version() -> str:
    """CuPy's and NVRTC's versions, as the parity report states them."""
    import cupy
    from cupy_backends.cuda.libs import nvrtc
    return f"CuPy {cupy.__version__}, NVRTC {'.'.join(map(str, nvrtc.getVersion()))}"


def check_ptx(ptx_text, ptx_sha256) -> None:
    """The PTX handed to the GPU is the PTX that was proved: its SHA-256 must be the one the
    proof recorded. Anything else (a missing text, a missing digest, one changed byte) is
    refused before a module is loaded."""
    import hashlib
    if not isinstance(ptx_text, str) or not ptx_text or not isinstance(ptx_sha256, str) or not ptx_sha256:
        raise ValueError("exact-PTX launch needs both the proved PTX text and its SHA-256")
    got = hashlib.sha256(ptx_text.encode()).hexdigest()
    if got != ptx_sha256:
        raise ValueError(f"PTX does not match its proof: SHA-256 {got} is not the proved {ptx_sha256}")


def _nvjitlink():
    """libnvJitLink from the toolkit NVRTC came from, or None."""
    import ctypes
    import ctypes.util
    import os
    names = []
    root = cuda_path()
    for lib in ("lib", "lib64") if root else ():
        folder = os.path.join(root, lib)
        if os.path.isdir(folder):
            names += sorted((os.path.join(folder, f) for f in os.listdir(folder)
                             if f.startswith("libnvJitLink.so")), reverse=True)
    found = ctypes.util.find_library("nvJitLink")
    names += [found] if found else []
    names += ["libnvJitLink.so.13", "libnvJitLink.so.12", "libnvJitLink.so"]
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _assemble(ptx_text: str, sm: str) -> bytes:
    """The proved PTX assembled to a cubin for `sm` by nvJitLink (ptxas of NVRTC's own
    toolkit). Only the assembler runs: the PTX is input, byte for byte."""
    import ctypes
    lib = _nvjitlink()
    if lib is None:
        raise RuntimeError("the driver cannot load this PTX and libnvJitLink was not found")
    handle = ctypes.c_void_p()
    options = (ctypes.c_char_p * 1)(f"-arch={sm}".encode())
    data = ptx_text.encode()

    def log():
        size = ctypes.c_size_t()
        if lib.nvJitLinkGetErrorLogSize(handle, ctypes.byref(size)) or not size.value:
            return ""
        buf = ctypes.create_string_buffer(size.value)
        lib.nvJitLinkGetErrorLog(handle, buf)
        return buf.value.decode(errors="replace").strip()

    if lib.nvJitLinkCreate(ctypes.byref(handle), 1, options):
        raise RuntimeError(f"nvJitLinkCreate failed for {sm}")
    try:
        for step, status in (("add", lambda: lib.nvJitLinkAddData(handle, 2, data, ctypes.c_size_t(len(data)),
                                                                   b"proved.ptx")),     # NVJITLINK_INPUT_PTX
                             ("complete", lambda: lib.nvJitLinkComplete(handle))):
            code = status()
            if code:
                raise RuntimeError(f"nvJitLink {step} failed ({code}): {log()}")
        size = ctypes.c_size_t()
        if lib.nvJitLinkGetLinkedCubinSize(handle, ctypes.byref(size)):
            raise RuntimeError(f"nvJitLink produced no cubin: {log()}")
        cubin = ctypes.create_string_buffer(size.value)
        if lib.nvJitLinkGetLinkedCubin(handle, cubin):
            raise RuntimeError(f"nvJitLink produced no cubin: {log()}")
        return cubin.raw
    finally:
        lib.nvJitLinkDestroy(ctypes.byref(handle))


def load_ptx(cp, ptx_text: str):
    """A module from the exact proved PTX, with no second NVRTC compilation: handed to the
    driver as PTX (`cuModuleLoadData`), or, when this driver predates the PTX ISA NVRTC
    wrote, assembled by nvJitLink and the cubin handed to the driver. Returns (module, how)."""
    from cupy.cuda import function
    from cupy_backends.cuda.api.driver import CUDADriverError
    module = function.Module()
    try:
        module.load(ptx_text.encode())
        return module, "cuModuleLoadData(ptx)"
    except CUDADriverError as e:
        if "PTX" not in str(e) and "JIT" not in str(e):
            raise
    sm = f"sm_{cp.cuda.Device().compute_capability}"
    module = function.Module()
    module.load(_assemble(ptx_text, sm))
    return module, f"nvJitLink(ptx -> {sm} cubin) + cuModuleLoadData"


class Resident:
    """The elements of one tensor that a compiled call left on the device: `n` elements
    of `alloc` from `offset` on. Nothing writes them again (each call's results get an
    allocation of their own), so the next call can read them where they are.

    The one exception is a call that updates an input in place: it writes one row of this
    very memory, which then holds that call's output. The call marks this handle
    `consumed`, and from then on it gives no pointer and no elements: every tensor that
    held the old value through it fails loudly instead of reading the new one."""
    __slots__ = ("alloc", "offset", "n", "stream", "consumed")

    def __init__(self, alloc, offset: int, n: int, stream):
        self.alloc, self.offset, self.n, self.stream = alloc, offset, n, stream
        self.consumed = None         # what updated these elements in place, once something has

    @property
    def ptr(self) -> int:
        if self.consumed:
            raise Consumed(f"this tensor was updated in place by {self.consumed}: use the tensor that call returned")
        return self.alloc.data.ptr + self.offset * 4

    def download(self, shape, dtype) -> np.ndarray:
        import cupy as cp
        host = np.empty(max(self.n, 1), dtype=np.float32)
        self.stream.synchronize()            # the launches that write it were queued there
        if self.n:
            cp.cuda.runtime.memcpy(host.ctypes.data, self.ptr, self.n * 4, _TO_HOST)
        return host[:self.n].astype(dtype, copy=False).reshape(shape)


class ResidentIndex(Resident):
    """Indices on the device, as 32-bit integers: what a kernel takes as an index input.
    Every one is in [0, bound): `as_index` makes them so. A call checks that against the
    bound its proof assumes, as an upload checks indices from the host."""
    __slots__ = ("bound",)

    def __init__(self, alloc, offset: int, n: int, stream, bound: int):
        super().__init__(alloc, offset, n, stream)
        self.bound = bound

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
    return ResidentIndex(out, 0, values.n, cp.cuda.get_current_stream(), bound)


# Not part of any proof either: the conversions between the 32-bit elements this launcher
# keeps (`_Packed`, `Resident`) and a buffer a proved PTX kernel stores in another type.
# float to bfloat16 rounds to nearest, ties to even, as __float2bfloat16_rn; a NaN stays a
# (quiet) NaN. bfloat16 to float is exact.
_conversions = {}


def _converter(name: str):
    import cupy as cp
    if name not in _conversions:
        if name == "to_bf16":
            _conversions[name] = cp.ElementwiseKernel(
                "float32 x", "uint16 y",
                "unsigned int b = __float_as_uint(x);"
                "y = (b & 0x7fffffffu) > 0x7f800000u ? (unsigned short)((b >> 16) | 0x40u)"
                " : (unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);",
                "lemma_to_bf16")
        else:
            _conversions[name] = cp.ElementwiseKernel(
                "uint16 x", "float32 y", "y = __uint_as_float(((unsigned int)x) << 16);", "lemma_from_bf16")
    return _conversions[name]


class _Typed:
    """The buffers of an exact-PTX launch stored in another element type than float or int
    (`TYPED`), each in a device array of its own. An input is converted into it from the
    32-bit elements the launcher holds before the launches; an output is converted out of
    it into the results after them; a scratch buffer is only ever the kernels'.

    A real input reaches the kernel rounded once, from float32: as every real reaches the
    GPU in this launcher. An index input is an integer below its bound, which the type is
    checked to hold, so it converts exactly."""

    def __init__(self, cp, typed: dict, sizes: dict, inputs: dict, outputs: set):
        self.cp = cp
        self.arrays, self.kinds, self.into, self.out_of = {}, {}, [], []
        for name, ty in typed.items():
            kind, dtype = TYPED[ty]
            self.kinds[name] = ty
            self.arrays[name] = cp.empty(max(sizes[name], 1), dtype=dtype)
            inp = inputs.get(name)
            if inp is not None:
                if (inp.kind == "index") != (kind == "index"):
                    raise NotImplementedError(f"input {name} is {'indices' if inp.kind == 'index' else 'numbers'}, "
                                              f"and the kernels store it as {ty}")
                if kind == "index":
                    info = np.iinfo(dtype)
                    if inp.bound is None or inp.bound > int(info.max) + 1:
                        raise NotImplementedError(f"index input {name} has bound {inp.bound}, "
                                                  f"which {ty} does not hold")
                self.into.append(name)
            elif kind != "real":
                raise NotImplementedError(f"buffer {name} is stored as {ty}: only an index input may be")
            elif name in outputs:
                self.out_of.append(name)

    def ptr(self, name: str) -> int:
        return self.arrays[name].data.ptr

    def put(self, name: str, source) -> None:
        """Convert the 32-bit elements of an input (a CuPy array) into its typed array."""
        dst = self.arrays[name][:source.size]
        if self.kinds[name] == "__nv_bfloat16":
            _converter("to_bf16")(source, dst)
        else:
            dst[...] = source.astype(dst.dtype)

    def get(self, name: str, target) -> None:
        """Convert an output's typed elements into `target` (a float32 CuPy array)."""
        src = self.arrays[name][:target.size]
        if self.kinds[name] == "__nv_bfloat16":
            _converter("from_bf16")(src, target)
        else:
            target[...] = src.astype(np.float32)


def _device(cp, ptr: int, n: int, dtype):
    """n elements of `dtype` at a device address, as a CuPy array that does not own them."""
    dtype = np.dtype(dtype)
    memory = cp.cuda.UnownedMemory(ptr, max(n, 1) * dtype.itemsize, None)
    return cp.ndarray((n,), dtype=dtype, memptr=cp.cuda.MemoryPointer(memory, 0))


def _admit(expected: tuple, given: Resident) -> None:
    """Whether a tensor already on the device may be read in place as an input, expected as
    (name, kind, size, bound): the same kind and size, and, for indices, inside the bound
    the proof assumes (`lt_<name>`). Indices made for a longer axis come down and are
    checked, as an upload is; those made for this axis or a shorter one are not."""
    name, kind, size, bound = expected
    index = isinstance(given, ResidentIndex)
    if index != (kind == "index"):
        raise TypeError(f"input {name}: expected {'indices' if kind == 'index' else 'numbers'} on the device")
    if given.n != size:
        raise ValueError(f"input {name}: {given.n} elements on the device for a tensor of {size}")
    if index and bound is not None and given.bound > bound:
        a = given.download((given.n,), np.int32)
        if a.size and (a.min() < 0 or a.max() >= bound):
            raise IndexError(f"input {name}: values must be in [0, {bound})")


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
        # Every buffer starts at a multiple of 16 bytes, which a kernel that reads four floats
        # at once (`float4`) needs: a launch reading from any other address stops with an error.
        self.offset, total = {}, 0
        for name, n in sizes.items():
            if name not in self.direct:
                self.offset[name] = total
                total = _aligned(total + n)
        self.mirrored = total
        for name, n in sizes.items():
            if name in self.direct:
                self.offset[name] = total
                total = _aligned(total + n)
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

    def __init__(self, src: str, prog: Program, *, plan=None, ptx_text=None, ptx_sha256=None, symbols=None):
        # Exact PTX (`LEMMA_PTX_VERIFY=1`): the module is the PTX that was proved, checked
        # against its digest before anything is loaded, and its kernels are the PTX entries
        # the proof names. `src` is then the CUDA it was compiled from, for a reader only.
        exact = ptx_text is not None or ptx_sha256 is not None or symbols is not None
        if exact:
            check_ptx(ptx_text, ptx_sha256)
            if plan is None:
                raise ValueError("exact-PTX launch needs the launch plan that was proved")
            missing = sorted({l.kernel for l in plan.launches} - set(symbols or {}))
            if missing:
                raise ValueError(f"exact-PTX launch has no PTX entry for {', '.join(missing)}")
        self.ptx_sha256 = ptx_sha256 if exact else None
        self.ptx_loader = None
        import cupy as cp
        self.cp = cp
        self.prog = prog
        self.expected = {i.name: (i.name, i.kind, core._size(i.shape), i.bound) for i in prog.inputs}
        self.source = src            # the text NVRTC compiles
        self.launches = []           # (name, the buffers it is passed, kernel, grid, block)
        # Outputs that are an input updated in place (`// lemma: update OUTPUT INPUT`), as
        # input -> output. Such an input never sits in the storage this program keeps
        # between calls: every call gives it memory of its own, or updates it where an
        # earlier call left it.
        self.updates = {source: out for out, source in plan.updates.items()} if plan is not None else {}
        held = plan.elements if plan is not None else cuda.elements(src)
        # An exact-PTX launch may also store buffers as the types its proof certified
        # (`TYPED`); they get arrays of their own (`_Typed`). The CUDA reader's plans keep
        # float and int buffers only.
        typed = {b: t for b, t in held.items() if exact and t in TYPED}
        stored = {b: t for b, t in held.items() if t not in ("float", "int") and b not in typed}
        if stored:
            # The proof reads every floating type as reals; this launcher's memory holds
            # float and int elements only, and another type's kernel would read its bytes
            # as other numbers.
            raise NotImplementedError(
                ("the launcher allocates float, int, " + ", ".join(sorted(TYPED)) + " buffers only"
                 if exact else "the launcher allocates float and int buffers only") + "; this CUDA stores "
                + ", ".join(f"{b} as {t}" for b, t in sorted(stored.items()))
                + " (it is proved over the reals all the same)")
        if plan is not None:
            # The candidate chose its own launches (`kernels.lift`): run exactly those.
            # Its text is compiled as it stands, as C++, and NVRTC is asked for each
            # kernel's linked name: a helper may then share a name with a CUDA built-in
            # of another signature, as it may for clang.
            names = tuple(dict.fromkeys(launch.kernel for launch in plan.launches))
            if exact:
                self.module, self.ptx_loader = load_ptx(cp, ptx_text)
                function = lambda name: self.module.get_function(symbols[name])
            else:
                self.module = cp.RawModule(code=src, options=("--std=c++14",), name_expressions=names)
                function = self.module.get_function
            produced = dict(plan.buffers)
            for launch in plan.launches:
                self.launches.append((launch.kernel, launch.args, function(launch.kernel),
                                      launch.grid, launch.block))
        else:
            # One kernel per tensor, named after it: thread i computes element i. The text is
            # compiled as it stands here too, and NVRTC is asked for each kernel's linked name.
            self.sigs = cuda.signatures(src)
            names = tuple(name for name, _, _ in self.sigs)
            self.module = cp.RawModule(code=src, options=("--std=c++14",), name_expressions=names)
            produced = {name: n for name, _, n in self.sigs}
            for name, reads, n in self.sigs:
                kernel = self.module.get_function(name)
                self.launches.append((name, (name, *reads), kernel, (n + BLOCK - 1) // BLOCK, BLOCK))

        # A launch argument is a buffer, by name, or the number a declared size is in this
        # call, which is passed by value as an `int`.
        read = {r for _, args, *_ in self.launches for r in args if isinstance(r, str)} | set(prog.outputs)
        self.inputs = [i for i in prog.inputs if i.name in read and i.name not in self.updates]
        self.updated = {i.name: core._size(i.shape) for i in prog.inputs if i.name in self.updates}
        if set(typed) & set(self.updated):
            raise NotImplementedError("an input updated in place is a float buffer: "
                                      + ", ".join(f"{b} is {typed[b]}" for b in sorted(set(typed) & set(self.updated))))
        sizes = {**{i.name: core._size(i.shape) for i in prog.inputs}, **produced}
        self.typed = _Typed(cp, typed, sizes, {i.name: i for i in self.inputs}, set(prog.outputs)) if typed else None
        self.reals = _Packed(cp, {i.name: core._size(i.shape) for i in self.inputs if i.kind != "index"}, np.float32,
                             direct={i.name for i in self.inputs if core._size(i.shape) >= _DIRECT})
        self.indices = _Packed(cp, {i.name: core._size(i.shape) for i in self.inputs if i.kind == "index"}, np.int32)
        self.results = _Packed(cp, {name: produced[name] for name in prog.outputs if name in produced}, np.float32)
        self.scratch = _Packed(cp, {name: n for name, n in produced.items() if name not in self.results.sizes},
                               np.float32)
        self.uploaded: dict[str, object] = {}     # input -> the array whose elements the device holds
        self.pending = None          # an event after the last uploads `resident` queued from the host mirror
        buffers = {**self.reals.views, **self.indices.views, **self.scratch.views, **self.results.views}
        # An updated input has no view here: `__call__` fills in the one of the call (None until then).
        if self.typed is not None:
            buffers.update(self.typed.arrays)       # the kernels see a typed buffer's own array
        self.calls = [(kernel, (grid,), (block,),
                       tuple(np.int32(a) if not isinstance(a, str) else None if a in self.updated else buffers[a]
                             for a in args), args)
                      for _, args, kernel, grid, block in self.launches]
        # Where each updated input lies in a call's own allocation, in elements, when the
        # call has to bring it from the host.
        self.fresh, total = {}, 0
        for name, n in self.updated.items():
            self.fresh[name] = total
            total = _aligned(total + n)
        self.fresh_total = total
        # For `resident`: where each launch argument lives, as (pack or None for the
        # results, offset in elements). Inputs may instead be found where a call left them.
        where = {}
        for pack in (self.reals, self.indices, self.scratch):
            for name, off in pack.offset.items():
                where[name] = (pack, off)
        for name, off in self.results.offset.items():
            where[name] = (None, off)
        self.arguments = [(kernel, (grid,), (block,),
                           tuple((None, _NUMBER, a) if not isinstance(a, str) else
                                 (a, _UPDATED, self.fresh[a]) if a in self.updated else
                                 (a, _CAST, self.typed.ptr(a)) if a in typed else (a, *where[a]) for a in args))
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
                if pack is _NUMBER:
                    values[k] = off      # an `int`, by value: the driver reads its four bytes from this slot
                elif pack is _CAST:
                    values[k] = off      # a typed buffer's own array: it does not move
                elif pack is _UPDATED:
                    moving.append((k, name, _UPDATED))
                elif pack is None:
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
        own = None
        if self.updated:
            # The inputs this program updates in place: a copy of each in memory of this call.
            own = self.cp.empty(max(self.fresh_total, 1), dtype=np.float32)
            for name, n in self.updated.items():
                self._bring(inputs[name], own.data.ptr + self.fresh[name] * 4, n, name)
        if self.typed is not None:
            for name in self.typed.into:
                pack = self.indices if name in self.indices.sizes else self.reals
                self.typed.put(name, pack.views[name])
        for kernel, grid, block, views, names in self.calls:
            if own is not None:
                views = tuple(own[self.fresh[a]:self.fresh[a] + self.updated[a]] if v is None else v
                              for v, a in zip(views, names))
            kernel(grid, block, views)
        if self.typed is not None:
            for name in self.typed.out_of:
                self.typed.get(name, self.results.views[name])
        self.pending = None
        if stream.ptr:
            stream.synchronize()         # only the default stream makes the copy below wait
        self.results.copy(_TO_HOST)      # a blocking copy: every upload and every launch has finished
        out = {name: self.results.slot(name).copy() for name in self.results.sizes}
        for name, n in self.updated.items():
            stream.synchronize()
            out[self.updates[name]] = self.cp.asnumpy(own[self.fresh[name]:self.fresh[name] + n])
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
        found = {}
        for n, g in inputs.items():
            if isinstance(g, Resident):
                if n in self.expected:
                    _admit(self.expected[n], g)
                found[n] = g.ptr
        try:
            self._upload({n: g for n, g in inputs.items() if n not in found and n not in self.updated})
        except BaseException:
            stream.synchronize()
            self.uploaded.clear()
            raise
        # An updated input that an earlier call left on the device is updated where it is,
        # if it is alone there. Two tensors can hold one allocation (`Tensor.assign`), and a
        # row stored through one name would then show through the other: an updated input
        # whose elements another input of this call also lies in is copied first, like one
        # that comes from the host, into this call's allocation after the results.
        alone = _alone(self.updated, {n: (found[n], found[n] + g.n * 4) for n, g in inputs.items()
                                      if n in found}) if self.updated else ()
        brought = [n for n in self.updated if n not in alone]
        extra = self.fresh_total if brought else 0
        out = cp.empty(max(self.results.total + extra, 1), dtype=np.float32)
        base = out.data.ptr
        after = base + self.results.total * 4
        for name in brought:
            given = inputs[name]
            if isinstance(given, Resident):
                # Shared with another input. It comes down and goes up again: slow, rare, and
                # made of the two copies every other path already uses.
                given = given.download((self.updated[name],), np.float32)
            self._bring(given, after + self.fresh[name] * 4, self.updated[name], name)

        def updated_at(name):
            return found[name] if name in alone else after + self.fresh[name] * 4

        if self.typed is not None:
            for name in self.typed.into:
                pack = self.indices if name in self.indices.sizes else self.reals
                n = pack.sizes[name]
                self.typed.put(name, _device(cp, found[name], n, pack.dtype) if name in found
                               else pack.views[name])

        if self.direct is not None:
            launch, ensure_context, blocks = self.direct
            if ensure_context is not None:
                ensure_context()
            queue = stream.ptr
            for function, grid, block, values, _, params, moving in blocks:
                for slot, name, where in moving:
                    values[slot] = (base + where if name is None else
                                    updated_at(name) if where is _UPDATED else found.get(name, where))
                launch(function, grid, 1, 1, block, 1, 1, 0, queue, params, 0)
        else:
            for kernel, grid, block, args in self.arguments:
                kernel(grid, block, tuple(np.int32(off) if pack is _NUMBER else
                                          np.uint64(off) if pack is _CAST else
                                          np.uint64(updated_at(a) if pack is _UPDATED else
                                                    found[a] if a in found else
                                                    base + off * 4 if pack is None else
                                                    pack.device.data.ptr + off * pack.dtype.itemsize)
                                          for a, pack, off in args))
        if self.typed is not None:
            for name in self.typed.out_of:
                off = self.results.offset[name]
                self.typed.get(name, out[off:off + self.results.sizes[name]])
        self.pending = stream.record()   # nothing waited for the uploads: the next one must
        results = {name: Resident(out, off, self.results.sizes[name], stream)
                   for name, off in self.results.offset.items()}
        for name, n in self.updated.items():
            given = inputs[name]
            if name in alone:
                # The same elements, now the output: the handle that held the input is spent.
                results[self.updates[name]] = Resident(given.alloc, given.offset, n, stream)
                given.consumed = "a later call"
            else:
                results[self.updates[name]] = Resident(out, self.results.total + self.fresh[name], n, stream)
        for name in self.prog.outputs:   # an output that is an input passed straight through
            if name not in results:
                results[name] = inputs[name]
        return results

    def _bring(self, given, address: int, n: int, name: str) -> None:
        """Copy an updated input from the host to its place for this call. The copy has
        finished when this returns."""
        source = np.ascontiguousarray(given, dtype=np.float32).reshape(-1)
        if source.size != n:
            raise ValueError(f"{name}: {source.size} elements for a buffer of {n}")
        if n:
            self.cp.cuda.runtime.memcpy(address, source.ctypes.data, n * 4, _TO_DEVICE)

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
