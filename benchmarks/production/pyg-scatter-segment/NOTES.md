# pyg-scatter-segment

## Provenance

- Kernel: pytorch_scatter `csrc/cuda/scatter_cuda.cu` @ f514c10f920b5aeed2eb162092f0ad20d3edee52,
  lines 13-32 (`scatter_kernel<scalar_t, REDUCE>`), the pinned range. Despite the benchmark name,
  the pinned lines are the atomic scatter kernel only; the segment_csr / segment_coo kernels
  (`segment_*_cuda.cu`) are not part of this entry.
- Helpers inlined, same commit:
  - `Reducer<scalar_t, REDUCE>::atomic_write`, `csrc/cuda/reducer.cuh` lines 102-113;
  - `atomAdd(float *, float)`, `csrc/cuda/atomics.cuh` lines 166-168 (`atomicAdd(address, val);`).
- External (ATen, PyTorch): `at::cuda::detail::TensorInfo<int64_t, int>` and
  `at::cuda::detail::IndexToOffset<int64_t, int, -1>::get` (`aten/src/ATen/cuda/detail/TensorInfo.cuh`).
  Kept as written; kernel.cu carries only declarations (see "Changes").
- Host launcher: `scatter_cuda`, same file lines 58-138. It computes `B = prod(src.size(i), i < dim)`,
  `E = src.size(dim)`, `K = src.numel() / (B * E)`, `N = out.size(dim)`,
  `index_info = getTensorInfo<int64_t, int>(index)` (no dim collapsing), dispatches
  `AT_DISPATCH_ALL_TYPES_AND2(Half, BFloat16, ...)` and `AT_DISPATCH_REDUCTION_TYPES(reduce, ...)`,
  fills `out` with `Reducer::init()` only when no `out` was given, and launches
  `scatter_kernel<scalar_t, REDUCE><<<BLOCKS(src.numel()), THREADS, 0, stream>>>(src_data, index_info,
  out_data, E, K, N, src.numel())` with `THREADS = 256`, `BLOCKS(N) = (N + 255) / 256`.
  `scatter_arg_kernel` is launched only for MIN / MAX.
- Caller: `csrc/scatter.cpp` `ScatterSum::forward` (registered as `torch_scatter::scatter_sum`, also
  used by `ScatterMean`): `index = broadcast(index, src, dim)` (a 1-D index is unsqueezed and
  `expand`ed to src's shape, i.e. a stride-0 view), then `scatter_fw(..., "sum")` -> `scatter_cuda`.
  (The Python `torch_scatter.scatter_sum` uses `Tensor.scatter_add_` instead; the C++ op is the one
  that reaches this kernel with reduce = "sum".)
- Reference semantics: `out.scatter_add_(dim, index, src)` / torch_scatter docs:
  `out[..., index[..., e, ...], ...] += src[..., e, ...]`.
- License: MIT (Copyright (c) 2020 Matthias Fey).
- Raw upstream copies (not in the repo): scratchpad `upstream/pyg-scatter-segment/`
  (scatter_cuda.cu, reducer.cuh, atomics.cuh, utils.cuh, scatter_cuda.h, scatter.cpp, scatter.py,
  TensorInfo.cuh from pytorch@7c9dacc9, LICENSE).

## Instantiation

- `scalar_t = float` (fp32 arm of `AT_DISPATCH_ALL_TYPES_AND2`).
- `REDUCE = SUM` (`reduce = "sum"`, `torch_scatter::scatter_sum`). SUM is the most used reduction and
  the one whose `atomAdd(float*)` is the hardware `atomicAdd`; MUL/DIV/MIN/MAX go through CAS loops.
- `dim = 0`, `optional_out` given: `out` is updated in place and not filled (so the kernel is the whole
  computation: `ret = out + scatter`). With `out` absent the host fills zeros first, which is the same
  kernel on a zero `out`.
- index: 1-D int64 of length E, broadcast by `broadcast()` to `[E, K]` with strides `(1, 0)`, the
  standard PyG edge-index-to-node-features pattern.

## Shapes

src `[40, 8]` (B = 1, E = 40, K = 8), index `[40]` (values < N = 12), out `[12, 8]`.
numel = 320 > 256, so the launch has 2 blocks of 256 (the second partly masked by
`thread_idx < numel`). Several edges hit each node (40 edges over 12 nodes), so the atomics really
collide. B = 1 because PyG scatters along dim 0; `b` is 0 for every active thread.

## Spec

Written from the definition, not the kernel:
`ret[n, k] = out_data[n, k] + sum_e [index[e] == n] * src_data[e, k]`. Lemma has no
scatter / index_add primitive, so the function is built from core nodes (`core.Sum` over a
`core.Select` on an index read), as in torchsparse-gather-scatter. Inputs are named after the
kernel's buffers (`src_data`, `out_data`; `out` would be renamed `out_` by Lemma). Index tensor is
int32 in Lemma (int64 upstream).
Numerical check: the traced spec, evaluated by Lemma's reference path on random inputs, agrees with a
Python simulation of the kernel (IndexToOffset with sizes (40, 8), strides (1, 0), then
`out[b*N*K + idx*K + k] += src[t]` for t < 320) to 7e-7.

## Changes made while flattening (check against upstream lines 13-32)

1. `template <typename scalar_t, ReductionType REDUCE>` dropped; `scalar_t` -> `float`, `REDUCE` = SUM.
2. Kernel parameters `int E, int K, int N, int numel` removed and declared as
   `const int E = 40; const int K = 8; const int N = 12; const int numel = 320;` at the top of the body.
3. `src_data`, `index_info`, `out_data` keep their upstream names (spec inputs are named after them;
   the spec's `index` is the tensor behind `index_info.data`).
4. `Reducer<scalar_t, REDUCE>::atomic_write(out_data + b * N * K + idx * K + k, src_data[thread_idx]);`
   inlined: the SUM arm `atomAdd(address, val)` and then `atomAdd(float*, float)`'s body
   `atomicAdd(address, val)`, giving
   `atomicAdd(out_data + b * N * K + idx * K + k, src_data[thread_idx]);`. The dead MUL/DIV/MIN/MAX arms
   (`if (REDUCE == ...)` constant conditions) are dropped.
5. Declarations added for clang (no bodies, not upstream code): `typedef long long int64_t;`;
   `__device__ float atomicAdd(float *address, float val);` (CUDA builtin, as fa2-fwd/gsplat do for
   intrinsics); `namespace at::cuda::detail { struct TensorInfo<T, IndexType> { T *data;
   IndexType sizes[25]; IndexType strides[25]; int dims; }; IndexToOffset<T, IndexType, Dims>;
   IndexToOffset<T, IndexType, -1>::get(IndexType, const TensorInfo<T, IndexType> &); }`. The `get`
   declaration is `__device__` only (upstream: `__host__ __device__`), because Lemma reserves `__host__`.
6. `// lemma:` lines: buffer shapes, `update ret out_data` (out is updated in place), and
   `launch scatter_kernel grid 2 block 256` (= `BLOCKS(320)`, `THREADS`, no dynamic shared memory).
7. Comments: no string literals in kernel.cu (the screen refuses `"` even in comments).

Nothing else changed: index arithmetic, the `thread_idx < numel` guard, `int b` / `int k`,
the IndexToOffset call, the `int64_t idx` load and the atomic are as upstream.

## Baseline verdict

`python benchmarks/production/run.py pyg-scatter-segment -v --timeout 300`:
**refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: candidate: only function definitions may appear at the top level, found TypedefDecl int64_t`

(Before that, with my first draft of the declarations: `no string literals` (quote in a comment),
`the name '__host__' is reserved` (declaration), `use of undeclared identifier 'atomicAdd'`.)

## Blockers (whole kernel)

Found by reading the kernel and by scratch probes (scratch copies only; kernel.cu unchanged):

1. Top-level non-function declarations: `typedef long long int64_t;`, `namespace at { ... }`,
   struct templates, and a bodiless `__device__ float atomicAdd(...)` prototype are refused
   (`only function definitions may appear at the top level, found TypedefDecl / UnsupportedNAMESPACE /
   FunctionDecl atomicAdd`). Lemma's prelude has no `int64_t` and no `atomicAdd`
   (`use of undeclared identifier 'atomicAdd'` without the prototype). Front end.
2. Struct-by-value kernel parameter `const at::cuda::detail::TensorInfo<int64_t, int> index_info`
   with its `data` pointer read as `index_info.data[offset]`: Lemma's parameters are pointers to
   floats/ints only. Needs: bind a TensorInfo parameter to an index buffer plus its sizes/strides/dims
   (host-known constants for the chosen shapes: sizes (40, 8), strides (1, 0), dims 2).
3. `at::cuda::detail::IndexToOffset<int64_t, int, -1>::get(thread_idx, index_info)`: an external
   ATen call; its body is a runtime loop over `info.dims` with `%`, `*` and `/=` by `sizes[i]` and
   `strides[i]` read from the struct. Needs: a model of IndexToOffset (or reading its ATen body) with
   the TensorInfo fields as constants, which for the broadcast index reduces to `thread_idx / K`.
4. 64-bit integers: `int64_t idx` local and the int64 index tensor (`unsupported type 'long long'`,
   `unsupported type 'const long long *'` in probes). Needs: read int64 index buffers/locals as
   naturals (like the narrow integer types already accepted).
5. Atomics: `atomicAdd(float *address, float val)` on a pointer expression
   `out_data + b * N * K + idx * K + k`. Needs: read `atomicAdd(p, v)` into an in-place output as a
   commutative accumulation: every thread contributes v to element p, the final value is
   `old + sum of contributions` (claim/semantics; real-number model ignores the fp32 order
   nondeterminism of the atomics, which upstream accepts).
6. Data-dependent store address (scatter): the written element is `idx * K + k` with `idx` read from
   the index buffer. With a non-atomic store (probe) the reader refuses
   `store to ret: the index q1 % 8 + index[q1 // 8] * 8 is not a row-major position of the thread and the loops around the store`;
   with `// lemma: update` it refuses `the launch that stores a row of out_data reads nothing from it`
   (`update` covers one row at `position[0]`). Needs: a scatter-add rule that turns "thread t adds
   src[t] at index[t / K] * K + t % K" into `out + sum_e [index[e] == n] src[e, k]` (the spec form),
   with multiple writers per element allowed only because the write is atomic.
7. Unused / dead index arithmetic: `int b = thread_idx / (E * K);` is 0 for every active thread and 1
   for masked threads 320..511 (`b * N * K` must be shown in bounds only under the `thread_idx < numel`
   guard). The guard is on the flat position against a constant, which the reader accepts.
8. Spec side: no scatter / index_add primitive in lemma.nn.functional; the spec is built from
   `core` nodes. Index values must be < N (upstream does not check them; out-of-range writes are UB).

The README's "warp shuffles / block reductions" blocker does not apply to the pinned kernel
(no shuffles, no CUB); it belongs to the segment_* kernels of the same library.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/pyg-scatter-segment/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC's front end accepted the text but the PTX step
failed: `ptxas fatal : Unresolved extern function '_ZN2at4cuda6detail13IndexToOffsetIxiLin1EE3getEiRKNS1_10TensorInfoIxiEE'`.
The port declared `IndexToOffset<T, IndexType, -1>::get` without a body (a stub of an ATen class), so the kernel
called nothing. This supersedes change 5 above (the declarations "for clang"):

1. The stub `namespace at { namespace cuda { namespace detail { ... } } }` is replaced by the real
   `TensorInfo<T, IndexType>`, `IndexToOffset<T, IndexType, Dims>` and its `IndexToOffset<T, IndexType, -1>`
   specialization of `aten/src/ATen/cuda/detail/TensorInfo.cuh` at the pinned PyTorch commit
   7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962 (lines 7-36 and 74-114), verbatim, with `__host__ __device__`
   as upstream has it. Left out: the host-only members of `TensorInfo` (the two constructors, `reduceDim`,
   `collapseDims`, which need ATen, `TORCH_CHECK` and `std::get`) and `#pragma once` / the ATen include. The
   namespace is written `namespace at { namespace cuda { namespace detail {` (nested, c++14 form) as before.
2. `#define MAX_TENSORINFO_DIMS 25` is as upstream; the stub had the literal 25.
3. `__device__ float atomicAdd(float *address, float val);` deleted: NVRTC declares `atomicAdd(float*, float)`
   itself. `typedef long long int64_t;` stays (NVRTC has no host headers).

The kernel function is untouched by this change: `at::cuda::detail::IndexToOffset<int64_t, int, -1>::get(
thread_idx, index_info)` now resolves to the real function.
