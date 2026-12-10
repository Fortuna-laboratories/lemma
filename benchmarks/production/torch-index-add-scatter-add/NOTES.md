# torch-index-add-scatter-add: PyTorch index_add_ on CUDA (indexFuncSmallIndex, atomicAdd)

## Provenance

- Kernel: `aten/src/ATen/native/cuda/Indexing.cu` @ `7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962`.
  The pinned range L1540-L1629 holds two kernels:
  - lines 1533-1578 `indexFuncSmallIndex` (each thread loops over all index entries, then grid-strides
    over the slice), launched by `SMALL_INDEX` when `numIndex <= 16`;
  - lines 1580-1629 `indexFuncLargeIndex` (one grid-stride loop over source elements, index read
    per element), launched by `LARGE_INDEX` when `numIndex > 16`.
  One `index_add_` call launches exactly one of them. This entry ports `indexFuncSmallIndex`, the
  kernel upstream dispatches at small shapes (5 indices). `indexFuncLargeIndex` is not launched at
  this instantiation and is not in kernel.cu (rule 5); it would be a separate entry with
  `numIndex >= 17` (and `IndexIsMajor` true/false variants).
- Host side, same file: `index_add_cuda_impl` (lines 1949-2132: deterministic path, CUDA >= 12.8
  scatter_add_ fast path, `SMALL_INDEX` / `LARGE_INDEX` macros at 2026-2043, grid/block at
  2045-2050, dispatch at 2052-2105), `getSliceSize` (1485-1531), `TORCH_IMPL_FUNC(index_add_cuda_out)`
  (2352-2355), `ReduceAdd` / `reduce_add` (1040-1057), `getDefaultMaxThreadsPerBlock` (61).
- Helpers, same commit: `aten/src/ATen/cuda/detail/TensorInfo.cuh` (TensorInfo lines 9-36,
  IndexToOffset primary template lines 75-94, the `-1` specialization 96-114 is not used here; there is
  no `-2` specialization, so `IdxDim = -2` uses the primary template), `aten/src/ATen/CollapseDims.h`
  (host collapse_dims, used to derive the TensorInfo values), `aten/src/ATen/native/cuda/KernelUtils.cuh`
  (re-exports `torch::headeronly::fastAtomicAdd`), `torch/headeronly/cuda/KernelUtils.h` lines 242-268
  (`fastSpecializedAtomicAdd` for non-Half/BFloat16, `fastAtomicAdd`), `torch/headeronly/cuda/Atomic.h`
  lines 268-270 (`gpuAtomicAdd(float*, float)` = `atomicAdd`) and 383-385 (`gpuAtomicAddNoReturn(float*,
  float)`, non-ROCm).
- Upstream copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/torch-index-add-scatter-add/`
  (Indexing.cu, TensorInfo.cuh, CollapseDims.h, KernelUtils.cuh, HOKernelUtils.h, HOAtomic.h,
  IndexUtils.cu[h], Atomic.cuh).
- License: BSD-3-Clause (PyTorch).

## Instantiation and shapes

Call: `torch.index_add(self, 1, index, source, alpha=0.5)` (or `self.index_add_(...)`), self fp32
[129, 4], index int32 [5] = [2, 0, 2, 3, 0], source fp32 [129, 5]. CUDA build, deterministic
algorithms off.

Dispatch through `index_add_cuda_impl`:
- not deterministic, so not `index_put_`;
- the CUDA >= 12.8 fast path (`dim == 0 && alpha == 1 && ...` -> `scatter_add_`) is not taken: dim = 1
  (and alpha = 0.5). This is why dim = 1 / alpha != 1 was chosen: with dim = 0 and alpha = 1 a current
  build never reaches indexFunc*.
- `canUse32BitIndexMath` holds for all three tensors -> `IndexType = unsigned int`;
  `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND4` with float -> `scalar_t = float`;
  `AT_DISPATCH_INDEX_TYPES` with int32 -> `index_t = int`.
- `selfInfo`: sizes [129, 4], strides [4, 1]; `collapseDims(1)` keeps 2 dims (dim 1 is excluded,
  dim 0 has nothing to merge with), returns selfAddDim = 1; `reduceDim(1)` -> sizes [129, 1].
  `sourceInfo`: sizes [129, 5] strides [5, 1] -> sizes [129, 1], sourceAddDim = 1, dims 2.
  `indexInfo`: sizes [5], strides [1], dims 1 (contiguous).
- `numIndex = 5 <= 16` and `selfInfo.dims == 2 && sourceInfo.dims == 2 && indContig` ->
  `SMALL_INDEX(float, int, unsigned int, 2, 2, -2)`, i.e.
  `indexFuncSmallIndex<float, int, unsigned int, 2, 2, -2, ReduceAdd>` with arguments
  (selfInfo, sourceInfo, indexInfo, 1, 1, sliceSize = 129, selfAddDimSize = 4, selfNumel = 516,
  reduce_add, alpha_value = 0.5f).
- `smallIndexGrid = min(ceil_div(129, 128), 8 * SMs) = 2`, `smallIndexBlock = min(129, 128) = 128`,
  no dynamic shared memory.

Why these shapes: sliceSize = 129 is the smallest that gives two blocks (sliceSize <= 128 gives one
block); the second block has one live thread, so the grid-stride bound `linearIndex < innerSize` is
exercised. numIndex = 5 (<= 16, small-index path) with repeated entries (2 and 0 twice) so that the
atomic accumulation of several index entries into one destination column is exercised, and column 1
is never indexed (stays `self`). N = 4 keeps the destination small.

## Spec

`ret[r, c] = self[r, c] + sum_{i < 5} [index[i] == c] * (0.5 * source[r, i])`, from the PyTorch doc
of index_add_ (`self[:, index[i]] += alpha * source[:, i]` for dim = 1). Traced as

    def ret[v0:129, v1:4] = self[v0, v1] + sum[v2:5](select(index[v2] == v1, 0.5 * source[v0, v2], 0.0))

Checked: the spec evaluated by Lemma's interpreter matches a numpy index_add reference (max abs diff
9e-8, fp32 inputs vs fp64 reference), and a scratch Python simulation of the flattened kernel's exact
loops and IndexToOffset arithmetic (2 x 128 threads) matches the same reference exactly.

Spec gaps:
- Lemma's PyTorch-style surface has no `index_add` / `scatter_add` / `index_put_(accumulate=True)`;
  spec.py builds the tensor from core nodes (`IRead`, `Select`, `Sum`), as torchsparse-gather-scatter
  does.
- The CUDA precondition `index[i] < self.size(dim)` (CUDA_KERNEL_ASSERT) is the traced bound
  `index[5] < 4`; negative indices (PyTorch errors) are outside Lemma's natural-number index model.
- Real arithmetic: atomics make the fp32 summation order across index entries nondeterministic in
  general (here each destination element is owned by one thread, which adds its terms in srcIndex
  order); over the reals this does not matter.

## Changes made while flattening (check against upstream)

1. Template instantiation (rule 1): `indexFuncSmallIndex<T = float, IndicesType = int, IndexType =
   unsigned int, DstDim = 2, SrcDim = 2, IdxDim = -2, func_t = ReduceAdd>`; `T`, `IndicesType`,
   `IndexType` substituted textually; template header dropped.
2. `cuda::detail::TensorInfo<T, IndexType>` instantiated three times as `TensorInfo_float_uint`,
   `TensorInfo_cfloat_uint` (`const float`), `TensorInfo_cint_uint` (`const int`), namespace
   qualification dropped. Kept: the data members and the `__host__ __device__ isContiguous()`
   (unused). Removed as host code (rule 5): the two constructors (host-only, contain TORCH_CHECK),
   `reduceDim`, `collapseDims` (host-only). `#define MAX_TENSORINFO_DIMS 25` copied.
3. `cuda::detail::IndexToOffset<T, IndexType, Dims>` instantiated as `IndexToOffset_float_uint_2`,
   `IndexToOffset_cfloat_uint_2`, `IndexToOffset_cint_uint_m2`; `Dims` substituted (`Dims - 1` ->
   `2 - 1` and `-2 - 1`); the -2 instance is the primary template (no -2 specialization exists at this
   commit). Calls `cuda::detail::IndexToOffset<...>::get(...)` renamed to the instantiated names.
4. `ReduceAdd` (Indexing.cu 1040-1056): `operator()` instantiated for `scalar_t = float`, `#if
   defined(USE_ROCM)` resolved to the `#else` arm; `C10_DEVICE` expanded to `__device__`. The global
   `static ReduceAdd reduce_add;` (host object passed by const reference) is not copied; see 7.
5. `fastAtomicAdd<float, int64_t>`, `fastSpecializedAtomicAdd<float, int64_t>` (the
   `!is_same<Half> && !is_same<BFloat16>` overload; enable_if dropped), `gpuAtomicAddNoReturn(float*,
   float)` (non-ROCm arm), `gpuAtomicAdd(float*, float)` copied verbatim (instantiated). `atomicAdd`
   stays as written. `#include <cstdint>` added for `int64_t` (upstream gets it transitively).
6. `CUDA_KERNEL_ASSERT(dstIndex < dstAddDimSize);` removed (rule 5, assert).
7. Kernel parameters (rule 3, see "Judgment call" below): the three `TensorInfo` struct arguments are
   replaced by their buffers `float* self` (dst.data, i.e. `result`, which is `self` for index_add_),
   `const float* source` (src.data), `const int* index` (indices.data), and the struct values are
   built as const locals with the SAME names (`dst`, `src`, `indices`) and the values the host gives
   them at these shapes (sizes/strides/dims from collapseDims + reduceDim above). The scalar
   parameters `dstAddDim = 1`, `srcAddDim = 1`, `innerSize = 129`, `dstAddDimSize = 4`,
   `dstNumel = 516`, `alpha = 0.5f` become const locals of the same names; `const func_t& op` becomes
   the local `const ReduceAdd op = ReduceAdd();` (an empty functor). Every use in the body is verbatim.
8. Launch line `grid 2 block 128`, shape lines, and `// lemma: update ret self` (index_add_ writes
   into self's storage after `result.copy_(self)`; for the out-of-place `torch.index_add` the copy is a
   separate `copy_` launch not ported).

Judgment call (flagged for review): the flattening rules allow scalar runtime parameters to become
const locals, but say nothing about struct arguments that carry a pointer together with sizes and
strides. Lemma's launch form binds buffers by parameter name, so the TensorInfo structs cannot stay
kernel parameters; building them as locals from the parameter pointers is the smallest change that
keeps every use (`dst.data[...]`, `dst.strides[dstAddDim]`, `indices.sizes[0]`, `IndexToOffset::get(...,
dst)`) verbatim. A cost: sizes/strides become compile-time constants in the kernel (upstream: runtime
values in the argument struct). Arithmetic, loops, bounds, indexing, atomics are unchanged.

## Baseline verdict

`python benchmarks/production/run.py torch-index-add-scatter-add -v --timeout 300`:
**refused, front-end, 0.2 s**. First failure:

    candidate rejected by the front-end: the only preprocessor directive is an object-like `#define NAME value`

(the `#include <cstdint>`).

## Blockers (whole kernel)

Found by reading the kernel and by successive scratch probes (scratch copies only, in
`/tmp/claude-0/s/887521186631/scratchpad/probe-iadd/`; kernel.cu unchanged):

1. `#include <cstdint>` (needed for `int64_t`): refused, only object-like `#define` is accepted.
   Needs: allow the standard integer headers (or a prelude with `int64_t`).
2. `__host__ __device__` on `isContiguous` and `IndexToOffset::get`: `the name '__host__' is reserved`.
3. Top-level declarations other than function definitions: `struct`/`class` definitions
   (`TensorInfo_*`, `IndexToOffset_*` with a static member function, `ReduceAdd` with
   `constexpr __device__ operator()`), and `typedef`s / function declarations. Needs: structs passed by
   value with array members (`sizes[25]`, `strides[25]`), aggregate-initialized locals, member access
   `dst.data[...]`, `info.sizes[i]`, static member function calls, a functor `operator()` call through
   a const object, and a pointer-to-float parameter (`&val`, `*src_data`) for a local.
4. `int64_t` (`long long`) scalars and parameters: `unsupported type long long`; implicit
   `unsigned int -> int64_t` conversion at the call `op(dst.data, dstOffset, dstNumel, &val)`
   (`pass each argument with its parameter's own type`). `bool` parameter `fast_atomics` and the
   constant-true branch in fastAtomicAdd.
5. Atomics: `atomicAdd(address, val)` (via gpuAtomicAdd / gpuAtomicAddNoReturn /
   fastSpecializedAtomicAdd / fastAtomicAdd / ReduceAdd::operator()): `use of undeclared identifier
   'atomicAdd'`. Needs: a reading of `atomicAdd` on a float buffer as a commutative accumulation into
   the element (sum over all executions that hit it), sound under any interleaving over the reals.
6. In-place read-modify-write of the output: the kernel accumulates into `self` (a scatter-add update
   in place). Probe with atomics replaced by `x = x + v`: `a store is buffer[index] = value`, then
   `the launch that stores a row of self reads nothing from it`. `// lemma: update` covers only one row
   stored at `position[0]` with no read of the old value. Needs: an accumulate-in-place update whose
   elements receive a sum of contributions (claim/semantics, soundness-critical).
7. Data-dependent store address: `dstIndex = indices.data[...]` (an index buffer read, int -> unsigned)
   then `dstOffset += dstIndex * dst.strides[dstAddDim]`: a scatter whose column comes from data, and
   many executions (5 srcIndex iterations) can hit the same element (index has repeats). The
   one-writer-per-element rule fails by design; correctness relies on the atomics.
8. Loop structure: an outer store loop `for (srcIndex = 0; srcIndex < indices.sizes[0]; ++srcIndex)`
   whose bound is a struct field (constant here), containing a grid-stride store loop
   `for (linearIndex = blockIdx.x * blockDim.x + threadIdx.x; linearIndex < innerSize; linearIndex +=
   gridDim.x * blockDim.x)` with `unsigned int` counters; the stores from different srcIndex
   iterations alias.
9. Index arithmetic inside IndexToOffset: a loop `for (int i = Dims - 1; i > 0; --i)` with a
   decrementing counter (and, for Dims = -2, a loop that never runs), `%` and `/` by struct-held sizes
   (`linearId % info.sizes[i]` with sizes[1] = 1), `linearId /= ...` mutation of a parameter, then
   `offset + linearId * info.strides[0]`. Needs constant folding of the struct values.
10. Spec side: no index_add / scatter_add primitive (spec built from core nodes); negative indices
    and the in-range assert precondition only through the traced index bound.

The README's "bitwise ops / narrow int types / dp4a" blocker does not apply at this instantiation (fp32
path, int32 index; the Half/BFloat16 `fastSpecializedAtomicAdd` overloads that pair 16-bit atomics are
not instantiated).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/torch-index-add-scatter-add/kernel.cu`: **ok**
with `--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with one error:
`kernel.cu(21): catastrophic error: cannot open source file "cstdint"` (the port's own `#include`, not an
upstream line of this file).

Scaffolding change, nothing else: `#include <cstdint>` removed and replaced by `typedef long long int64_t;` at
the same place, with a two-line comment saying so. `int64_t` is used by the inlined `fastAtomicAdd` /
`fastSpecializedAtomicAdd`, the `operator()` and the kernel's `dstAddDimSize` / `dstNumel` locals, left as
upstream wrote them (upstream gets `int64_t` from the ATen/c10 headers). `atomicAdd(float*, float)` is NVRTC's
own. No statement of a function body was touched.
