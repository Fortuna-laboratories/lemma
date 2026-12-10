# d05_topk_radix_select: PyTorch torch.topk on CUDA, single-block radix select (sbtopk::gatherTopK)

## Provenance

- Kernel: `aten/src/ATen/native/cuda/TensorTopK.cu` @ `7ae3cf1096b3714a72aba1faaaadda1f24dd4c90`.
  The pinned range L41-L220 starts at the CUDA (`#ifndef USE_ROCM`, line 39) `sbtopk::gatherTopK`
  (lines 41-183) and runs into the ROCm `#else` (185-628, not compiled for CUDA). Only the CUDA
  version is ported. `sbtopk::AddOp` is lines 32-37.
- Host side, same file: `sbtopk::launch` (lines 631-664: grid from `getGridFromTiles(numInputSlices)`,
  block `min(ceil_div(sliceSize, warp_size) * warp_size, 1024)`, no dynamic shared memory, `kthValues =
  nullptr`, `WithKthValues = false`); `should_use_multiblock` (2472-2483); `launch_gather_topk_kernel`
  (2549-2675: `RUN_K` / `RUN_MB` / `RUN_DIM` / `RUN_T`, TensorInfo construction, `collapseDims`).
  `aten/src/ATen/native/cuda/TensorTopK.cpp` (`TORCH_IMPL_FUNC(topk_out_cuda)`): on CUDA
  `should_use_sort` is false, `k != 0`, so `launch_gather_topk_kernel` runs; with `sorted = True` a
  separate sort (`sortKeyValueInplace` or `at::cuda::sort_outf`) follows, which is NOT part of this
  entry (we take `sorted = False`).
- Helpers, same commit (copied verbatim, instantiated):
  - `aten/src/ATen/native/cuda/SortingRadixSelect.cuh`: `TopKTypeConfig<float>` (13-39), `RADIX_BITS /
    RADIX_SIZE / RADIX_MASK` (159-162), `countRadixUsingMask` (164-242, `#ifndef USE_ROCM`),
    `findPattern` (244-291), `radixSelect` (1860-2132, `!USE_ROCM` paths only).
  - `aten/src/ATen/cuda/ScanUtils.cuh`: `inclusiveBinaryPrefixScan` (12-59), `exclusiveBinaryPrefixScan`
    (61-76).
  - `aten/src/ATen/cuda/AsmUtils.cuh`: `Bitfield<unsigned int>` (11-47, `__CUDA_ARCH__` branches),
    `getLaneId` (87-95), `getLaneMaskLe` (110-121), non-ROCm branches.
  - `aten/src/ATen/cuda/DeviceUtils.cuh`: `WARP_BALLOT` (28-37, non-ROCm), `doLdg` (111-121).
  - `aten/src/ATen/cuda/detail/TensorInfo.cuh`: `MAX_TENSORINFO_DIMS` (7), `TensorInfo` (9-36),
    `IndexToOffset` primary template (75-94).
  - `aten/src/ATen/native/cuda/SortingCommon.cuh`: `getLinearBlockId` (62-66).
  - `aten/src/ATen/ceil_div.h`: `ceil_div` (10-13), `round_up` (19-22).
  - `torch/headeronly/macros/Macros.h`: `C10_WARP_SIZE` (412, non-ROCm), `C10_LAUNCH_BOUNDS_1`
    (316-317), `C10_MAX_THREADS_PER_BLOCK` (303-305), `CUDA_MAX_THREADS_PER_BLOCK` (288),
    `CUDA_THREADS_PER_BLOCK_FALLBACK` (292), `C10_ALWAYS_INLINE` (227), `C10_HOST_DEVICE` (269).
  - `aten/src/ATen/CollapseDims.h` (host `collapse_dims`, used to derive the TensorInfo values).
- Upstream copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/d05_topk_radix_select/`.
- License: BSD-3-Clause (PyTorch).

## Instantiation and shapes

Call: `torch.topk(x, k=4, dim=-1, largest=True, sorted=False)`, x fp32 [2, 40] contiguous, CUDA build.

- `canUse32BitIndexMath` holds -> `RUN_T(uint32_t)`; `AT_DISPATCH_ALL_TYPES_AND2` with float ->
  `scalar_t = float` (fp32 chosen: the kernel supports it; Half/BFloat16/ints also dispatch).
- TensorInfo: input sizes [2, 40] strides [40, 1]; `sizes[dim=1] = 1` -> [2, 1]; `collapseDims(1)`
  keeps dim 0 (size 2, stride 40) and the excluded dim 1 (size 1, stride 1): dims 2, collapse dim 1,
  stride restored to 1. values / indices [2, 4]: sizes [2, 1], strides [4, 1], dims 2.
  `numInputSlices = 2`, all three have dims 2 -> `allDims = 2` -> `RUN_MB(uint32_t, 2)`.
- `should_use_multiblock(2, 40)` false (needs slice_size >= 20000 for <= 20 slices) ->
  `sbtopk::launch<float, uint32_t, 2>` -> `gatherTopK<float, uint32_t, 2, false>` with
  (inputInfo, 40, 4, true, 2, 1, topKInfo, 1, indicesInfo, 1, nullptr).
- grid: `getGridFromTiles(2)` = (2, 1, 1); block = min(ceil_div(40, 32) * 32, 1024) = 64; no dynamic
  shared memory. `warp_size()` = 32 on CUDA.

Why these shapes: two slices give two blocks (the `slice >= numInputSlices` guard and per-slice
offsets are exercised); N = 40 makes the block two warps, the second with only 8 of its lanes in
range, so the `inRange` masking, the per-warp ballots, the cross-warp scan in
`inclusiveBinaryPrefixScan` (`blockDim.x / 32 = 2` warps) and `WARP_BALLOT(threadIdx.x < sliceSize)`
partial masks are all populated. The gather loops run one block-stride (numIterations = 64) because
block = round_up(N, 32) whenever N <= 1024: more than one iteration needs N > 1024, which is too big
for the step-based spec (O(N^2) terms). k = 4 > 1 so radixSelect's `kToFind` elimination runs
before `found_unique` fires. With fp32, radixSelect runs 16 digit passes (digitPos 30, 28, ..., 0).

## Spec

Written from the definition of torch.topk (k largest per row, and their indices), with the CUDA
path's output order for `sorted=False` (documented in TensorTopK.cu itself: elements strictly above
the k-th largest value in ascending index order, then elements equal to it, first ones by index).
With step(x) = [x > 0]:

    rank[i]   = #{j : x[j] > x[i]} + #{j < i : x[j] == x[i]}
    kth       = x[i] with rank[i] == K - 1
    chosen[i] = [rank[i] < K]
    above[i]  = [x[i] > kth]
    pos[i]    = above[i] * #{j < i : above[j]} + [x[i] == kth] * (#{j : above[j]} + #{j < i : x[j] == kth})
    ret0[p]   = sum_i chosen[i] [pos[i] == p] x[i]          (values)
    ret1[p]   = sum_i chosen[i] [pos[i] == p] i             (indices, as reals)

Checks (scratch, `/tmp/claude-0/s/887521186631/scratchpad/d05/`): `check.py` compares the traced spec with a
plain-Python reference of that order on 20 inputs (half with many ties); `sim.py` simulates the
flattened kernel (radix select over the `convert` bit keys with 2-bit digits, `found_unique` /
`findPattern`, the two block-scan gather phases with the early `break`) at block 64 and matches the
spec exactly (values and indices) on 40 inputs, half integer-valued with many ties and zeros.

Spec gaps:
- Lemma has no topk / sort / argsort / comparison primitive: the selection is written with `step`
  counts over all pairs (O(N^2)), which is why N is kept small.
- The kernel's `indices` output is int64; Lemma's outputs are real tensors, so ret1 holds the
  indices as reals and the kernel parameter is `int64_t*`.
- Ordering semantics: the kernel compares the radix keys `TopKTypeConfig<float>::convert` (integer
  bit patterns), not floats: +0 ranks above -0 and NaNs are ordered (above +inf). Over the reals
  -0 == +0 and there is no NaN, so the spec agrees with the kernel only on inputs without NaN and
  without both signed zeros at the k-th value boundary. Lemma cannot state bit-level float order.
- The spec fixes the kernel's own output order; PyTorch documents none for `sorted=False`.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `T = float`, `IndexType = uint32_t`, `Dim = 2`, `WithKthValues = false`;
   `scalar_t = float`, `bitwise_t = index_t = CountType = uint32_t`, `RadixSize = 4`, `RadixBits = 2`
   in countRadixUsingMask; `KillWARDependency = false` (inclusive) / `true` (exclusive),
   `BinaryFunction = AddOp<uint32_t>`; `ceil_div<uint32_t>`, `ceil_div<int>`, `round_up<uint32_t>`,
   `doLdg<float>`. Instantiated helpers were given suffixed names where two instantiations or a
   template/struct name had to be distinguished: `ceil_div_uint32`, `ceil_div_int`, `AddOp_uint`,
   `TensorInfo_cfloat_uint` / `_float_uint` / `_int64_uint`, `IndexToOffset_*_uint_2`,
   `Bitfield_uint`, `TopKTypeConfig_float`, `inclusiveBinaryPrefixScan_uint_false`,
   `exclusiveBinaryPrefixScan_uint_true`. Calls rewritten to those names (`at::native::`,
   `at::cuda::`, `at::cuda::detail::` qualifiers and explicit template arguments dropped);
   `typename TopKTypeConfig<T>::RadixType` -> the instantiated call `radixSelect(...)`.
   Namespaces (`at::native`, `at::native::sbtopk`, `at::cuda`, `at::cuda::detail`) dropped.
2. `if constexpr (std::is_same_v<CountType, uint64_t>)` in countRadixUsingMask resolved to its else
   branch `atomicAdd(&smem[i], counts[i]);` (CountType = uint32_t).
3. `#if` resolved for a CUDA device compile: every `USE_ROCM` branch dropped (ROCm dataSmem /
   findFlag / buffer_index code in radixSelect, the ROCm ballot / lane-mask variants);
   `Bitfield<unsigned int>` keeps its `__CUDA_ARCH__` (inline PTX `bfe.u32` / `bfi.b32`) bodies, the
   host bodies dropped. Inline asm, `__ballot_sync`, `__popc`, `__ldg`, `atomicAdd`,
   `__syncthreads`, `__float_as_int`, `__int_as_float` kept exactly.
4. `KillWARDependency` substituted as the constant in the plain `if`: `if (false) { __syncthreads(); }`
   in inclusiveBinaryPrefixScan and `if (true) { __syncthreads(); }` in exclusiveBinaryPrefixScan.
5. `if (WithKthValues) { topKValue = kthValues[slice]; } else { ... }` with WithKthValues = false:
   the dead then-branch removed, the else body kept in its braces; the `T* kthValues` parameter
   (always `nullptr` from sbtopk::launch) removed.
6. Kernel parameters: the three TensorInfo structs and the scalar arguments are built as const locals
   at the top of the body, with the same names and the values the host passes at these shapes
   (`input = {x, {2, 1}, {40, 1}, 2}`, `topK = {ret0, {2, 1}, {4, 1}, 2}`, `indices = {ret1, {2, 1},
   {4, 1}, 2}`, `inputSliceSize = 40`, `outputSliceSize = 4`, `largest = true`, `numInputSlices = 2`,
   the three within-slice strides = 1). The parameter list is the three data pointers, named after
   the spec buffers: `const float* x`, `float* ret0` (values), `int64_t* ret1` (indices). As in
   torch-index-add-scatter-add, structs cannot be bound to spec buffers, so this is the smallest
   change that keeps every use (`input.data[...]`, `IndexToOffset::get(slice, input)`) verbatim; it
   makes sizes/strides compile-time constants (upstream: runtime struct fields).
7. TensorInfo: host-only constructors, `reduceDim`, `collapseDims` removed (host code); the
   `isContiguous` member kept.
8. Asserts removed (rule 5): three `CUDA_KERNEL_ASSERT` in gatherTopK (`writeIndex < outputSliceSize`
   twice, `outputSliceSize >= writeIndexStart`) and `CUDA_KERNEL_ASSERT(false)` in findPattern
   (before its unreachable `return static_cast<float>(0);`, which is kept).
9. Macros expanded: `C10_LAUNCH_BOUNDS_1(1024)` -> `__launch_bounds__((((1024) <= 1024) ? (1024) :
   256))` (C10_MAX_THREADS_PER_BLOCK with the two constexpr constants substituted);
   `C10_ALWAYS_INLINE C10_HOST_DEVICE` -> `__attribute__((__always_inline__)) inline __host__
   __device__`. `C10_WARP_SIZE` and `MAX_TENSORINFO_DIMS` kept as object-like `#define`s.
10. `#include <cstdint>` kept (for `uint32_t` / `int64_t`); every other include dropped.
11. `// lemma:` lines added: shapes of x, ret0, ret1 and `launch gatherTopK grid 2 block 64`.

Not changed: arithmetic, loops and their bounds (including the `for (...; i < sliceSize;)` loop with
the increment in its body, the early `return` from inside radixSelect's digit loop through the
lambdas, the `break` in phase 2, the in-loop `return val;` of findPattern), indexing, the ballots,
the shared `smem[32]` reuse (counts / scan / findPattern flag through `(float*)smem`),
synchronization, data types (uint32_t counters, int64_t indices), comments (including the
non-ASCII `≤` and the apostrophes in upstream comments).

## Baseline verdict

`python benchmarks/production/run.py d05_topk_radix_select -v --timeout 300`:
**refused, front-end, 0.2 s**. First failure:

    candidate rejected by the front-end: non-ASCII character

(the `≤` in the upstream comment `// 2. exclusiveBinaryPrefixScan: warp prefix sums (≤32 elements)`).

## Blockers (whole kernel)

Found by reading the kernel and by successive scratch probes (copies in
`/tmp/claude-0/s/887521186631/scratchpad/d05/probe/`, each removing only the previous refusal; kernel.cu
unchanged). Probe sequence: non-ASCII character -> `no string literals` (inline asm) -> `no character
literals` (apostrophes in comments: the front-end scans comments as code) -> `the only preprocessor
directive is an object-like #define` (`#include <cstdint>`, `#pragma unroll`) -> `the name
'__attribute__' is reserved` -> `the name '__ballot_sync' is reserved` -> `only function definitions
may appear at the top level, found TypedefDecl` (then structs, constexpr globals).

1. Lexical front end: non-ASCII characters and apostrophes inside comments, `#include <cstdint>`,
   `#pragma unroll`, `__attribute__((__always_inline__))`, `__host__`, `__launch_bounds__(expr)`.
2. Inline PTX asm: `bfe.u32` / `bfi.b32` (Bitfield get/set), `mov.s32 %laneid`, `mov.u32
   %lanemask_le`. Needs a reading of these four as integer functions of their operands / of the lane.
3. Warp vote: `__ballot_sync(mask, predicate)` with full and partial masks (`WARP_BALLOT(threadIdx.x <
   sliceSize)`, then `WARP_BALLOT(vote, mask)`), `__popc` of ballots and of `getLaneMaskLe() & vote`.
   Needs warp-collective semantics (a ballot is a 32-bit word over the warp's lanes) and popcount.
4. Block reduction/scan: `exclusiveBinaryPrefixScan` (ballot + per-warp count in `smem`, one thread
   serially scans the warp counts, `__syncthreads()` inside a `__device__` function called from a
   loop body) and `countRadixUsingMask` (per-thread digit counts reduced by warp ballots, then
   `atomicAdd` of each warp's counts into `__shared__` smem).
5. Atomics: `atomicAdd(&smem[i], counts[i])` on `unsigned int` shared memory.
6. Bitwise / integer semantics: `__float_as_int` / `__int_as_float` reinterpretation, `&`, `^`, `?:` on
   32-bit masks, comparisons of uint32 radix keys (`convertedV > topKConverted`, `== `), unsigned
   wrap-around semantics, `uint32_t` / `int64_t` types (int64 store `indicesSliceStart[...] = i`).
   Lemma's integers are naturals and floats are reals: the radix key order is a bit-level property of
   IEEE floats (the claim needs "convert is monotone on non-NaN floats", and sign-of-zero / NaN cases).
7. Data-dependent control flow: radixSelect's 16-pass digit loop whose exit (`return` from inside
   the loop via the `found_unique` lambda, `break` via `found_non_unique`) depends on data-derived
   counts; `kToFind -= count` carried integer state; findPattern's loop with a data-dependent
   `return val;` after barriers; phase 2's `if (carry >= topKRemaining) break;`; `largest` branch.
8. Data-dependent store addresses: `topKSliceStart[writeIndex * ...] = v` with `writeIndex =
   writeIndexStart + index` from the prefix scan; only threads with `hasTopK` store, so the
   one-writer-per-element property depends on the data (it holds because the scan is a bijection onto
   0..k-1, which is exactly what must be proved).
9. Language constructs: top-level `struct`s with static member functions and array members
   (TensorInfo, IndexToOffset, Bitfield, TopKTypeConfig with a member `typedef`), aggregate-
   initialized const struct locals, member access, a functor `AddOp_uint` passed by value and called
   through `operator()`, C++ lambdas capturing by reference (`[&]`), `auto`, top-level `constexpr int`
   globals, default arguments, pointer out-parameters (`&index`, `&carry`, `&topKValue`), a local
   array `counts[4]` passed to a function and written there, `sizeof(float)`, a `(float*)smem` cast
   that reuses the uint32 shared array for floats, `const float*` pointer arithmetic
   (`&input.data[sliceStartIndex]`), `for` loops with `--i`, decreasing counters and empty increment,
   `blockIdx.z` / `gridDim.y` (getLinearBlockId).
10. Prover/claim: even with a reader for all of the above, the proof that the kernel equals the spec
    is a selection-correctness argument (radix select returns the k-th largest key; the two scan
    phases place the > and == elements at their ranks), far outside the current rewrite-based
    prover; and the spec's step-count formulation would need to be related to it.
11. Spec side: no topk/sort/comparison primitive (step counts used), int64 index output stated as
    reals, bit-level float order (±0, NaN) not expressible.

The README's blocker list (warp shuffles / block reductions, data-dependent bounds/addresses,
atomics, bitwise / narrow ints) all apply; there is no CUB / cooperative_groups call in this CUDA
path (the "block reduction" is hand-written with ballots and shared memory).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/d05_topk_radix_select/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with one error:
`kernel.cu(26): catastrophic error: cannot open source file "cstdint"` (the port's own `#include`, not an upstream
line of this file).

Scaffolding change, nothing else: `#include <cstdint>` removed and replaced by `typedef long long int64_t;` and
`typedef unsigned int uint32_t;` at the same place, with a comment saying so (`uint32_t` is the index and radix type
throughout, `int64_t` the type of the `indices` output). No statement of a function body was touched; `__ballot_sync`,
`__popc`, `__ldg`, `__forceinline__`, `__attribute__((__always_inline__))`, `__host__ __device__` and the rest are
NVRTC's own and accepted as written.
