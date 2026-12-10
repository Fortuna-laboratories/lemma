# flashinfer-sampling

## Provenance

- Kernel: FlashInfer `include/flashinfer/sampling.cuh` @ f1d6774a7565e5fe4645d80833353ae399ef643a, lines 997-1124
  (`flashinfer::sampling::TopPSamplingFromProbKernel<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, VEC_SIZE,
  DETERMINISTIC, DType, IdType>`; the README link points at 1000-1124, the template header starts at 997).
- Host launcher: same file, lines 1986-2023 (`TopPSamplingFromProb<T, IdType>`): split-row cluster path only when
  `GetSplitRowSamplingClusterSize` (lines 1658-1690) returns > 1, which needs compute capability major == 9 and
  `ceil_div(d, 2) >= 4096`; otherwise `vec_size = std::gcd(16 / sizeof(T), d)`, `DISPATCH_COMPUTE_CAP_NUM_THREADS`
  (BLOCK_THREADS = 1024 for cc >= 8, else 512), `smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO,
  REDUCE_ALGO>)`, `nblks = batch_size`, `nthrs = BLOCK_THREADS`, `DISPATCH_ALIGNED_VEC_SIZE` (utils.cuh 299-) and
  `DISPATCH_DETERMINISTIC`. `SCAN_ALGO = BLOCK_SCAN_WARP_SCANS`, `REDUCE_ALGO = BLOCK_REDUCE_WARP_REDUCTIONS`
  (lines 99-100).
- Binding: `csrc/sampling.cu` lines 159-201 (`top_p_sampling_from_probs`): `TopPSamplingFromProb<float, IdType>`
  (probs are always float), IdType from the output dtype (int32 without indices).
- Python: `flashinfer/sampling.py` lines 1660-1828 (`top_p_sampling_from_probs`, `deterministic=True` default,
  `_to_tensor_scalar_tuple(top_p)` -> (None, float) for a Python float, seed/offset from
  `get_seed_and_offset(batch_size * 32, generator)` as scalars).
- Reference semantics: `tests/utils/test_sampling.py::test_top_p_sampling` (lines 1904-1918): kept set
  `cdf(sorted ascending) > 1 - p`, and samples must lie in it.
- Helpers inlined from the same commit: `sampling.cuh` lines 42 (`MaxReduceOp`), 49 (`using namespace cub`),
  54-63 (`ieee_mul`, `ieee_add`), 114-126 (`ValueCount<float>`), 129-134 (`BoolDiffOp`), 145-167
  (`SamplingTempStorage`), 191-269 (`DeterministicInclusiveSum`), 585-657 (`DeviceSamplingFromProb`);
  `utils.cuh` 344-347 (`ceil_div`); `vec_dtypes.cuh` 36-40 (`FLASHINFER_INLINE`), 754-765 (`cast_load_impl`),
  2295-2364 (`vec_t<float, vec_size>`).
- Raw copies: scratchpad `upstream/flashinfer-sampling/` (sampling.cuh, utils.cuh, vec_dtypes.cuh, math.cuh,
  csrc/sampling.cu, flashinfer/sampling.py, tests/utils/test_sampling.py, CCCL v2.8.0 block headers for the
  temp-storage size).
- License: Apache-2.0.

## Instantiation

`TopPSamplingFromProbKernel<1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS, 4, true, float, int>`:

- fp32 probs (the only dtype the binding dispatches), int32 output ids (no `indices`).
- sm_80 (A100): BLOCK_THREADS = 1024, the SM90-only split-row cluster path is not taken, and
  `FLASHINFER_SAMPLING_LAUNCH_BOUNDS` (only for `__CUDA_ARCH__ >= 1070`) is empty.
- VEC_SIZE = gcd(16 / 4, 4100) = 4.
- DETERMINISTIC = true: the Python default `deterministic=True`.
- top_p a Python float: `top_p_arr = nullptr`, `top_p_val = 0.9` (a common nucleus value).
- `indices = nullptr`, seed / offset as scalars from the generator (`seed_arr = offset_arr = nullptr`,
  `seed_stride = offset_stride = 0`), `seed_val = 42`, `offset_val = 0` (runtime values; any would do).

## Shapes

probs [2, 4100]; output int32 [2]; valid bool [2]. batch 2 gives two blocks (grid = batch_size). vocab 4100 is
the smallest multiple of 4 above BLOCK_THREADS * VEC_SIZE = 4096, so the tile loops
`for (i < ceil_div(d, 4096))` run twice (the second pass with one live thread and the `(i * BLOCK_THREADS + tx) *
VEC_SIZE < d` guard exercised), the cross-tile `aggregate` and the early `break` are real, and VEC_SIZE stays 4.
(Production vocabularies are 32K-150K, so several tiles is the real structure.) Launch `grid 2 block 1024`, dynamic
shared memory 2080 bytes = sizeof(SamplingTempStorage) with CCCL 2.8 (union: BlockAdjacentDifference<bool,1024>
2048 bytes is the largest member, BlockScanWarpScans' `__align__(32)` makes the struct 32-aligned; plus 20 bytes of
fields, rounded up to 2080). The launch grammar has no dynamic-smem field; recorded in a comment only.

## Spec (spec.py) and its gaps

The op returns a random token id per row (int32) and a bool `valid`, drawn with curand Philox4_32_10 by rejection
sampling over pivots. Lemma cannot state "output is a sample of distribution D" (no distributional claims, no
integer/bool outputs, and its `Rand` is a splitmix64 stream, not curand Philox). The spec therefore states the
distribution the token is drawn from, written from the reference's definition (sort-free form of sort + cumsum):

    above[b, j] = sum_k probs[b, k] * step(probs[b, k] - probs[b, j])
    kept[b, j]  = step(0.9 - above[b, j])
    ret[b, j]   = probs[b, j] * kept[b, j] / sum_k probs[b, k] * kept[b, k]

A numpy simulation of the kernel's rejection loop (scratchpad `sim.py`, sequential, numpy RNG, d = 60, 40000 draws)
never left the spec's support and matched `ret` frequencies to 0.0025, so the spec is the right distribution.
Spec gaps:
1. Random numbers: curand Philox (`curand_init(seed, subsequence = bx, offset)`, `curand_uniform`) is not
   expressible; Lemma's `Rand` is a different generator.
2. Distributional correctness: the real claim is `P(output[b] = j) = ret[b, j]` (and `valid[b]` true), a claim
   about a randomised algorithm (rejection sampling converges to the nucleus distribution), not an equation of
   reals. Lemma would need a probabilistic / coupling claim form.
3. Integer and bool outputs (`int* output`, `bool* valid`): no int/bool spec outputs.
4. The kernel's output buffers do not correspond to the spec's `ret`, so even a perfect reader has nothing to
   compare `ret` with.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `BLOCK_THREADS` 1024, `SCAN_ALGORITHM` BLOCK_SCAN_WARP_SCANS, `REDUCE_ALGORITHM`
   BLOCK_REDUCE_WARP_REDUCTIONS, `VEC_SIZE` 4, `DETERMINISTIC` true, `DType` float, `IdType` int. `template <...>`
   headers dropped. Where a function body uses `BLOCK_THREADS`, `VEC_SIZE` or `REDUCE_ALGORITHM`, they are declared
   as `constexpr` locals with the instantiated value at the top of the body (kernel: BLOCK_THREADS, VEC_SIZE;
   DeterministicInclusiveSum: VEC_SIZE, BLOCK_THREADS; DeviceSamplingFromProb: VEC_SIZE, BLOCK_THREADS,
   REDUCE_ALGORITHM), so every use is verbatim. In type names the values are substituted
   (`SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>` -> `SamplingTempStorage_1024`,
   `vec_t<float, VEC_SIZE>` -> `vec_t_float_4`, `ValueCount<float>` -> `ValueCount_float`).
2. `FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS)` resolved to nothing (the `#else` branch for sm_80).
3. `DeviceSamplingFromProb`: `if constexpr (DETERMINISTIC)` resolved to its first branch
   (`DeterministicInclusiveSum<...>(prob_greater_than_threshold, inclusive_cdf, temp_storage);`); the CUB
   BlockScan `else` branch (InclusiveSum + `__syncthreads()`) dropped. It stays a function template on
   `Predicate` only (the kernel's lambda type cannot be named). The kernel's call lost its explicit template
   argument list `<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>` (Predicate is
   deduced, as upstream). Call to `DeterministicInclusiveSum<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM,
   REDUCE_ALGORITHM>(...)` likewise lost its template arguments.
4. `vec_t<float, 4>` (generic `vec_size % 4 == 0` specialisation): copied the members the kernel uses
   (`data`, both `operator[]`, `ptr`, `fill`, `load`, `store`, `cast_load`) verbatim with `vec_size` -> 4
   (`4 / 4` kept as written); dropped the unused members `store_global_release`, `load_global_acquire`,
   `store_global_volatile`, `load_global_volatile` (they need further helpers), `cast_from`, `cast_store`,
   `memcpy`, and the `static_assert`. `cast_load<T>` instantiated for `T = float` and defined out of line after
   `cast_load_impl` (which it calls), whose `if constexpr (std::is_same_v<float, float>)` is resolved to
   `dst.load(src_ptr);`.
5. `ceil_div<T1, T2>` instantiated as `ceil_div(uint32_t, uint32_t)` (every call has two uint32_t arguments).
6. `ValueCount<float>`, `BoolDiffOp`, `SamplingTempStorage` copied verbatim (instantiated); `ieee_mul` and
   `ieee_add` copied verbatim with their inline PTX (`ieee_div` unused, not copied).
7. Kernel parameters: `DType* probs, IdType* output, bool* valid` kept (names already match: `probs` is the spec
   input; `output`, `valid` are the kernel's own outputs, which the spec cannot state). The runtime parameters
   `indices` (nullptr), `top_p_arr` (nullptr), `top_p_val` (0.9f), `d` (4100), `seed_arr` (nullptr), `seed_val`
   (42), `offset_arr` (nullptr), `offset_val` (0), `seed_stride` (0), `offset_stride` (0) became locals of the
   same name and type at the top of the kernel body (`const` where not a pointer; the null pointers stay
   non-const pointer locals, as in the vllm-topk-softmax port). All uses verbatim, including the dead
   `seed_arr ? ... : seed_val`, `indices == nullptr ? ... : indices[bx]`, `top_p_arr == nullptr ? ...` selects.
8. Namespaces `flashinfer` / `flashinfer::sampling` dropped (everything at top level); `using namespace cub;` and
   `using MaxReduceOp = cuda::maximum<>;` kept.
9. Minimal declarations (not upstream code, each a blocker): `#define __host__`, `#define __align__(n)`,
   `typedef __SIZE_TYPE__ size_t`, `__shfl_sync`, `__shfl_up_sync`, `__shfl_xor_sync` (float overloads),
   `atomicMin(int*, int)`, `make_float4`, `curandStatePhilox4_32_10_t`, `curand_init`, `curand_uniform`,
   `cuda::maximum<void>`, and CUB `BlockScanAlgorithm`, `BlockReduceAlgorithm`, `BlockReduce` (Sum, Sum<N>,
   Reduce), `BlockScan` (InclusiveSum<N>, unused after change 3 but its TempStorage is a union member),
   `BlockAdjacentDifference` (SubtractLeft<N>). The stub TempStorage types are 1-byte placeholders, so
   `sizeof(SamplingTempStorage_1024)` under clang is not upstream's 2080; the real size is in the comments.
   Upstream's other includes (`cooperative_groups.h`, `cuda.h`, curand, `cub/cub.cuh`, `<cuda/...>`, `<limits>`,
   ...) are not included; only `<cstdint>` is.
10. Host code (launcher, dispatch macros, `cudaFuncSetAttribute`) not copied; `// lemma:` shape and launch lines
    added.

No arithmetic, loop, bound, index, synchronisation, memory-space, vector-width, type or reduction change.
The `#pragma unroll` / `#pragma unroll 2` lines are kept.

## Baseline verdict

`python benchmarks/production/run.py flashinfer-sampling -v --timeout 300`:
**refused**, 0.5 s, stage `front-end`:
`candidate rejected by the front-end: no string literals` (the inline PTX strings in `ieee_mul` / `ieee_add`).
clang itself parses the file (checked with Lemma's prelude and arguments); the refusal is Lemma's source screen.
No numerical check against a lifted candidate was possible (nothing lifted).

## Blockers (whole kernel, not only the first failure)

1. Inline PTX (`asm("mul.rn.f32 %0, %1, %2;" ...)`, `asm("add.rn.f32 ...")` in `ieee_mul` / `ieee_add`): the
   screen refuses string literals and the name `asm`. The reader would need to read these two templates as real
   `*` / `+` (round-to-nearest, no FTZ). [lifter]
2. Preprocessor / source screen: function-like `#define __align__(n)`, `#define FLASHINFER_INLINE ...`
   (reserved `__`-names and non-object-like macros are refused), `#pragma unroll` / `#pragma unroll 2`, and
   reserved names `__shfl_*_sync`, `__host__`, `__align__`, `__SIZE_TYPE__`, `__launch_bounds__`. [lifter]
3. Random numbers: `curandStatePhilox4_32_10_t state; curand_init(philox_seed, bx, philox_offset, &state);
   float u = curand_uniform(&state) * q;` (one draw per rejection round, so the stream position depends on data).
   Lemma's `Rand` is a different generator; the spec cannot name Philox. [spec + lifter]
4. Probabilistic claim: the kernel is correct as a sampler (output distributed as `ret`), which is not an equation
   between programs; Lemma has no claim form for it. [claim/semantics]
5. CUB library calls: `BlockReduce<float,1024>(...).Sum(x)`, `.template Sum<VEC_SIZE>(arr)`,
   `BlockReduce<int,1024>(...).Reduce(last_valid_index, MaxReduceOp{})` (int max), `BlockAdjacentDifference<bool,
   1024>(...).template SubtractLeft<VEC_SIZE>(greater_than_u, greater_than_u_diff, BoolDiffOp())` (block-wide
   adjacent difference over bool flags). The lifter would need models of these collectives. [lifter]
6. Warp shuffles and a hand-written block scan (`DeterministicInclusiveSum`): `__shfl_up_sync` Hillis-Steele
   up-sweep with `(threadIdx.x + 1) % (offset * 2) == 0` lane masks, `__shfl_sync(..., threadIdx.x | 0xffffffff)`
   broadcast of lane 31, a down-sweep `for (offset = 16; offset >= 1; offset /= 2)` with `__shfl_xor_sync`
   (halving unsigned counter that terminates at 0), then a second-level scan of 32 warp sums by warp 0 through
   shared memory. Needs a shuffle model, the Blelloch-scan identity, and prefix-sum (`sum[k: v + 1]`) matching
   against `lane * 4 + slot` positions. [lifter + prover]
7. Data-dependent control flow: the outer `do { ... } while (low < high);` rejection loop (number of rounds
   depends on the data and the random draws), `break` out of the tile loop when `aggregate > u`, `break` out of the
   do-while when `aggregate_gt_pivot_0 < top_p`, an early `return` in the middle of the do-while when
   `last_valid_id == -1`, and `if (aggregate + aggregate_local > u)` around a barrier-containing block. [lifter]
8. Atomics: `atomicMin(&(temp_storage->sampled_id), (i * BLOCK_THREADS + tx) * VEC_SIZE + j)` on shared memory to
   pick the first index whose prefix sum crosses u. [lifter]
9. Data-dependent addresses: `probs[row_idx * d + sampled_id]` with `sampled_id` read from shared memory (written
   by atomicMin / block reduce); `indices[bx]`, `top_p_arr[row_idx]`, `seed_arr[bx * seed_stride]` (dead under the
   instantiation but present). [lifter]
10. Dynamic shared memory and type punning: `extern __shared__ __align__(alignof(...)) uint8_t smem_sampling[]`
    reinterpret_cast to `SamplingTempStorage_1024&`, a struct with an anonymous struct and two unions;
    `block_prim` is reused as deterministic_scan / reduce / reduce_int / adj_diff storage across phases, and
    `block_aggregate.value` is a shared broadcast slot rewritten several times per round. [lifter]
11. Integer, bool and 64-bit types: `int* output`, `bool* valid` outputs, `bool` arrays `greater_than_u[4]`,
    `valid[4]`, `greater_than_u_diff[4]`, `uint64_t` seeds, `int32_t` shared fields, `size_t` indices, null
    pointer locals and `ptr ? a : b` / `ptr == nullptr` tests, int stores of `-1`, `d`. [lifter + spec]
12. C++ structure: member functions of `vec_t_float_4` (`fill`, `cast_load` -> `cast_load_impl` -> `load`),
    `float4 data[1]` member written by `make_float4` and by `((float4*)ptr)[i]` (a cast-away-const float4 load from
    a non-const `float*` probs), `operator[]` through `((float*)(data))[i]`, references (`float&`, `int&`,
    `auto&`), struct passed by value, a capturing lambda `[&](float x) { return x > low; }` passed to a function
    template, CUB constructors on temporaries. [lifter]
13. Float selects with data-dependent thresholds: `pred(prob_vec[j]) ? prob_vec[j] : 0` (x > low),
    `(probs_vec[j] > pivot_0) ? probs_vec[j] : 0`; the reader knows relu / step / max / min forms against
    constants or values, not `x > t ? x : 0` with a runtime pivot (it is `x * step(x - t)`). [lifter]
14. Prover (if everything above were read): relating the per-round pivot sums `sum_k p_k [p_k > pivot]` to the
    spec's `above[b, j]`, and the rejection rule `above < top_p` to `step(top_p - above)`, would need the
    probabilistic argument of blocker 4; the per-thread split over `(i * 1024 + tx) * 4 + j` of 4100 terms with a
    guard also needs the guarded-split-sum rewrite. [prover]
15. Integer narrowing and mixed signedness (checked against upstream sampling.cuh at f1d6774, lines 633, 1029,
    1052, 1066): `temp_storage.sampled_id = d;` stores `uint32_t d` into the `int32_t` shared field;
    `sampled_id == d` compares `int` with `uint32_t` (usual arithmetic conversions to unsigned);
    `probs[row_idx * d + sampled_id]` converts the `int sampled_id` to unsigned for the index; and
    `atomicMin(int*, (i * BLOCK_THREADS + tx) * VEC_SIZE + j)` passes a `uint32_t` expression as `int`. The reader
    must model these conversions (all values here are in range, 0..4100, so they are value-preserving, but this
    has to be established, not assumed). [lifter]
16. Range of the random draw: `curand_uniform` returns values in (0, 1] (0 excluded, 1 included, per the cuRAND
    documentation), so `u = curand_uniform(&state) * q` can equal `q` exactly. In that case no prefix sum need
    exceed u (and with floating-point the total can also fall short), so the `sampled_id == d` branch, which falls
    back to `last_valid_id` from the int max-reduce (and the `last_valid_id == -1` early return), is a reachable
    path. Any later stochastic model of this kernel has to use the (0, 1] range and cover that fallback.
    [spec + lifter]

## Adversarial review (applied)

The review found the kernel faithful, the shapes and launch valid, and listed no must_fix items. It marked the
spec "not correct" only because no spec output corresponds to a kernel output (the kernel writes Philox-random
int/bool samples, the spec states the sampling distribution `ret`). This is the gap recorded in blockers 3, 4 and
11 and under "Spec gaps"; no closer faithful spec is expressible today, so spec.py is unchanged and the entry is
gap-blocked, not only reader-blocked. The review's two missed blockers were checked against the pinned upstream
source and added as blockers 15 and 16. kernel.cu, spec.py and meta.json are unchanged.

## NVRTC

**blocked: the gate has no curand header.** `python benchmarks/production/nvrtc_check.py benchmarks/production/flashinfer-sampling/kernel.cu`
now stops at `kernel.cu(41): catastrophic error: cannot open source file "curand_kernel.h"`: the gate compiles with the
CUDA toolkit runtime headers and CCCL only (`nvidia/cuda_runtime/include`, `nvidia/cuda_cccl/include`), and the
Philox generator (`curand_init`, `curand_uniform`, `curandStatePhilox4_32_10_t`) lives in the separate curand header
directory (pip `nvidia-curand-cu12`, `nvidia/curand/include`). With that one directory added (`-I`, checked with
`nvidia-curand-cu12` 10.3.10.19 unpacked in a scratch directory) the text compiles: **ok** with `--std=c++14`, no
`"std"` key needed. To accept it in the gate, `include_dirs()` of `nvrtc_check.py` would add
`("nvidia", "curand", "include")`; that is a decision for the gate's owner, not made here. Before this change the
text did not compile either: the port's own `#include <cstdint>` is a host header, and the bodiless `curand_init` /
`curand_uniform` / CUB declarations would be calls of nothing. Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header). Added `typedef int int32_t;`, `typedef unsigned char uint8_t;`,
  `typedef unsigned int uint32_t;`, `typedef unsigned long long uint64_t;` (`int8_t` is not used by any line).
- The whole "Minimal declarations (NOT upstream code)" block deleted. NVRTC provides `__host__`, `__align__`,
  `size_t`, `__shfl_sync`, `__shfl_up_sync`, `__shfl_xor_sync`, `atomicMin(int*, int)` and `make_float4` itself; the
  port had redefined `__host__` and `__align__` as macros and `size_t` as `__SIZE_TYPE__` (which NVRTC does not define,
  see the `identifier "__SIZE_TYPE__" is undefined` error of flashinfer-decode).
- The stubs of library classes deleted and replaced by the real headers upstream includes:
  `#include <cub/block/block_adjacent_difference.cuh>`, `<cub/block/block_reduce.cuh>`, `<cub/block/block_scan.cuh>`
  (`cub::BlockScan`, `BlockReduce`, `BlockAdjacentDifference`, the algorithm enums), `<cuda/functional>`
  (`cuda::maximum<>`) and `<curand_kernel.h>` (`curandStatePhilox4_32_10_t`, `curand_init`, `curand_uniform`).
  `using MaxReduceOp = cuda::maximum<>;` and `using namespace cub;` are as upstream.

The kernel and its helpers are untouched (the `asm("mul.rn.f32 ...")` of `ieee_mul` / `ieee_add` is NVRTC-valid; Lemma
refuses inline asm by rule 2, which is the reader's concern, not NVRTC's).
