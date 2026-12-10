# d12_flashinfer_chain_speculative_sampling

## Provenance

- Kernel: FlashInfer `include/flashinfer/sampling.cuh` @ f1d6774a7565e5fe4645d80833353ae399ef643a, lines 2320-2464
  (`flashinfer::sampling::ChainSpeculativeSampling<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM, VEC_SIZE,
  DETERMINISTIC, DType, IdType>`).
- Host launcher: same file, lines 2466-2505 (`ChainSpeculativeSampling<DType, IdType>`): `vec_size =
  std::gcd(16 / sizeof(DType), d)`, `DISPATCH_COMPUTE_CAP_NUM_THREADS` (BLOCK_THREADS = 1024 for cc >= 8, else 512),
  `smem_size = sizeof(SamplingTempStorage<BLOCK_THREADS, SCAN_ALGO, REDUCE_ALGO>)`, `nblks = batch_size`,
  `nthrs = BLOCK_THREADS`, `DISPATCH_ALIGNED_VEC_SIZE`, `DISPATCH_DETERMINISTIC`. `SCAN_ALGO = BLOCK_SCAN_WARP_SCANS`,
  `REDUCE_ALGO = BLOCK_REDUCE_WARP_REDUCTIONS` (lines 98-99).
- Binding: `csrc/sampling.cu` lines 348-392 (`chain_speculative_sampling`): only
  `sampling::ChainSpeculativeSampling<float, int>` is instantiated (the Python wrapper casts probs to float32 and ids
  to int32, so the README's fp16/bf16 DType variants are not dispatched by this binding).
  RNG strides from `validate_seed_offset_tensors` (lines 31-60): 0 when no seed/offset tensors.
- Python: `flashinfer/sampling.py` lines 788-830 (registered op) and 3048- (`chain_speculative_sampling`,
  `deterministic=True` default; seed/offset from `get_seed_and_offset(b * (n + 2), generator)` as scalars).
- Reference semantics: the speculative-sampling paper (Leviathan et al. 2023 / Chen et al. 2023), the docstring, and
  `tests/utils/test_sampling.py::test_chain_speculative_sampling` (4190-4251) and
  `test_chain_speculative_sampling_residual_normalizer` (4258-).
- Helpers inlined from the same commit (bodies verbatim, instantiated): `sampling.cuh` 42 (`MaxReduceOp`),
  49 (`using namespace cub`), 114-126 (`ValueCount<float>`), 129-134 (`BoolDiffOp`), 146-167
  (`SamplingTempStorage`), 191-269 (`DeterministicInclusiveSum`), 585-657 (`DeviceSamplingFromProb`);
  `utils.cuh` 344-347 (`ceil_div`); `vec_dtypes.cuh` 36-40 (`FLASHINFER_INLINE`), 754-765 (`cast_load_impl`),
  2295-2364 (`vec_t<float, vec_size>`). These are the same instantiations as in `../flashinfer-sampling/kernel.cu`
  (same commit, same template arguments); I re-diffed `DeterministicInclusiveSum`, `DeviceSamplingFromProb`,
  `SamplingTempStorage` and `vec_t<float, 4>` against the raw upstream file.
- Raw copies: scratchpad `upstream/d12_flashinfer_chain_speculative_sampling/` (sampling.cuh, utils.cuh,
  vec_dtypes.cuh, math.cuh, csrc/sampling.cu, flashinfer/sampling.py, tests/utils/test_sampling.py).
- License: Apache-2.0.

## Instantiation

`ChainSpeculativeSampling<1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS, 4, true, float, int>`:

- DType = float, IdType = int: the only pair the binding instantiates.
- sm_80 / sm_90: BLOCK_THREADS = 1024; `FLASHINFER_SAMPLING_LAUNCH_BOUNDS` is empty (only for `__CUDA_ARCH__ >= 1070`).
- VEC_SIZE = gcd(16 / 4, 4100) = 4 (the vector width of every vocab divisible by 4: 32000, 128256, 151936 ...).
- DETERMINISTIC = true: the Python default.
- Seed/offset as scalars from the generator: `seed_arr = offset_arr = nullptr`, `seed_stride = offset_stride = 0`,
  `seed_val = 42`, `offset_val = 0` (runtime values; any would do).

## Shapes

draft_probs [2, 2, 4100], draft_token_ids int32 [2, 2], target_probs [2, 3, 4100]; output_token_ids int32 [2, 3],
output_accepted_token_num int32 [2], output_emitted_draft_token_num int32 [2].

- batch 2: two blocks (grid = batch_size).
- num_speculative_tokens 2: the accept loop can accept one token and stop at the next (`break`), the second loop
  then runs over a rejected and a later position (`i != pos` both ways), and the -1 padding loop is non-empty
  when the first draft is rejected.
- vocab 4100 = 1025 float4 vectors: the smallest multiple of 4 above BLOCK_THREADS * VEC_SIZE = 4096, so both
  tile loops `for (i < ceil_div(d, 4096))` run twice (second pass with one live thread and the
  `(i * BLOCK_THREADS + tx) * VEC_SIZE < d` guard exercised), and the cross-tile aggregate / `break` are real.
- Launch `grid 2 block 1024`; dynamic shared memory 2080 bytes = sizeof(SamplingTempStorage<1024, ...>) with CCCL
  2.8 (taken from the flashinfer-sampling port, same struct and template arguments). The launch grammar has no
  dynamic-smem field; it is recorded in a comment only.

## Spec (spec.py) and its gaps

The op is randomised: per row it draws curand Philox uniforms, accepts draft token x_i while `u * p < q`
(probability min(1, q/p)), at the first rejected position (or the bonus position) draws one token from
relu(target - draft) normalised by inverse-CDF sampling, writes -1 after it, and adds accepted / emitted counts
into two int32 counters. Lemma cannot state "the output is a sample from D": it has no distributional claims, no
integer outputs, no curand Philox stream (its `Rand` is splitmix64), no data-dependent first-rejection position,
no in-place integer accumulation. The spec (written from the paper and docstring) states the real quantities the
outputs are drawn from:

- `ret0[b, i] = min(1, target_probs[b, i, x] / draft_probs[b, i, x])`, x = draft_token_ids[b, i] (written
  `1 - relu(1 - q / p)`, the gather via `pick`): the acceptance probability of each draft token.
- `ret1[b, i, :] = relu(target_probs[b, i] - draft_probs[b, i]) / sum(...)` for i < n: the residual distribution
  a rejection at i samples from.
- `ret2[b, 0, :] = target_probs[b, n] / sum(...)`: the bonus distribution (no draft distribution at position n).

Spec gaps (what Lemma lacks): random sampling / distributional equality; curand Philox4_32_10 (`curand_init`,
`curand_uniform`); integer outputs (token ids, -1 padding) and in-place `+=` on int counters; a position chosen by a
random comparison (`pos`), which decides which row of the residual is sampled; inverse-CDF index selection (first
index whose prefix sum exceeds u, with a `last_valid_id` fallback); the counters' expected values. Even a kernel
that matched this spec would only be checked against the distributions, not against the sampling itself.

## Flattening changes (check against upstream)

1. Template parameters substituted: BLOCK_THREADS = 1024, VEC_SIZE = 4 (both as `constexpr uint32_t` locals so
   every use stays verbatim), REDUCE_ALGORITHM as a `constexpr BlockReduceAlgorithm` local, DType -> float,
   IdType -> int (`IdType draft_id` -> `int draft_id`), `vec_t<float, VEC_SIZE>` -> `vec_t_float_4`,
   `SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>` -> `SamplingTempStorage_1024` (in the
   `__align__(alignof(...))` and the `reinterpret_cast`), `DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS,
   SCAN_ALGORITHM, REDUCE_ALGORITHM, DETERMINISTIC>(...)` -> `DeviceSamplingFromProb(...)` (its Predicate stays a
   template parameter: the lambda type cannot be named). `template<>` headers dropped,
   `FLASHINFER_SAMPLING_LAUNCH_BOUNDS(BLOCK_THREADS)` dropped (empty for this arch).
2. Scalar parameters `num_speculative_tokens` (2), `d` (4100), `seed_val` (42), `offset_val` (0), `seed_stride`
   (0), `offset_stride` (0) moved to const locals of the same name at the top of the body; the pointer parameters
   `seed_arr` / `offset_arr` (nullptr for this call) likewise became `uint64_t* ... = nullptr` locals so the
   `seed_arr ? seed_arr[...] : seed_val` lines stay verbatim. The six buffer parameters keep their upstream names
   (not spec names: the spec's outputs ret0/ret1/ret2 have no counterpart in the kernel).
3. Helpers inlined (list above): `if constexpr (DETERMINISTIC)` in DeviceSamplingFromProb resolved to its first
   branch (the BlockScan branch dropped); `cast_load_impl`'s `if constexpr (std::is_same_v<float, float>)` resolved
   to `dst.load`; `vec_t<float, 4>` keeps only the members this kernel (and its helpers) use: `store_global_*`,
   `load_global_*`, `cast_from`, `cast_store`, `memcpy` and the `static_assert` were dropped; `ceil_div` instantiated
   for `<uint32_t, uint32_t>`; `ValueCount<float>` -> `ValueCount_float`. Call-site / member template arguments
   dropped by the same instantiation: `DeterministicInclusiveSum<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM,
   REDUCE_ALGORITHM>(...)` (sampling.cuh 611) -> `DeterministicInclusiveSum(...)` (the definition is the
   `<4, 1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS>` instantiation), and the member template
   `template <typename T> cast_load(const T* ptr)` of `vec_t` (vec_dtypes.cuh 2350-2353) -> the non-template
   `cast_load(const float* ptr)` (T = float, the only use). `ieee_mul` / `ieee_add` are not used by this
   kernel and were not inlined.
4. Minimal declarations, not upstream code (each one a blocker): `#define __host__`, `#define __align__(n)`,
   typedefs for `size_t`, `uint8_t`, `int32_t`, `uint32_t`, `uint64_t` (in place of `<cstdint>`), `__shfl_sync`,
   `__shfl_up_sync`, `__shfl_xor_sync`, `atomicMin`, `make_float4`, `max(float, float)`, curand
   (`curandStatePhilox4_32_10_t`, `curand_init`, `curand_uniform`), `cuda::maximum<>`, CUB `BlockReduce`,
   `BlockScan`, `BlockAdjacentDifference` and the two algorithm enums.
5. Added `// lemma: shape` / `// lemma: launch` lines; my own added comments are written without apostrophes (the
   front-end screen refuses a `'` anywhere in the file, comments included). No upstream comment was changed: the
   upstream line 2352 already reads `// accept the draft models output` (checked against the raw pinned file).
6. Nothing else: arithmetic, loops, `#pragma unroll 2`, `break`s, synchronisation, shared-memory layout and the
   RNG calls are as upstream.

## Verdict (baseline, main 2fbbc46)

`python benchmarks/production/run.py d12_flashinfer_chain_speculative_sampling -v --timeout 300`:
**refused**, 0.2 s, stage `front-end` (re-run after review: same refusal, 0.1 s):
`candidate rejected by the front-end: `#define __host__` redefines a reserved name`.

The spec traces (15 tensors, outputs ret0 [2,2], ret1 [2,2,4100], ret2 [2,1,4100]). The first refusal is the
screen on the minimal declaration of the CUDA built-in `__host__` (used verbatim by upstream `ceil_div`); the next
one in the same screen is the function-like `#define __align__(n)` (CUDA built-in, used verbatim by the
`extern __shared__ __align__(...)` declaration), then reserved names (`__shfl_*_sync`, `__attribute__`,
`__align__`). Bypassing the screen in a scratch probe (not in the benchmark), clang reads the file, and the reader
refuses at the first top-level non-function: `only function definitions may appear at the top level, found
TypedefDecl size_t` (then structs, namespaces, classes, templates). No numerical check was possible: nothing gets
past the front end.

## Review follow-up

The adversarial review had no must_fix items. Of its missed-blocker notes: (a) the buffer-set mismatch is real and
is added as blocker 14; (b) the claim that the upstream comment `draft model's output` was rewritten is wrong:
the raw pinned sampling.cuh line 2352 is `// accept the draft models output`, which kernel.cu copies verbatim;
(c) the dropped template arguments at the `DeterministicInclusiveSum` call site and on `vec_t::cast_load` are now
listed in flattening change 3.

## Blockers (whole kernel, not only the first failure)

1. Random numbers: `curand_init(philox_seed, bx, philox_offset, &curand_state)` and four `curand_uniform` calls
   (one per draft position in each of the two loops, plus the residual draw). Philox state in a local struct.
   Spec gap too (no distributional claims, no Philox).
2. Data-dependent addresses: `target_probs[(row_idx * (n + 1) + i) * d + draft_id]` and
   `draft_probs[... * d + draft_id]` with `draft_id` read from `draft_token_ids`; every vector load of the residual
   loops is at row `pos`, a value chosen by the random accept test.
3. Data-dependent control flow / break / loop bounds: the accept loop `if (u * p < q) ... else { pos = i; break; }`;
   the counting loop `for (uint32_t i = pos; ...)` and `if (i != pos && u * p < q)`; `if (pos != num_speculative_tokens)`
   around the draft loads; the inverse-CDF tile loop `if (aggregate_relu_q_minus_p > u) break;`;
   `if (aggregate + aggregate_local > u)` in DeviceSamplingFromProb; `if (sampled_id == d)` fallback; the padding loop
   `for (; pos < num_speculative_tokens + 1; ++pos)` starting from a data-dependent `pos`.
4. Integer outputs and in-place read-modify-write: `output_token_ids[...] = draft_id / sampled_id / -1` (int32),
   `output_accepted_token_num[row_idx] += accepted_token_num` and `output_emitted_draft_token_num[row_idx] +=
   emitted_token_num` (tx == 0 only), unsigned counters `++accepted_token_num`.
5. Dynamic shared memory: `extern __shared__ __align__(alignof(SamplingTempStorage_1024)) uint8_t smem_sampling[]`
   reinterpret_cast to a struct holding a union of CUB temp storages, an anonymous struct of int / float fields and
   a nested union (`block_aggregate.value`); members written and read through `temp_storage.` / `temp_storage->`.
6. CUB block primitives (library calls): `BlockReduce<float,1024>::Sum(float)` (residual normaliser),
   `BlockReduce<float,1024>::Sum<4>(float[4])` (per-tile mass), `BlockReduce<int,1024>::Reduce(last_valid_index,
   cuda::maximum<>{})` (fallback index), `BlockAdjacentDifference<bool,1024>::SubtractLeft<4>(..., BoolDiffOp())`
   (first index where the CDF crosses u).
7. Warp shuffles / hand-written block scan: `DeterministicInclusiveSum` (Blelloch-style up/down sweep with
   `__shfl_up_sync`, `__shfl_sync(..., threadIdx.x | 0xffffffff)`, `__shfl_xor_sync`, lane-parity masks
   `(threadIdx.x + 1) % (offset * 2)`, and a second warp-level scan over per-warp sums in shared memory).
8. Atomics: `atomicMin(&(temp_storage->sampled_id), (i * BLOCK_THREADS + tx) * VEC_SIZE + j)` on shared memory.
9. Index selection as output: the sampled token is the first index whose prefix sum exceeds u (bool arrays,
   `greater_than_u`, adjacent difference, atomicMin), with `last_valid_index` (max over threads of the last index
   with positive mass) as fallback. No real-valued counterpart in Lemma (spec gap: argmin/first-crossing index).
10. C++ front-end constructs: function templates (`DeviceSamplingFromProb<Predicate>`), a lambda predicate
    `[&](float x) { return x > 0; }`, structs with member functions and `operator[]` returning `float&` through
    `((float*)(data))[i]` over a `float4` array (`vec_t_float_4`), `make_float4`, `float4* ` casts for the vector
    load, `max(float, float)` overload, `bool` arrays, `uint32_t` / `uint64_t` / `uint8_t` types, nullptr pointer
    locals and pointer-truth ternaries (`seed_arr ? seed_arr[...] : seed_val`), `constexpr` / `noexcept` /
    `__host__` on `ceil_div`, `FLASHINFER_INLINE` (`inline __attribute__((always_inline)) __device__`),
    namespaces / `using namespace cub`, top-level typedefs.
11. Preprocessor / reserved names: `__align__` and `__host__` are CUDA built-ins the Lemma prelude lacks; the screen
    refuses function-like macros and any `__`-prefixed name not in its list (`__shfl_*_sync`, `__attribute__`).
12. Redundant same-value stores: all 1024 threads of a block store the same `output_token_ids` elements (the accepted
    draft ids, the sampled id, the -1 padding) and the same `temp_storage.sampled_id = d`; a reader that requires
    one writer per element must accept benign same-value races.
13. Shared-memory union reuse (type punning across phases): `block_prim` is reused by the reduce, the deterministic scan, the adjacent difference
    and the int reduce, separated only by `__syncthreads()`.
14. Kernel and spec buffer sets do not line up: no kernel parameter is named `ret0` / `ret1` / `ret2`, and the
    kernel reads `output_accepted_token_num` / `output_emitted_draft_token_num` before writing them (in-place
    `+=`), so those two are inputs as well as outputs, with no matching spec inputs. As structured, no verifier
    improvement alone can prove this pair: it needs a spec with integer and sampled outputs (and in-out counters),
    i.e. the spec-side gaps above.

## NVRTC

**blocked: the gate has no curand header.** `python benchmarks/production/nvrtc_check.py benchmarks/production/d12_flashinfer_chain_speculative_sampling/kernel.cu`
now stops at `catastrophic error: cannot open source file "curand_kernel.h"`: the gate compiles with the CUDA toolkit
runtime headers and CCCL only, and the Philox generator (`curand_init`, `curand_uniform`,
`curandStatePhilox4_32_10_t`) lives in the separate curand header directory (pip `nvidia-curand-cu12`,
`nvidia/curand/include`). With that one directory added (`-I`, checked with `nvidia-curand-cu12` 10.3.10.19 unpacked in a
scratch directory) the text compiles: **ok** with `--std=c++14`, no `"std"` key needed. To accept it in the gate,
`include_dirs()` of `nvrtc_check.py` would add `("nvidia", "curand", "include")`; that is a decision for the gate's
owner, not made here (same as flashinfer-sampling). Before this change NVRTC rejected the text with
`kernel.cu(44): error: redefinition of default argument` (the port redeclared `__shfl_sync` and friends with default
`width` arguments NVRTC's own declarations already have). Scaffolding changes, nothing else:

- The whole "Minimal declarations (NOT upstream code)" block deleted: NVRTC provides `__host__`, `__align__`, `size_t`,
  `__shfl_sync`, `__shfl_up_sync`, `__shfl_xor_sync`, `atomicMin(int*, int)`, `make_float4` and `max(float, float)`
  itself (the port had redefined `__host__` and `__align__` as macros). Kept as `typedef`s: `uint8_t`, `int32_t`,
  `uint32_t`, `uint64_t` (NVRTC has no host headers).
- The stubs of library classes (`curandStatePhilox4_32_10_t`, `curand_init`, `curand_uniform`, `cuda::maximum`,
  `cub::BlockReduce`, `BlockScan`, `BlockAdjacentDifference`, all with no bodies) replaced by the real headers upstream
  includes: `<cub/block/block_adjacent_difference.cuh>`, `<cub/block/block_reduce.cuh>`, `<cub/block/block_scan.cuh>`,
  `<cuda/functional>`, `<curand_kernel.h>`. `using MaxReduceOp = cuda::maximum<>;` and `using namespace cub;` are as
  upstream.
