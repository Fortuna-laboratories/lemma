# torchaudio-rnnt

## Provenance

- Kernel: pytorch/audio `src/libtorchaudio/rnnt/gpu/gpu_kernels.cuh` @ efaadd2ab0a31d871c9bb6b05262e302d07d4fe8,
  lines 71-332: `ComputeAlphas<DTYPE, CAST_DTYPE>` (`__device__`, 71-175), `ComputeBetasCosts<DTYPE, CAST_DTYPE>`
  (`__device__`, 177-285) and the `__global__` `ComputeAlphasBetasCosts<DTYPE, CAST_DTYPE>` (287-332) that runs
  the first on `threadIdx.y == 0` and the second on `threadIdx.y == 1`.
- Helpers inlined from the same commit: `Indexer2D`, `Indexer3D` and the macros `LOG_PROBS_SKIP_IDX`,
  `LOG_PROBS_EMIT_IDX` (`rnnt/gpu/kernel_utils.h` lines 17-43); `math::lse<float>` (`rnnt/gpu/math.cuh` lines
  31-44); `WARP_SIZE`, `HOST_AND_DEVICE`, `FORCE_INLINE` (`rnnt/macros.h` lines 3-8, the `USE_CUDA` branch).
- Host launcher: `rnnt/gpu/gpu_transducer.h` `Compute<DTYPE, CAST_DTYPE>` lines 145-178:
  `num_warps = (max_T + WARP_SIZE - 1) / WARP_SIZE`, `block_dims(num_warps, max_U, B * H)`,
  `thread_dims(WARP_SIZE, 2)`, no dynamic shared memory, arguments `(max_T, max_U, D, blank, logProbs,
  srcLengths, tgtLengths, alpha_counters, alphas, beta_counters, betas, costs, WARP_SIZE, num_warps, H)`.
  The counters are zeroed by `cudaMemset` in `IntWorkspace::ResetAlphaBetaCounters` (`rnnt/workspace.h`
  lines 122-133) before the launch; logProbs is written by the earlier `ComputeLogProbs` launch (not part of
  the pinned range: here it is the spec's input).
- Dispatch: `rnnt/gpu/compute.cu` lines 114-128: `THO_DISPATCH_V2(logits.scalar_type(), ..., Float, Half)` ->
  `Compute</*DTYPE=*/scalar_t, /*CAST_DTYPE=*/float>`; `options.nHypos_ = target_lengths.size(0) /
  logit_lengths.size(0)` (1 for the standard `torchaudio.functional.rnnt_loss`).
- Reference semantics: Graves 2012 (eqs. 16-18) and torchaudio's CPU reference
  (`rnnt/cpu/cpu_kernels.h` ComputeAlphaOneSequence / ComputeBetaOneSequence), cost = -beta(0, 0).
- License: BSD-2-Clause (repository LICENSE).
- Raw upstream copies: scratch only (`upstream/torchaudio-rnnt/`), never in the repo.

## Instantiation

`DTYPE = float`, `CAST_DTYPE = float` (fp32 logits; the Half dispatch also uses `CAST_DTYPE = float`, so the
recursions are fp32 either way and only `costs` would be half). `H = 1`. CUDA branch (`USE_ROCM` undefined),
so every `#ifndef USE_ROCM` keeps `__shfl_up_sync(0xffffffff, ...)`. `warpSize` inside the device functions is
CUDA's built-in (32); the `__global__` kernel's own `int warpSize` parameter (passed `WARP_SIZE = 32`) only
shadows it inside the kernel body, where it is unused, as is `numWarps`.

## Shapes

B = 2, max_T = 34, max_U = 3; logProbs [2, 34, 3, 2] (pairs (skip, emit) per (b, t, u)); srcLengths = [34, 34],
tgtLengths = [2, 2] (every sequence full length, the precondition `logits.size(1) == max(logit_lengths)`,
`logits.size(2) == max(target_lengths) + 1` of compute.cu holds). Outputs alphas [2, 34, 3], betas [2, 34, 3],
costs [2] (spec ret0, ret1, ret2). Upstream grid dim3(2, 3, 2), block dim3(32, 2).
- max_T = 34 is the smallest that gives two warps along t with a live thread in each in both passes: alpha
  thread t = 32 * bx + lane + 1 (block x = 1, lane 0 -> t = 33 < 34), beta thread t = 32 - 32 * bx - lane
  (block x = 1, lane 0 -> t = 0). With 33 the second warp would exist but every thread would exit at once.
  So the cross-block wait on the t-axis counter and the read of `alphas[idxr(b, 32, u)]` written by the other
  block are exercised.
- max_U = 3: blocks y = 0 and 1 are live in both passes (the u-axis wait `blockIdx.y > 0` is exercised), y = 2
  exits. B = 2 exercises blockIdx.z.
- num_targets D = 5 and blank = 0 are passed but unused by this kernel (only ComputeLogProbs / gradients use
  them); the values are arbitrary.
The Lemma launch grammar states only a 1-D grid and a 1-D block, so the launch line says `grid 12 block 64`
(= 2 * 3 * 2 and 32 * 2) and the kernel keeps blockIdx.y, blockIdx.z, threadIdx.y as written (blocker).

## Changes made while flattening (check against upstream)

1. Templates instantiated with `DTYPE = float`, `CAST_DTYPE = float`: `template <typename DTYPE, typename
   CAST_DTYPE>` headers dropped on the three functions; every `CAST_DTYPE` -> `float` (`const float* logProbs`,
   `volatile float* alphas/betas`, `float skip_prob`, `float val`, ...), `DTYPE* costs` -> `float* costs`,
   `DTYPE(-out)` -> `float(-out)`; the calls `ComputeAlphas<DTYPE, CAST_DTYPE>(` /
   `ComputeBetasCosts<DTYPE, CAST_DTYPE>(` -> `ComputeAlphas(` / `ComputeBetasCosts(`.
2. `#ifndef USE_ROCM ... #else ... #endif` (four places) resolved to the CUDA branch:
   `val = __shfl_up_sync(0xffffffff, skip_prob, i);` / `val = __shfl_up_sync(0xffffffff, val, 1);`.
3. `assert(threadIdx.y == 0 || threadIdx.y == 1);` removed (rule 5; holds for block dim3(32, 2)).
4. Namespaces `torchaudio::rnnt` dropped; `namespace math { }` kept around `lse` so `math::lse(...)` calls stay
   verbatim. The `#pragma once`, `#ifdef USE_CUDA`, `#include`s dropped.
5. Inlined verbatim: `#define WARP_SIZE 32`, `#define HOST_AND_DEVICE __host__ __device__`,
   `#define FORCE_INLINE __forceinline__` (macros.h CUDA branch; the other macros there are unused here and the
   `cuda_fp16.h` / `cuda_runtime.h` includes dropped), `#define LOG_PROBS_SKIP_IDX 0`,
   `#define LOG_PROBS_EMIT_IDX 1`, `struct Indexer2D`, `struct Indexer3D` (bodies verbatim; `in_range` and
   `Indexer4D` unused, not copied). `math::max`, `math::min` templates unused, not copied; the generic `lse`
   template declaration dropped and the `template <>` float specialization kept as a plain function (body
   verbatim).
6. `__global__ ComputeAlphasBetasCosts` parameters: buffer parameters alpha-renamed to spec names
   `alphas -> ret0`, `betas -> ret1`, `costs -> ret2` (and the matching call arguments
   `/*alphas=*/alphas -> /*alphas=*/ret0`, `/*beta=*/betas -> /*beta=*/ret1`, `/*costs=*/costs -> /*costs=*/ret2`);
   `logProbs`, `srcLengths`, `tgtLengths`, `alpha_counters`, `betaCounters` keep their names. The scalar
   parameters were removed from the list and declared as const locals of the same name at the top of the body:
   `const int maxSrcLen = 34; const int maxTgtLen = 3; const int numTargets = 5; const int blank = 0;
   const int warpSize = 32; const int numWarps = 2; const int H = 1;` (`int warpSize = 0`, `int numWarps = 0`,
   `int H = 1` had defaults; the launcher passes 32, 2, 1). The device functions keep their parameter lists
   (with `int H = 1` defaults) as upstream.
7. `// lemma:` lines added: shapes of logProbs, ret0, ret1, ret2 and the two int counter buffers ([B, max_U]),
   and the launch. Comments with provenance added at the top and before each copied region.
No arithmetic, loop, index, synchronization or memory-space change; `volatile`, `#pragma unroll`, the
spin-waits, atomics and `__threadfence()` are as written.

## Spec

spec.py writes the recursions from their definition (see its docstring) with Lemma's core calculus: one
`core.Scan` over t per column u (U = 3 unrolled in Python; column u reads column u - 1 for alpha, u + 1 for
beta as an already-defined tensor), `logaddexp(x, y) = log(exp(x) + exp(y))`. Beta runs over r = T-1-t and the
reversal is written as an exact one-hot sum, because the index calculus has no subtraction. Checked
numerically (scratch script) against an independent numpy DP on random log-probabilities: max abs error
alphas 2.9e-6, betas 5.2e-6, costs 9.8e-7 (float32), and alpha(T-1, U-1) + skip(T-1, U-1) == beta(0, 0).
The kernel's `lse(x, y) = max + log1pf(expf(min - max))` (branch on `y > x`) is the same real number.

### Spec gaps

- Variable lengths. The kernel reads `T = srcLengths[b]`, `U = tgtLengths[b] + 1` and computes only
  t < T, u < U; elements outside are left untouched (uninitialized workspace). Lemma cannot express
  recurrences whose start (beta starts at T_b - 1, U_b - 1) or length depends on data, nor "unwritten"
  elements. The spec covers only full-length sequences; srcLengths and tgtLengths are passed as index
  inputs but, being unused, are dropped from spec.lm (so the kernel's two `const int*` parameters bind to no
  spec buffer).
- No logaddexp / log1p primitive (written as log(exp + exp); fine over reals), no reversal or index
  subtraction (written as a one-hot sum), no 2-D recurrence (unrolled per column).
- alphas and betas are workspace buffers upstream (consumed by ComputeGradients); here they are spec outputs
  so the whole kernel result is checked.

## Baseline verdict

`python benchmarks/production/run.py torchaudio-rnnt -v --timeout 300`: **refused**, 0.2 s, stage front-end:

    candidate rejected by the front-end: the name '__host__' is reserved

(from `HOST_AND_DEVICE`, used by the inlined Indexer2D/Indexer3D/lse). Probing a scratch copy (never the
benchmark file) with each reported construct removed in turn gave, in order: `the name '__shfl_up_sync' is
reserved`, `the name '__threadfence' is reserved`, `use of undeclared identifier 'log1pf'`,
`use of undeclared identifier 'warpSize'`, `only function definitions may appear at the top level, found
CXXRecordDecl Indexer2D`, `... found UnsupportedNAMESPACE math`, `unsupported type 'volatile float *'`,
`unsupported type 'const int &'`, `unsupported statement WhileStmt`, `unsupported assignment <<=`.

## Blockers (whole kernel)

1. `__host__ __device__` qualifiers (`HOST_AND_DEVICE`) and `__forceinline__` on helpers: parser.
2. `struct Indexer2D` / `Indexer3D` with `const int&` reference members, constructor and `operator()`; used as
   `Indexer2D(maxU)(bTgt, blockIdx.y)` and `Indexer3D idxr(maxT, maxU); idxr(b, t, u)`: parser (C++ structs,
   references, operator overloading).
3. `namespace math { ... }` and `math::lse`: parser.
4. `const int& maxT = maxSrcLen;` reference locals: parser.
5. `volatile float*` buffers (alphas, betas): type the reader refuses.
6. CUDA built-in `warpSize` (not declared in the reader's preamble).
7. `log1pf` (not among the reader's math functions); `lse` branches on a float comparison `if (y > x)` with two
   returns (not a max/min/relu/step ternary form): needs `max(x,y) + log1p(exp(min - max)) = log(exp x + exp y)`.
8. Warp shuffles: `__shfl_up_sync(0xffffffff, skip_prob, i)` in a `for (i = 1; i < warpSize; i <<= 1)`
   Hillis-Steele inclusive prefix sum (alpha(t, 0), beta(t, U-1)), and a sequential 31-step
   `__shfl_up_sync(0xffffffff, val, 1)` chain where lane i == step i computes `lse(val + skip_prob, emit)`
   (a lane-serial recurrence along t). Also the loop step `i <<= 1` is not a loop form the reader accepts.
   Lanes that already returned (t >= T) are still named in the full mask.
9. Data-dependent bounds: `T = srcLengths[bSrc]`, `U = tgtLengths[bTgt] + 1` decide the early exit, the thread
   roles (`t == T - 2`, `u == U - 2`) and the addresses (`idxr(bTgt, T - 1, U - 1)`,
   `T - 1 - blockIdx.x * blockDim.x`). Index arithmetic with subtraction that can go negative
   (`t = T - 2 - ...`, `u = U - 2 - blockIdx.y`, tested with `t < 0`): the reader's naturals forbid it.
10. Early `return` inside `__device__` functions (not the `if (i >= n) return;` at the top of a kernel) under a
    data-dependent condition.
11. Atomics and spin-waits: `while (atomicAdd(counter, 0) < blockIdx.x) {}`,
    `while (atomicAdd(counter - 1, 0) <= blockIdx.x) {}`, `__threadfence(); atomicAdd(counter, 1);`: an
    inter-block dataflow ordering (block (x, y) waits for (x-1, y) and (x, y-1)). Lemma would need a model of
    these counters as a happens-before order across blocks of one launch.
12. Reads of memory the same launch writes, across blocks and threads: alpha(32 * bx, u) and alpha(t, u - 1),
    beta(T - 1 - 32 * bx, U - 1), beta(t + lane + 1, u), beta(t, u + 1), and alphas[idxr(b, 0, 0)] = 0 by one
    thread then read by others with no barrier. The reader refuses any launch that reads what it writes with
    more than one block; here the ordering comes only from blocker 11 (plus `volatile`).
13. Private int buffers `alpha_counters` / `betaCounters` zeroed by the host (`cudaMemset`) before the launch:
    no way to state a zero-initialized private buffer; and int buffers modified in place by atomics.
14. Several stores per element with different writers: alpha(0, u) is written by the `t == 1` thread (block x = 0, lane 0) of block row y = u - 1, alpha(t, 0) by blockIdx.y == 0 threads and alpha(t, u) by the rest; costs[b] by
    the one thread with t == 0 && u == 0. Not one store per output as the reader requires (needs a union of
    disjoint guarded stores).
15. 3-D grid (blockIdx.y, blockIdx.z) and 2-D block (threadIdx.y role split alpha/beta): launch grammar is 1-D.
16. Pointer arithmetic on int buffers (`int* counter = alpha_counters + ...; counter - 1`).
17. `alphas[...] = 0` (int literal stored to float), `float(-out)` functional cast: minor parser items.
18. Spec side: variable lengths not expressible (see Spec gaps); even at full lengths the proof would need the
    2-D logaddexp recurrence to match a per-column scan, and the parallel prefix scan to match a sequential sum.
