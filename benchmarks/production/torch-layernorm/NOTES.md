# torch-layernorm: PyTorch layer norm, forward (vectorized_layer_norm_kernel)

## Provenance

All files at pytorch/pytorch @ `7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962` (BSD-3-Clause).

| upstream file | lines | what was taken |
|---|---|---|
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 143-378 | `WelfordDataLN`, `cuWelfordOnlineSum`, `cuWelfordCombine`, `compute_stats`, `vectorized_layer_norm_kernel_impl` (non-double overload), `vectorized_layer_norm_kernel` (the pinned range) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 42-49 | `vec_size`, `aligned_vector` |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 1269-1336 | host launcher `launch_vectorized_layer_norm_kernel`: block `dim3(warp_size, threads_y)`, grid `M`, `nshared` |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 1338-1439 | `LayerNormKernelImplInternal`: vectorized-path condition (lines 1362-1413) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 1441-1461 | `LayerNormKernelImpl`: `AT_DISPATCH_FLOATING_TYPES_AND2(Half, BFloat16)`, `acc_t = acc_type<scalar_t, true>`, `static_cast<acc_t>(eps)` |
| aten/src/ATen/native/cuda/thread_constants.h | 17-19 | `num_threads() = C10_WARP_SIZE * 4 = 128` (!USE_ROCM) |
| aten/src/ATen/cuda/DeviceUtils.cuh | 49-57, 69-77 | `WARP_SHFL`, `WARP_SHFL_DOWN` (the `!USE_ROCM` branch) |
| c10/cuda/CUDAMathCompat.h | 10-18, 21, 122-124 | `__MATH_FUNCTIONS_DECL__`, `namespace c10::cuda::compat`, `rsqrt(float)` |
| torch/headeronly/macros/Macros.h | 269, 412 | `C10_HOST_DEVICE`, `C10_WARP_SIZE` (`!USE_ROCM`) |

Raw copies are in the scratchpad (`upstream/torch-layernorm/`), not in the repo.

## Scope

On CUDA, `LayerNormKernelImplInternal` launches ONE kernel for the vectorized path
(`vectorized_layer_norm_kernel`, the pinned kernel), which writes all three outputs of
`aten::native_layer_norm`: Y, mean and rstd. (The non-vectorized fallback,
`RowwiseMomentsCUDAKernel` + `LayerNormForwardCUDAKernel`, is taken only when N % 4 != 0 or a
buffer is misaligned; not ported.) The whole forward is therefore represented.

## Instantiation

- `T = float`, `T_ACC = acc_type<float, true> = float`, `rms_norm = false` (fp32 dispatched by
  `AT_DISPATCH_FLOATING_TYPES_AND2`; fp32 preferred; `LayerNormKernelImpl` uses rms_norm = false).
- Vectorized path: T is float, N = 260 <= 2^24, N % 4 == 0, freshly allocated X, Y, gamma, beta
  are 16-byte aligned, gamma and beta defined (nn.LayerNorm default `elementwise_affine=True`,
  `bias=True`). So the `gamma_vec != nullptr && beta_vec != nullptr` branch runs; the other three
  branches are runtime branches on pointer values and are kept verbatim.
- `!USE_ROCM`: warp size 32, `num_threads() = 128`, `max_threads_per_row = 128`,
  `threads_y = 128 / 32 = 4`; the while loop halves it only while `(threads_y/2) * 32 >= N/4`,
  i.e. `64 >= 65`: false, so `threads_y = 4`. Block `dim3(32, 4, 1)`, grid `M`,
  `nshared = 4 * 3/2 * sizeof(float) = 24` bytes (6 floats: meansigmabuf[0..3], countbuf[0..1]).
- `blockDim.y = 4 > 1`, so the shared-memory inter-warp tree (offsets 2, 1) runs; the
  `else` branch (`WARP_SHFL(..., 0)`, taken for blockDim.y == 1, i.e. N <= 128) is kept verbatim.
- `eps = 1e-5` (nn.LayerNorm default), `static_cast<float>(1e-5)` = `1e-05f`.

## Shapes

X = [2, 260], gamma = beta = [260]. M = 2 gives two blocks (one row each). N = 260 is the
smallest multiple of 4 for which the launcher keeps all 4 warps (N/4 = 65 > 64): every warp
role of the two-level cross-warp tree is populated (warps 2,3 write at offset 2; warp 1 writes
at offset 1; warps 0,1 then 0 merge). Lanes 0-64 of the 128 threads read one float4 each;
threads 65-127 keep the empty Welford state (count 0), so both the `count > 0` merge, the
`dataA.count == 0` shortcut and the `count == 0` branch of `cuWelfordCombine` occur. (No thread
loops twice over vectors; that needs N > 512.)

## Every change made while flattening (rule number in brackets)

kernel (layer_norm_kernel.cu 143-378):
1. [1] Dropped the template headers of `cuWelfordOnlineSum<U, rms_norm>`, `cuWelfordCombine<rms_norm>`,
   `compute_stats<T, rms_norm>`, `vectorized_layer_norm_kernel_impl<T, T_ACC, rms_norm, enable_if...>`,
   `vectorized_layer_norm_kernel<T, T_ACC, rms_norm>`; substituted `U -> float`, `T -> float`,
   `T_ACC -> float` (`static_cast<T_ACC>` -> `static_cast<float>`, `T_ACC rstd_val` -> `float rstd_val`,
   parameter types), and removed explicit template arguments at the call sites
   (`cuWelfordOnlineSum<acc_t, rms_norm>(...)` -> `cuWelfordOnlineSum(...)`,
   `cuWelfordCombine<rms_norm>(...)` -> `cuWelfordCombine(...)`, `compute_stats<T, rms_norm>(...)` ->
   `compute_stats(...)`, `vectorized_layer_norm_kernel_impl<T, T_ACC, rms_norm>(...)` -> `...impl(...)`).
2. [1] `using vec_t = aligned_vector<T, vec_size>` -> `using vec_t = aligned_vector`;
   `using acc_t = acc_type<T, true>` -> `using acc_t = float`.
3. [1] Every `if constexpr (!rms_norm)` resolved true: kept the then-branch body, dropped the
   else-branch (rms_norm code) and the `if constexpr` / braces around it (in cuWelfordOnlineSum,
   cuWelfordCombine, the four output loops, and the `mean[i1]` store). The indentation of the kept
   bodies is unchanged.
4. [1] `#if defined(USE_ROCM) && defined(USE_LAYERNORM_FAST_RECIPROCAL)` resolved false (twice): the
   `#else` lines kept, the ROCm lines and the directives dropped.
5. [1] The `std::is_same_v<T, double>` overload of `vectorized_layer_norm_kernel_impl` (lines 351-363,
   CUDA_KERNEL_ASSERT only) not instantiated for float: dropped.
6. [3] Scalar parameters `const int N` and `T_ACC eps` of `vectorized_layer_norm_kernel` removed from
   its parameter list and declared at the top of its body: `const int N = 260;`,
   `const float eps = 1e-05f;`; the call to the impl is unchanged.
7. [3] Renamed the `__global__` parameters `Y -> ret0`, `mean -> ret1`, `rstd -> ret2` (spec outputs);
   `X`, `gamma`, `beta` keep their names (spec inputs). Parameter order kept. The device function
   `vectorized_layer_norm_kernel_impl` keeps its own parameter names.
8. [4] Added `// lemma: shape` lines and `// lemma: launch vectorized_layer_norm_kernel grid 2 block 128`.
   Upstream's block is `dim3(32, 4, 1)` with 24 bytes of dynamic shared memory; the launch grammar
   states only a 1-D block and no dynamic shared size, so the block is written as its 128 threads
   and the 24 bytes only in a comment (blockers 7, 8). As in torch-softmax and vllm-topk-softmax.
9. Header comments added (ours). The kernels stay in `namespace at::native { namespace {` as upstream.

helpers (rule 2, bodies verbatim, instantiated):
10. `aligned_vector<scalar_t, vec_size>` -> `struct alignas(sizeof(float) * 4) aligned_vector { float val[4]; };`
    (template header dropped; the comment above it kept). `constexpr int vec_size = 4;` copied with its comment.
11. `WARP_SHFL<T>` and `WARP_SHFL_DOWN<T>` instantiated for float, `#if !defined(USE_ROCM)` resolved;
    at global scope as upstream.
12. `c10::cuda::compat::rsqrt(float)` and `__MATH_FUNCTIONS_DECL__` (`__CUDACC__`, not RTC, not HIP).
13. Macros `C10_HOST_DEVICE`, `C10_WARP_SIZE` (= 32) for `__CUDACC__` and `!USE_ROCM`.
14. `#include <cstdint> <type_traits>` (for `int64_t`; standard headers the upstream includes pull in).
15. [5] Host code, the other kernels (RowwiseMoments, LayerNormForward, gfx1250 warp-per-row, backward)
    and `can_vectorize` removed.

Nothing in the arithmetic, loops, indexing, synchronization, reduction order, vector widths
or types was changed. Upstream comments are kept verbatim (including "we don't use
--use_fast_math", whose apostrophe is the first thing the reader refuses).

## Spec

`spec.py` is written from `torch/_decomp/decompositions.py::native_layer_norm`
(`var_mean(..., unbiased=False, keepdim=True)`, `rstd = rsqrt(var + eps)`, `(x - mean) * rstd * w + b`),
rsqrt written `1 / sqrt`. Returns (Y, mean, rstd) = ret0 [2, 260], ret1 [2], ret2 [2]
(upstream mean/rstd are [M, 1]; same memory).

Numerical check (scratch, `check/emu.py`): a float64 NumPy emulation of the flattened kernel
(2 blocks x dim3(32, 4); per-thread online Welford over float4s, `__shfl_down_sync` tree with
out-of-range lanes reading their own value, the 2-level shared-memory warp tree, thread (0,0)'s
`sigma2 / N`, then the output loop) against the spec on random X, gamma, beta:
max abs diff 2.2e-16 (Y), 1.8e-17 (mean), 0 (rstd). Lemma itself could not lift the kernel.

## Spec gaps

- None: layer norm forward (mean, biased variance, 1/sqrt, affine) is expressible. Lemma has no
  `rsqrt` primitive, written `1 / sqrt(...)` (same function over the reals).
- The kernel's float counts and reciprocal-multiply (`a * (1.0f / b)`) are exact over the reals;
  no spec gap, but the proof needs the Welford/Chan merge identity.

## Baseline verdict

`python benchmarks/production/run.py torch-layernorm -v --timeout 300`:
**refused, stage front-end, 0.2 s**:

    candidate rejected by the front-end: no character literals

(the lexical screen refuses any `'`, here inside the upstream comment "we don't use --use_fast_math").

## Blockers (whole kernel, not just the first failure)

Found by reading the kernel and by probing a scratch copy (never this file) with each refusal
patched in turn: apostrophe -> `#include`/`#define` -> `__host__` reserved -> `__shfl_sync` reserved
-> `__restrict__` reserved -> default arguments (`warpSize`) -> `int64_t` -> top-level `constexpr`
variable -> top-level struct.

1. Lexical screen: `'` inside a comment refused as a character literal (comments should be stripped first).
2. Preprocessor: `#include <cstdint>/<type_traits>`; `#define C10_HOST_DEVICE __host__ __device__`,
   `#define __MATH_FUNCTIONS_DECL__ ...` (reserved name), `#pragma unroll`.
3. Reserved names: `__host__`, `__restrict__`, `__inline__`, `__forceinline__`, `__shfl_sync`,
   `__shfl_down_sync`, `warpSize`, `::rsqrtf`.
4. C++ structure: namespaces (`c10::cuda::compat`, `at::native`, anonymous) and qualified calls,
   top-level `constexpr int vec_size`, structs with constructors (`WelfordDataLN`) and an `alignas`
   struct with an array member (`aligned_vector`), `using` aliases (`vec_t`, `acc_t`, `U = decltype(...)`),
   generic lambdas (`auto fn_rcp_mul = [](auto a, auto b) {...}`, `fn_rcp`), `auto` locals,
   brace-init returns (`return {new_mean, ..., new_count};`) and brace-init struct locals
   (`WelfordDataLN wdB{...}`), `decltype(dataB.count){0}`, `const WelfordDataLN&` reference params,
   default arguments, `int64_t` locals, struct-valued device functions called in loops.
5. Vector loads/stores through a 16-byte struct: `reinterpret_cast<const vec_t*>(X)` then `X_vec[i]`,
   `data.val[ii]`, `gamma_vec[i].val[ii]`, and a vector STORE `Y_vec[i] = out` of a local struct
   whose `out.val[ii]` is written in an unrolled loop (the reader knows only `*(const float4*)(p + i)` loads).
6. Warp shuffles: `__shfl_down_sync(0xffffffff, v, offset, 32)` on three floats in a
   `for (offset = 16; offset > 0; offset >>= 1)` tree (lanes past the warp read their own value),
   plus `__shfl_sync(..., 0, 32)` broadcasts in the (dead here) blockDim.y == 1 branch.
7. 2-D thread block: `threadIdx.y`, `blockDim.y`, `thrx = threadIdx.x + threadIdx.y * blockDim.x`,
   upstream block `dim3(32, 4, 1)`; the launch grammar states only a 1-D block.
8. Dynamic shared memory: `extern __shared__ float s_data[]` (24 bytes from the launch), aliased by
   two pointers `meansigmabuf = buf` and `countbuf = buf + blockDim.y`, passed into a device function;
   the launch grammar has no dynamic-shared-memory size.
9. Block-level tree: a loop `for (offset = blockDim.y/2; offset > 0; offset /= 2)` with two
   `__syncthreads()` inside, inside a device function under `if (blockDim.y > 1)` (uniform), with
   conditions `threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2*offset` on loop-dependent
   bounds; then a broadcast of thread (0,0)'s result through shared memory and `__syncthreads()`, and an
   early `return` from inside a branch of the device function.
10. Welford arithmetic: per-thread online updates with float counts and reciprocal-multiply
    (`new_mean = mean + delta * (1.0f / new_count)`, `sigma2 + delta * (val - new_mean)`), Chan's merge
    `sigma2A + sigma2B + delta^2 * countA * (countB / count)` with `count > 0` and `dataA.count == 0`
    tests on float data (data-dependent-looking float conditions; counts are per-thread constants).
    The prover must know that this recurrence and tree equal the spec's two-pass mean and
    biased variance (algebraic identity with divisions by non-zero counts).
11. Pointer null tests: `gamma != nullptr ? ... : nullptr`, and four output branches selected by
    `gamma_vec != nullptr && beta_vec != nullptr` (runtime pointer comparisons; the reader must know
    that bound buffers are non-null).
12. `rsqrt` via `c10::cuda::compat::rsqrt` / `::rsqrtf` (read as `1 / sqrt`).
13. Strided loops from the 2-D thread index (`for (i = thrx; i < n_vec_to_read; i += numx)`) that
    accumulate a struct by function return (not `s += e`) and store vectors.
14. Outputs `mean[i1]`, `rstd[i1]` written under `if (thrx == 0)` from values every thread holds
    (wd.mean read back from shared memory), with `auto i1 = blockIdx.x` (unsigned) and an `int64_t`
    row offset.

## NVRTC

**needs-statement-change.** `python benchmarks/production/nvrtc_check.py --all` rejects this port (dialect `c++17`,
`"std": "c++17"` in `meta.json`) with exactly two errors, both on upstream statements in function bodies, which
this port does not edit:

- `auto fn_rcp_mul = [](auto a, auto b) {return a * (1.0f / b);};` in `cuWelfordOnlineSum` (line 82), and
- `auto fn_rcp = [](auto a) {return 1.0f / a;};` in `cuWelfordCombine` (line 99).

NVRTC says for each: `error: A function without execution space annotations (__host__/__device__/__global__) is
considered a host function, and host functions are not allowed in JIT mode. Consider using -default-device flag`.
A generic lambda (`auto` parameters) inside a `__device__` function does not inherit `__device__` under NVRTC
(a lambda with `float` parameters does, checked in a scratch file). Annotating it, `[] __device__ (auto a, ...)`,
needs `--extended-lambda`, which the launcher does not pass, so only rewriting the statement (a non-generic lambda
or inlining `a * (1.0f / b)`) would make NVRTC accept it. Both are statement changes; left as upstream.

Found afterwards: the same file, text unchanged, is accepted by NVRTC when it is given the option
`-default-device` (c++17, sm_90, passed as an extra NVRTC option in a scratch run): the generic lambdas are then
compiled as `__device__`. The gate and the launcher do not pass it. Proposed (gate / launcher owner, not this
lane): add `-default-device` to the NVRTC options. In scratch runs it also made the `__device__` annotations
added to unannotated helpers in d04_nll_logsoftmax_bwd, mamba-selective-scan-fwd, q07_marlin_int4_gemm and
fbgemm-tbe-fwd unnecessary (those files compile with the annotations removed and the option set).

Scaffolding changes made (the only other errors NVRTC gave, all gone):

- `#include <cstdint>` and `<type_traits>` removed (host headers; `<type_traits>` is not used by any line of the
  file). Added `typedef long long int64_t;` (used by `row_offset` in the kernel).
- `meta.json`: `"std": "c++17"`. Upstream uses nested namespace definitions (`namespace c10::cuda::compat {`,
  `namespace at::native {`), which are C++17; under c++14 NVRTC says `qualified name is not allowed`.
