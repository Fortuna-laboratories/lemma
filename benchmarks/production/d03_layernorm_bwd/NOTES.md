# d03_layernorm_bwd: PyTorch layer norm, backward (dX, dgamma, dbeta)

## Provenance

All files at pytorch/pytorch @ `7ae3cf1096b3714a72aba1faaaadda1f24dd4c90` (BSD-3-Clause).

| upstream file | lines | what was taken |
|---|---|---|
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 569-710 | `layer_norm_grad_input_kernel_vectorized` (with its leading comment) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 752-852 | `blockReduceGammaBetaBackwardsHelper`, `blockReduceGammaBetaBackwardsWithChecks` |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 854-993 | `GammaBetaBackwardCUDAKernelTemplate` (with its leading comment) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 42-48 | `vec_size`, `aligned_vector` |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 995-1076 | host: `LaunchAndCheckGammaBetaBackwardKernel`, `ConfigureAndLaunchGammaBetaBackwardKernel` (threads, blocks, shmem_sz, aligned_grid, skip_block_reduction) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 1082-1176 | host: `ShouldUseHugeMGammaBetaBackwardKernel`, `LaunchGammaBetaBackwardCUDAKernel` (tile choice by M) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 1910-2053 | host: `LayerNormBackwardKernelImplInternal` (!USE_ROCM: threads_per_row, nshared, vectorized-path condition; gamma/beta launch with block_dim_x = 32) |
| aten/src/ATen/native/cuda/layer_norm_kernel.cu | 2055-2070 | `LayerNormBackwardKernelImpl`: `AT_DISPATCH_FLOATING_TYPES_AND2(Half, BFloat16)`, rms_norm = false |
| aten/src/ATen/native/cuda/block_reduce.cuh | 30-36, 51-57, 77-92 | `WarpReduceSum<T>`, `Block1D`, `BlockReduceSum<T, B = Block1D>` (namespace `at::native::cuda_utils`) |
| aten/src/ATen/cuda/DeviceUtils.cuh | 17-21, 49-57, 69-77 | `WARP_SYNC`, `WARP_SHFL<T>`, `WARP_SHFL_DOWN<T>` (the `!USE_ROCM` branches) |
| aten/src/ATen/native/cuda/thread_constants.h | 17-19 | `num_threads() = C10_WARP_SIZE * 4 = 128` (host, for threads_per_row and nshared) |
| torch/headeronly/macros/Macros.h | 412-413 | `C10_WARP_SIZE 32`, `C10_WARP_SIZE_LOWER_BOUND 32` (!USE_ROCM) |

Raw copies are in the scratchpad (`upstream/d03_layernorm_bwd/`), not in the repo.

## Scope

The pinned range (466-1000) holds `compute_gI`, `layer_norm_grad_input_kernel`,
`layer_norm_grad_input_kernel_vectorized`, `GammaBetaBackwardSimpleCUDAKernel`, the two gamma/beta
helpers and `GammaBetaBackwardCUDAKernelTemplate`. On CUDA (!USE_ROCM),
`LayerNormBackwardKernelImplInternal` launches, for an fp32 input with weight:

1. `layer_norm_grad_input_kernel_vectorized` (when N % 4 == 0 and dY, X, gamma, dX are 16-byte
   aligned; otherwise `layer_norm_grad_input_kernel` = `compute_gI`), which writes dX;
2. `GammaBetaBackwardCUDAKernelTemplate` through `LaunchGammaBetaBackwardCUDAKernel<T, T_ACC, 32>`,
   which writes dgamma and dbeta (for huge M it writes partial sums followed by an ATen
   `.sum(0)`; not this configuration).

Both are in kernel.cu, launched in upstream order, so the whole of `native_layer_norm_backward`
(output_mask all true) is represented. Not ported: `compute_gI` / `layer_norm_grad_input_kernel`
(non-vectorized fallback, not launched for aligned N % 4 == 0 input), `GammaBetaBackwardSimpleCUDAKernel`
(ROCm only, `#if defined(USE_ROCM)` at line 1996), `cuComputeGradInput` / two-pass gamma-beta
(ROCm only).

## Instantiation

- `T = float`, `T_ACC = acc_type<float, true> = float`, `rms_norm = false`, `T_OUT = T = float`
  (`AT_DISPATCH_FLOATING_TYPES_AND2` dispatches float; fp32 preferred; `LayerNormBackwardKernelImpl`
  calls the `rms_norm = false` default).
- dX: `bTargetDataTypes` (float), `bVectorSizeMultiple` (132 % 4 == 0), `bAlignedBuffers` (fresh
  allocations are 16-byte aligned) -> vectorized kernel. `threads_per_row =
  min(round_up(ceil_div(132, 4), 32), num_threads() = 128) = min(64, 128) = 64`; `blocks = M = 9`;
  `nshared = (128 / 32) * sizeof(float) = 16` bytes.
- dgamma/dbeta: `ShouldUseHugeMGammaBetaBackwardKernel` false (M = 9 <= 65536); `M < 64` ->
  `ConfigureAndLaunchGammaBetaBackwardKernel<float, float, block_dim_x = 32, block_dim_y = 1,
  rows_per_block_y = 8, false>`; `block_dim_y == 1` -> `skip_block_reduction = true`;
  `aligned_grid = (9 % 8 == 0) && (132 % 32 == 0) = false`; `threads = dim3(32, 1)`,
  `blocks = dim3(5, 1)`, `shmem_sz = (32 + 1) * 1 * 4 * 2 = 264` bytes (allocated, unused on this
  path). Within the kernel, column blocks 0-3 take `check_x = false`, block 4 (columns 128-159)
  `check_x = true`; row tile 0 (rows 0-7) the `check_y = false` helper, row tile 1 (row 8) the
  `check_y = true` helper. So all four helper instantiations run.
- gamma, dX, dgamma, dbeta all defined (nn.LayerNorm default affine, output_mask all true): the
  `gamma != nullptr`, `if (dg)`, `if (db && ...)` tests are runtime pointer tests and kept verbatim.

Alternative configurations upstream also dispatches and that this port does not exercise: the
`M >= 64` tiles (`block_dim_y` 8/16/32, `skip_block_reduction = false`: shared-memory transpose plus
`WARP_SHFL_XOR` tree, lines 949-992), and the huge-M partial-sum path. The M < 64 tile was chosen
because it is the smallest real configuration; a port with M = 64 would exercise the block-reduce
branch at 7x the size.

## Shapes

dY, X [9, 132], mean, rstd [9], gamma [132].
- N = 132: smallest multiple of 4 with more than one warp in the dX block (N / 4 = 33 > 32), so
  `BlockReduceSum`'s cross-warp step runs (warp 1 writes `shared[1]`, warp 0 reduces), and lanes 33-63
  have no vectors and add zeros. Also 132 % 32 != 0, so the gamma/beta kernel has interior column
  blocks and a ragged last block (both `check_x` paths). (Each dX thread reads at most one vector; a
  second trip of the strided loop needs N > 256.)
- M = 9: smallest M with two row tiles of 8 where the last is ragged (both `check_y` paths) and
  more than one dX block.

## Every change made while flattening (rule number in brackets)

layer_norm_grad_input_kernel_vectorized (569-710):
1. [1] Dropped `template<typename T, typename T_ACC, bool rms_norm>`; `T -> float`, `T_ACC -> float`
   everywhere (parameter types, locals, `static_cast<T_ACC>` -> `static_cast<float>`, `T(1)` -> `float(1)`,
   `T_ACC(1)` -> `float(1)`, `T_ACC fH` -> `float fH`).
2. [1] `using vec_t = aligned_vector<T, vec_size>` -> `using vec_t = aligned_vector`.
3. [1] Every `if constexpr (!rms_norm)` resolved true: kept the then-branch statements, dropped the
   else-branch (rms_norm) and the `if constexpr` line and its braces (mean_val load, both stats loops,
   both BlockReduceSum calls, the thread-0 stores, the reads back, both output loops).
4. [3] Scalar parameter `const int N` removed from the parameter list, declared `const int N = 132;`
   at the top of the body.
5. [3] Parameter `dX` renamed `ret0` (spec output); its one use `T* dX_i = dX + row_offset` ->
   `float* dX_i = ret0 + row_offset`. dY, X, mean, rstd, gamma keep their names (spec inputs).
6. [2] `cuda_utils::BlockReduceSum(...)` calls unchanged; the callee is inlined as a definition (below).

blockReduceGammaBetaBackwardsHelper (752-826) and blockReduceGammaBetaBackwardsWithChecks (828-852):
7. [1] Dropped the template headers. `T, T_ACC -> float`; `block_dim_x -> 32`, `block_dim_y -> 1`,
   `rows_per_block_y -> 8` (`rows_per_thread_y = 8 / 1`, `blockIdx.x * 32`, `blockIdx.y * 8`,
   `M_start + 8 - 1`, `8 * gridDim.y`); `check_x`, `check_y` substituted by `true`/`false` in the
   expressions that use them (`if (false && thread_x >= N)`, `if (!true || M_end < M)`, ...), kept
   as expressions, not simplified.
8. [1] The helper is instantiated four times (check_x, check_y in {false, true}^2, all reached) and the
   WithChecks function twice (check_x in {false, true}, check_y = true); C++ cannot overload on these,
   so the copies are named `..._cx0_cy0`, `..._cx0_cy1`, `..._cx1_cy0`, `..._cx1_cy1` and
   `blockReduceGammaBetaBackwardsWithChecks_cx0_cy1`, `_cx1_cy1`; the explicit template argument lists
   at the call sites (`blockReduceGammaBetaBackwardsHelper<T, T_ACC, ..., rms_norm>`) are replaced by
   the matching copy's name (the call's line break before the argument list kept).
9. [1] `if constexpr (!rms_norm)` resolved true in both places (mean load; mean_reg/dg_sum/db_sum
   update), else-branches dropped.

GammaBetaBackwardCUDAKernelTemplate (854-993):
10. [1] Dropped the template header; `T, T_ACC, T_OUT -> float`; `__launch_bounds__(block_dim_x *
    block_dim_y)` -> `__launch_bounds__(32 * 1)`; `rows_per_block_y / block_dim_y` -> `8 / 1`;
    `static_assert(skip_block_reduction == (block_dim_y == 1), ...)` -> `static_assert(true == (1 == 1), ...)`;
    `blockIdx.x * block_dim_x + block_dim_x - 1` -> `blockIdx.x * 32 + 32 - 1`; `* block_dim_x` -> `* 32`
    in `thread_x`; `aligned_grid || thread_x < N` -> `false || thread_x < N`; `db && !rms_norm` ->
    `db && !false` (as `ret2 && !false`).
11. [1] `if (aligned_grid) { ...WithChecks<..., false, false, ...> } else { ... }`: aligned_grid is a
    template constant, false here; the then-branch is dead and dropped, the `if (aligned_grid)`/`else`
    lines dropped and the else-block kept as a bare `{ ... }` block with its comment and indentation.
12. [1] `if constexpr (skip_block_reduction)` resolved true: the then-block kept as a bare `{ ... }`
    block; the else-branch (block-reduce path, lines 949-992: dynamic `extern __shared__ char s_data1[]`,
    transpose, `WARP_SHFL_XOR` tree, its static_asserts) dropped as dead for this instantiation.
13. [3] Scalar parameters `int64_t M`, `int64_t N` removed from the parameter list, declared
    `const int64_t M = 9; const int64_t N = 132;` at the top of the body.
14. [3] Parameters `dg -> ret1`, `db -> ret2` (spec outputs) in the declaration and all uses
    (`if (dg)`, `dg[...] = dg_sum`, `if (db && ...)`, `db[...] = db_sum`). dY, X, mean, rstd keep their
    names. Parameter order kept (minus M, N).

helpers (rule 2, bodies verbatim, instantiated):
15. `vec_size` (line 42, with its comment) and `aligned_vector<float, 4>` ->
    `struct alignas(sizeof(float) * 4) aligned_vector { float val[4]; };` (template header dropped,
    comment above kept).
16. `WarpReduceSum<float>`, `Block1D`, `BlockReduceSum<float, Block1D>` (template headers dropped,
    `T -> float`, `B::` -> `Block1D::`, `T(0)` -> `float(0)`), with their comments, inside
    `namespace at::native::cuda_utils` as upstream. `BlockReduceMax`, `WarpReduceMax`, `Block2D`,
    `BlockReduce`, `kCUDABlockReduceNumThreads` and the include of SharedReduceOps.h not used: not copied.
17. `WARP_SYNC`, `WARP_SHFL<float>`, `WARP_SHFL_DOWN<float>` from DeviceUtils.cuh, template headers
    dropped, `#if !defined(USE_ROCM)` resolved (ROCm lines and directives dropped), at global scope as upstream.
18. Macros `C10_WARP_SIZE 32`, `C10_WARP_SIZE_LOWER_BOUND 32` (!USE_ROCM, non-HIP branch).
19. `#include <cstdint>` (for `int64_t`; upstream gets it through its ATen includes).

other:
20. [4] `// lemma: shape` lines for the 5 inputs and 3 outputs, and
    `// lemma: launch layer_norm_grad_input_kernel_vectorized grid 9 block 64`,
    `// lemma: launch GammaBetaBackwardCUDAKernelTemplate grid 5 block 32` (upstream
    `dim3(5, 1)` x `dim3(32, 1)`; the dynamic shared memory sizes 16 B and 264 B are recorded in a
    comment only: the launch grammar has none).
21. [5] Host code, the other kernels of the file, `can_vectorize` and `kCUDANumThreads` removed.
    Header comments added (ours). The kernels stay in `namespace at::native { namespace {` as upstream.

Nothing in the arithmetic, loops, bounds, indexing, synchronization, reduction order, vector widths
or types was changed. Upstream comments are kept verbatim.

## Spec

`spec.py` is written from `torch/_decomp/decompositions.py::native_layer_norm_backward`
(`x_hat = (input - mean) * rstd`, `grad_x_hat = grad_out * weight`, `inner = N * grad_x_hat -
sum(grad_x_hat) - x_hat * sum(x_hat * grad_x_hat)`, `d_input = rstd / N * inner`,
`d_weight = sum_rows(grad_out * x_hat)`, `d_bias = sum_rows(grad_out)`), with mean and rstd free
inputs as they are to the op. Returns (dX, dgamma, dbeta) = ret0 [9, 132], ret1 [132], ret2 [132].

Numerical check (scratch, `check/emu.py`): a float64 NumPy emulation of the flattened kernels
(9 blocks x 64 threads with float4-groups, `__shfl_down_sync` tree where lanes past 31 keep their own
value, the two-level `BlockReduceSum` with shared[wid], the output loop; then 5 x 32 threads of the
gamma/beta kernel with both check_x and check_y paths and the `WARP_SHFL` lane-i broadcast of
mean/rstd) against the decomposition formula on random inputs: max abs diff 1.8e-15 (dX),
1.8e-15 (dgamma), 0 (dbeta). Lemma itself could not lift the kernel.

## Spec gaps

- None. Everything (row sums, column sums, broadcasts of per-row statistics) is expressible.
  (The spec is the PyTorch decomposition; the kernel computes the same real function but in a
  different association: `(fH * g * dy - (x - mean) * rstd * s2 - s1) * ((1 / fH) * rstd)`, which the
  prover has to normalize.)

## Baseline verdict

`python benchmarks/production/run.py d03_layernorm_bwd -v --timeout 300`:
**refused, stage front-end, 0.2 s**:

    candidate rejected by the front-end: no string literals

(the message string of the `static_assert(true == (1 == 1), "skip_block_reduction must match ...")`
in `GammaBetaBackwardCUDAKernelTemplate`).

## Blockers (whole kernel, not just the first failure)

Found by reading the kernels and by probing a scratch copy (never this file) with each refusal
patched in turn: string literal -> apostrophes in comments -> `#include` / `#pragma unroll` ->
`__syncwarp` reserved -> `__launch_bounds__` reserved -> `int64_t` -> namespaces -> `>>=` ->
`WARP_SHFL_DOWN` call with default/converted args (UNEXPOSED_EXPR) -> top-level struct `Block1D`
-> `vec_t` / `aligned_vector` (dX kernel then removed from the probe) -> `long` -> `float &`
reference parameters -> `constexpr` local -> `&` operator -> array initializer `= {0}` -> `bool`
local -> `*` on a `float*` to a local. The probe stopped there.

1. Lexical screen: a string literal (static_assert message) and `'` in comments (`It's faster`, `we don't need`) refused as character literals.
2. Preprocessor: `#include <cstdint>`, `#pragma unroll` (x6).
3. Reserved names / attributes: `__restrict__`, `__forceinline__`, `__inline__`, `__launch_bounds__`,
   `__syncwarp`, `__shfl_sync`, `__shfl_down_sync`, `warpSize` (default argument), `static_assert`.
4. C++ structure: namespaces (`at::native`, `at::native::cuda_utils`, anonymous) and the qualified call
   `cuda_utils::BlockReduceSum`; top-level `constexpr int vec_size`; top-level structs (`Block1D` with
   static member functions, `alignas` struct `aligned_vector` with an array member); `using vec_t`;
   `auto` locals (`const auto bIdx`, `const auto gamma_val`, ...); brace-init locals
   (`float stats_x1{0}, stats_x2{0}`); `constexpr int` locals; local arrays with `= {0}`; `bool`
   locals; `int64_t` locals and C-style `(int64_t)` casts; `float &` reference parameters
   accumulated through two levels of calls (`dg_sum`, `db_sum`); default arguments; `void`
   device functions called for their side effect; `return __syncwarp(mask);` in a void function.
5. Warp shuffles: `__shfl_down_sync` tree in `WarpReduceSum` (offsets 16..1 with `>>=`, out-of-range
   lanes keep their own value); `__shfl_sync(mask, v, i, 32)` broadcast of lane i's mean/rstd in the
   gamma/beta helper (a lane reading another lane's register, i a loop counter); `__syncwarp`.
6. Block reduction: `BlockReduceSum` called twice in a row on the same shared buffer
   (`__syncthreads()` inside a device function, `shared[wid]` written by lane 0 of each warp, read
   back as `tid < Warps() ? shared[lid] : 0`, the result valid only in thread 0), followed by
   thread 0 broadcasting both sums through `reduce_buf[0..1]` and a barrier. The prover must know
   the two-level tree equals the row sum (and that the extra lanes add zeros).
7. Dynamic shared memory: `alignas(sizeof(double)) extern __shared__ char shared_data[]`,
   reinterpreted as `float*` (`reinterpret_cast<float*>(&shared_data)`), 16 bytes from the launch;
   the launch grammar has no dynamic-shared size. (The gamma/beta launch passes 264 bytes it does
   not use on this path.)
8. Vector loads and stores through a 16-byte struct: `reinterpret_cast<const vec_t*>(X_i)` then
   `X_i_vec_ptr[vec_idx]` struct copies into registers, `.val[k]` reads, and a vector STORE
   `dX_i_vec[vec_idx] = dX_i_vec_reg` of a local struct written element by element; the
   `gamma_vec_ptr` selected by `(gamma != nullptr) ? ... : nullptr`; the register `gamma_vec_reg`
   initialised in a loop and conditionally overwritten.
9. Loops: strided loops with an `unsigned int l` carried across loops (`l = threadIdx.x * vec_size;
   for (; l + vec_size - 1 < N; l += blockDim.x * vec_size)` with no init clause, reused by the
   tail loops `for (; l < N; l++)` and `for (; l < N; l += blockDim.x)`, which never run here);
   a grid-stride loop over row tiles `for (M_start = blockIdx.y * 8; M_start < M; M_start += 8 *
   gridDim.y)` that calls helpers accumulating into the caller's floats; `#pragma unroll` loops over
   a thread array (`dY_regs[i]`, `X_regs[i]`) filled conditionally.
10. 2-D thread/grid indices: `threadIdx.y`, `blockDim.y`, `blockIdx.y`, `gridDim.y` (all 1 / 0
    here, from `dim3(32, 1)` and `dim3(5, 1)`); the launch grammar is 1-D.
11. Bitwise / integer ops: `& (C10_WARP_SIZE - 1)` for the lane id; `>>=` in the shuffle loop;
    `bool` flags (`active`) and conditions on template constants (`false && ...`, `!true || ...`).
12. Data-independent but runtime pointer tests: `gamma != nullptr`, `if (ret1)`, `if (ret2 && !false)`
    (the reader must know bound buffers are non-null).
13. Guarded loads with conditions mixing lane and loop variables (`lane_id < 8 && mean_index +
    lane_id < M`, `thread_x >= N`, `current_y >= M`), and stores under `if (false || thread_x < N)`
    with an index `thread_y * N + thread_x` built from 64-bit casts.
14. Algebra for the prover: the kernel's dX is `(N*g*dy - (x-mean)*rstd*s2 - s1) * ((1/N)*rstd)`
    with s1, s2 the row sums, against the decomposition's `rstd/N * (N*g - sum g - x_hat*sum(x_hat*g))`;
    dgamma is a column sum split as row tiles of 8 rows (loads into a register array then a second
    loop that adds them), dbeta a plain column sum.

## NVRTC

`python benchmarks/production/nvrtc_check.py --all` says ok for this port (dialect `c++17`, `"std": "c++17"` in
`meta.json`). Before this change NVRTC rejected the text with
`kernel.cu(41): catastrophic error: cannot open source file "cstdint"`. Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header) and replaced by `typedef long long int64_t;` with a comment (used by
  the kernels' index locals and parameters, which upstream takes from the ATen headers).
- `meta.json`: `"std": "c++17"`. Upstream needs C++17: nested namespace definitions (`namespace
  at::native::cuda_utils {`, `namespace at::native {`: under c++14 NVRTC says `qualified name is not allowed`) and
  the one-argument `static_assert(rows_per_thread_y <= C10_WARP_SIZE_LOWER_BOUND);` in the
  `GammaBetaBackwardCUDAKernelTemplate` body (`the one-argument version of static_assert is not enabled in this
  mode`). The statement is not edited, so the dialect is c++17.
- Not changed: `__shfl_sync` / `__shfl_down_sync` for float, `__syncwarp`, `warpSize`, `__forceinline__`
  and the rest, all NVRTC's own and accepted as written.
