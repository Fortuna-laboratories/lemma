# torch-groupnorm: PyTorch group norm, forward statistics (RowwiseMomentsContiguousCUDAKernel)

## Provenance

All files at pytorch/pytorch @ `7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962` (BSD-3-Clause).

| upstream file | lines | what was taken |
|---|---|---|
| aten/src/ATen/native/cuda/group_norm_kernel.cu | 45-98 | `RowwiseMomentsContiguousCUDAKernel` (the pinned kernel) |
| aten/src/ATen/native/cuda/group_norm_kernel.cu | 818-997 | host launcher `GroupNormKernelImplInternal`: `num_threads`, `kVecSize`, grid `N * G`, dispatch (lines 853-855, 905-927) |
| aten/src/ATen/native/cuda/group_norm_kernel.cu | 999-1027 | `GroupNormKernelImpl`: `AT_DISPATCH_FLOATING_TYPES_AND2(Half, BFloat16)`, `static_cast<scalar_t>(eps)` |
| aten/src/ATen/native/SharedReduceOps.h | 67-150 | `WelfordData`, `WelfordOps` (`reduce`, `combine`, `project`, `translate_idx`, `warp_shfl_down`, constructor; `__CUDACC__` branch) |
| aten/src/ATen/native/cuda/block_reduce.cuh | 51-57, 118-145 | `Block1D`, `WarpReduce`, `BlockReduce` |
| aten/src/ATen/cuda/DeviceUtils.cuh | 68-77 | `WARP_SHFL_DOWN` (the `!USE_ROCM` branch) |
| aten/src/ATen/native/cuda/DeviceSqrt.cuh | 19-23 | `device_sqrt` (the `!USE_ROCM` branch) |
| aten/src/ATen/native/cuda/MemoryAccess.cuh | 209-213 | `aligned_vector` |
| c10/cuda/CUDAMathCompat.h | 10-18, 122-124 | `__MATH_FUNCTIONS_DECL__`, `rsqrt(float)` |
| torch/headeronly/macros/Macros.h | 267-270, 410-414 | `C10_HOST_DEVICE`, `C10_DEVICE`, `C10_WARP_SIZE{,_LOWER_BOUND,_UPPER_BOUND}` (`!USE_ROCM`) |

Raw copies are in the scratchpad (`upstream/torch-groupnorm/`), not in the repo.

## Scope

Group norm forward on CUDA (`GroupNormKernelImplInternal`) launches up to three kernels for a
contiguous input with an affine weight and bias:
1. `RowwiseMomentsContiguousCUDAKernel` (the pinned kernel), which writes `mean` and `rstd` per (n, g);
2. `ComputeFusedParamsCUDAKernel`, which writes `a = rstd * gamma`, `b = -a * mean + beta` per (n, c);
3. a TensorIterator `gpu_kernel` with the lambda `a * x + b`, which writes Y.

Only (1) is ported. (3) comes from ATen's `gpu_kernel` template machinery (Loops.cuh /
CUDALoops.cuh: TensorIterator offset calculators, vectorized and unrolled elementwise
templates selected at run time), which cannot be flattened under the rules (it is code
generation, not a plain file); without (3), (2) writes buffers nobody reads. The spec is
therefore the statistics `native_group_norm` returns as its 2nd and 3rd outputs:
`mean[n, g]` and `rstd[n, g] = 1 / sqrt(var_biased + eps)`. This is exactly what the
pinned kernel writes.

## Instantiation

- `T = float`, `T_ACC = acc_type<float, true> = float` (fp32 is dispatched by
  `AT_DISPATCH_FLOATING_TYPES_AND2`; fp32 preferred).
- Contiguous (NCHW) input, so not the channels-last kernels.
- `kVecSize = 16 / sizeof(float) = 4`; `D * HxW = 32` is a multiple of 4 and a freshly allocated
  X is 16-byte aligned, so `RowwiseMomentsContiguousCUDAKernel<4, float, float>` is the one launched.
- `D * HxW = 32 < kCUDABlockReduceNumThreads = 512`, so `num_threads = at::cuda::warp_size() = 32`
  (CUDA) and the `blockDim.x <= C10_WARP_SIZE` branch (WarpReduce) runs. The `else`
  (BlockReduce, 512 threads) branch is kept in the text verbatim; it is dead at this launch.
- `eps = 1e-5` (nn.GroupNorm default), `static_cast<float>(1e-5)`.
- `!USE_ROCM` everywhere (C10_WARP_SIZE = 32).

## Shapes

X = [2, 4, 4, 4]: N = 2, C = 4, H = W = 4, group G = 2, so D = 2, HxW = 16, `N_vec = 32 / 4 = 8`.
Grid `N * G = 4` blocks (several blocks), block 32 (one full warp). Lanes 0-7 each load one
float4 and do 4 Welford updates; lanes 8-31 keep the empty Welford state, so both roles of
`combine` (the `nf == 0` early returns and the real merge) are exercised in the shuffle tree.
Outputs ret0 = mean [2, 2], ret1 = rstd [2, 2] (the [N * G] buffers upstream, row-major).

The 512-thread BlockReduce path (the one diffusion U-Nets with large groups take) needs
`D * HxW >= 512`, i.e. X of at least 1024 floats; not chosen because it is not the smallest
shape, but it is the natural second configuration for this benchmark.

## Every change made while flattening (rule number in brackets)

kernel (group_norm_kernel.cu 45-98):
1. [1] Dropped `template <int VecSize, typename T, typename T_ACC>`; substituted `VecSize -> 4`,
   `T -> float`, `T_ACC -> float` everywhere (`static_cast<T_ACC>` -> `static_cast<float>`,
   `T_ACC rstd_val` -> `float rstd_val`, `j * VecSize + k` -> `j * 4 + k`, `N / VecSize` -> `N / 4`,
   `k < VecSize` -> `k < 4`).
2. [1] `using WelfordType = WelfordData<T_ACC, int64_t>` -> `= WelfordData` and
   `using WelfordOp = WelfordOps<T_ACC, T_ACC, int64_t, std::pair<T_ACC, T_ACC>>` -> `= WelfordOps`
   (the instantiated structs below); `memory::aligned_vector<T, VecSize>` -> `memory::aligned_vector`.
3. [1] `if constexpr (!std::is_same_v<T, T_ACC>) { mean_acc[i] = m1; rstd_acc[i] = rstd_val; }`
   resolved false for float and dropped.
4. [3] Scalar parameters `int64_t N` and `T eps` removed from the parameter list and declared at
   the top of the body: `const int64_t N = 32;` (D * HxW) and `const float eps = 1e-05f;`.
5. [3] Renamed parameters `mean -> ret0`, `rstd -> ret1` (spec outputs). `X` keeps its name.
   `mean_acc` and `rstd_acc` are kept as parameters (now unused); they get `// lemma: shape` lines.
   NOTE: for fp32 upstream passes the SAME pointers for `mean_acc`/`mean` and `rstd_acc`/`rstd`
   (`Tensor mean_acc = needMeanAcc ? at::empty(...) : mean;`); since the only use was dropped by (3),
   this aliasing is unobservable.
6. [4] Added `// lemma: shape` lines and `// lemma: launch RowwiseMomentsContiguousCUDAKernel grid 4 block 32`
   (grid `N * G`, block `num_threads`, no dynamic shared memory).
7. Header comments added (ours). The kernel stays inside `namespace at::native` as upstream.

helpers (rule 2, bodies verbatim, instantiated):
8. `WelfordData<scalar_t=float, index_t=int64_t>` -> `struct WelfordData` (template header dropped,
   types substituted).
9. `WelfordOps<float, float, int64_t, std::pair<float, float>>` -> `struct WelfordOps`
   (`scalar_t`/`acc_scalar_t` -> float, `index_t` -> int64_t, `res_t` -> `std::pair<float, float>`,
   `acc_t` alias kept); the `#if defined(__CUDACC__) || defined(__HIPCC__)` around `warp_shfl_down`
   resolved true. `project` calls `device_sqrt` only when `take_sqrt` (false here), kept verbatim.
10. `WARP_SHFL_DOWN<T>`: `#if !defined(USE_ROCM)` resolved; instantiated twice as overloads, for
    `float` (mean, m2, nf) and `int64_t` (n), the two types `warp_shfl_down` calls it with.
11. `device_sqrt<scalar_t>` instantiated for float (`!USE_ROCM` branch: `return std::sqrt(val);`
    returning double).
12. `cuda_utils::WarpReduce<T, ReduceOp>` and `cuda_utils::BlockReduce<T, ReduceOp, B = Block1D>`
    instantiated for `T = WelfordData`, `ReduceOp = WelfordOps`, `B = Block1D` (`B::Tid()` ->
    `Block1D::Tid()`, `B::Warps()` -> `Block1D::Warps()`). `Block1D` copied verbatim.
13. `memory::aligned_vector<scalar_t, vec_size>` -> `struct alignas(sizeof(float) * 4) aligned_vector`.
14. `c10::cuda::compat::rsqrt(float)` and the `__MATH_FUNCTIONS_DECL__` macro (`__CUDACC__`,
    not `__CUDACC_RTC__` branch) copied.
15. Macros `C10_HOST_DEVICE`, `C10_DEVICE`, `C10_WARP_SIZE`, `C10_WARP_SIZE_LOWER_BOUND`,
    `C10_WARP_SIZE_UPPER_BOUND` copied for `__CUDACC__` and `!USE_ROCM`.
16. `#include <cmath> <cstdint> <type_traits> <utility>` for `std::sqrt`, `int64_t`, `std::pair`
    (standard headers that the upstream includes pull in).
17. [5] Host code, other kernels, and the `USE_ROCM` branches of the helpers removed.

Nothing in the arithmetic, loops, indexing, synchronization, reduction order, vector widths
or types was changed. Upstream comments are kept verbatim (including the one with an
apostrophe, which is the first thing the reader refuses).

## Spec

`spec.py` is written from `torch/_decomp/decompositions.py::native_group_norm`
(`var_mean(input.view(N, group, -1), dim=2, correction=0)`, `rstd = rsqrt(var + eps)`), with
rsqrt written `1 / sqrt`. It returns (mean, rstd) = ret0, ret1, each [N, G]. The kernel uses
Welford's online algorithm with a pairwise (Chan et al.) merge through a shuffle-down tree; over
the reals this equals the two-pass mean and biased variance of the spec. I checked the port
numerically with a NumPy simulation of the flattened kernel (per-lane Welford, shuffle-down
tree with `combine`, lane 0's `project`) against the spec on random X: max abs difference
1.1e-16 (mean) and 8.9e-16 (rstd) in float64. Lemma itself could not lift the kernel.

## Spec gaps

- None for the statistics (mean, biased variance, 1/sqrt). `rsqrt` is absent from Lemma and is
  written `1 / sqrt(...)`; over the reals that is the same function.
- The Welford formulation relies on `nf == 0` tests and division by running counts; over the
  reals these are exact, so no spec gap, but the proof needs the Welford/Chan merge identity.

## Baseline verdict

`python benchmarks/production/run.py torch-groupnorm -v --timeout 300`:
**refused, stage front-end, 0.2 s**:

    candidate rejected by the front-end: no character literals

(the lexical screen `clang.screen` refuses any `'` in the text, even inside a comment; here the
upstream comment "HIP's clang rejects it placed between __shared__ and the type").

## Blockers (whole kernel, not just the first failure)

Found by reading the kernel and by probing a scratch copy (never this file) with each
refusal patched in turn: no apostrophe -> `#include` -> `__shfl_down_sync` reserved ->
`std` undeclared -> `namespace` at top level -> `typedef` at top level.

1. Lexical screen: `'` inside a comment refused as a character literal (front-end; comments
   should be stripped before this check).
2. Preprocessor: `#include <cmath>/<cstdint>/<type_traits>/<utility>` refused (only
   `cuda_fp16.h`/`cuda_bf16.h`); `#define C10_HOST_DEVICE __host__ __device__` uses `__host__`;
   `#define __MATH_FUNCTIONS_DECL__` redefines a reserved name.
3. Reserved names: `__restrict__`, `__inline__`, `__host__`, `__shfl_down_sync`, `warpSize`,
   `::rsqrtf` not in the reader's vocabulary.
4. C++ structure: namespaces (`at::native`, `cuda_utils`, `memory`, `c10::cuda::compat`) and
   qualified names, structs with constructors and member functions (`WelfordData`, `WelfordOps`,
   `Block1D` static members), `using` aliases, aggregate/brace-init returns (`return {...};`),
   brace-initialised struct locals (`WelfordOp welford_op = {0, false}`), `std::pair` and a
   structured binding (`auto [m2, m1] = welford_op.project(val);`), `auto` locals, `int64_t`
   locals and loop counters, `bool` members, early `return` in `combine`, default arguments.
5. Vector load: `reinterpret_cast<const LoadT*>(X + i * N)` with a 16-byte `aligned_vector`
   struct and `values.val[k]` (the reader only knows `*(const float4*)(p + i)`).
6. Warp shuffles: `__shfl_down_sync(0xffffffff, v, offset, 32)` on four fields (three float, one
   int64) in a butterfly loop `for (offset = 16; offset > 0; offset >>= 1)` (WarpReduce). The
   lifter would need the shuffle semantics (lane + offset, out-of-range lanes read their own value)
   and to see that only lane 0's result is stored.
7. Block reduction (dead branch here, live for D*HxW >= 512): `alignas(WelfordType) __shared__
   char val_shared[...]` reinterpreted as `WelfordType*` (byte-typed shared memory holding structs),
   `__syncthreads()` inside a device function called under a branch, `shared[lid]` read under a
   `tid < Warps()` ternary choosing a struct, second WarpReduce under `if (wid == 0)`.
8. Branch on `blockDim.x <= C10_WARP_SIZE` (uniform, constant at launch: should be "simply taken").
9. Welford arithmetic: per-thread online updates `mean += (x - mean) / n`, `m2 += delta * (x - new_mean)`
   with a running integer count converted to float, and Chan's merge
   `m2a + m2b + delta^2 * na * nb / (na + nb)` with `nf == 0` short-circuits on float counts. Even
   once read, the prover must know that this recurrence and tree merge equal the two-pass
   `sum(x)/n` and `sum((x - mean)^2)/n` of the spec (a non-trivial algebraic identity over reals,
   with divisions by counts that are known non-zero only from the control structure).
10. `rsqrt` via `::rsqrtf` (Lemma has `sqrtf` and division but no rsqrt primitive; fine over
    reals if read as `1 / sqrt`).
11. Data-dependent-looking control: `combine`'s `if (a.nf == 0) return b;` tests a float value
    (which is in fact a per-lane constant count, but the reader sees a float comparison).
12. Strided loop `for (int64_t j = threadIdx.x; j < N_vec; j += blockDim.x)` that accumulates
    into a struct by function return (not `s += e`), with an unrolled inner `#pragma unroll` loop.
13. Out of scope of this file: Y is produced by `ComputeFusedParamsCUDAKernel` plus a TensorIterator
    `gpu_kernel` (code generation / not a plain file); the full forward is not represented.

## NVRTC

`python benchmarks/production/nvrtc_check.py --all` says ok for this port (dialect `c++17`, `"std": "c++17"` in
`meta.json`). Before this change NVRTC rejected the text with `kernel.cu(27): catastrophic error: cannot open
source file "cmath"`. Scaffolding changes, nothing else:

- `#include <cmath>`, `<cstdint>`, `<type_traits>`, `<utility>` removed (host headers). Added
  `typedef long long int64_t;` and `#include <cuda/std/cmath>` (`std::sqrt` in `device_sqrt`) and
  `#include <cuda/std/utility>` (`std::pair`), with `namespace std { using namespace ::cuda::std; }`.
  `<type_traits>` was not used by any line of the file and is not replaced.
- `meta.json`: `"std": "c++17"`. Upstream needs C++17 in two places the port keeps verbatim: the nested
  namespace definitions `namespace c10::cuda::compat {` and `namespace at::native {`, and the structured binding
  `auto [m2, m1] = welford_op.project(val);` in the kernel body (line 240; under c++14 NVRTC says `expected an
  identifier`). The body statement is not edited, so the dialect is c++17. (libcu++ also warns that it wants at
  least C++17.)
- Not changed: `__shfl_down_sync` (NVRTC's own overloads for float and long long), `rsqrtf`, `warpSize`,
  `__forceinline__`, `__host__ __device__`, all accepted as written.
