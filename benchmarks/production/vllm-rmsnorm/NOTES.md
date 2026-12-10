# vllm-rmsnorm

## Provenance

- Kernel: vLLM `csrc/layernorm_kernels.cu` @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 14-101
  (`vllm::rms_norm_kernel<scalar_t, VEC_SIZE, NUM_DIMS, HasWeight>`).
- Host launcher: same file, lines 222-290 (`rms_norm(out, input, weight, epsilon)`): grid = num_tokens,
  `calculated_vec_size = gcd(16 / sizeof(scalar_t), hidden_size)`,
  `block = min(hidden_size / calculated_vec_size, max_block_size)` (max_block_size = 1024 for < 256
  tokens), no dynamic shared memory; dispatch through `VLLM_STABLE_DISPATCH_RANK234`,
  `VLLM_STABLE_DISPATCH_FLOATING_TYPES`, `VLLM_STABLE_DISPATCH_VEC_SIZE` (csrc/dispatch_utils.h).
- Helpers inlined (same commit): `vec_n_t` from `csrc/quantization/vectorization.cuh` (lines 13-16),
  `vectorize_read_with_alignment` (VecOp/ScaOp overload) from `csrc/quantization/vectorization_utils.cuh`
  (lines 129-182), `CubAddOp` from `csrc/cub_helpers.h` (CUB_VERSION >= 200800 branch).
- Reference semantics: `vllm/ir/ops/layernorm.py` `rms_norm` (native impl) at the same commit.
- License: Apache-2.0.

## Instantiation

`rms_norm_kernel<float, 4, 2, true>`: fp32 (dispatched by VLLM_STABLE_DISPATCH_FLOATING_TYPES), 2-D input
(`[num_tokens, hidden]`, the ordinary RMSNorm layer case), 1-D weight (RMSNorm.weight; `weight_stride = 0`),
VEC_SIZE = gcd(16 / 4, 8) = 4. epsilon = 1e-6 (RMSNorm default `eps=1e-6`).

## Shapes

input [2, 8], weight [8], out [2, 8]: num_tokens = 2 (two blocks), hidden_size = 8 (multiple of
VEC_SIZE = 4 so vec size 4 is chosen and the read is the aligned fast path; block = 8 / 4 = 2 threads,
so the CUB block reduction combines two lanes). Launch `grid 2 block 2`.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `scalar_t` -> `float`, `VEC_SIZE` -> `4`, `NUM_DIMS` -> 2, `HasWeight` -> true.
   `if constexpr (NUM_DIMS == 2)` kept its body (2 statements) and lost the `NUM_DIMS == 3/4` branches;
   the two `if constexpr (HasWeight)` resolved to their then-branches (`src2 = v_w[i];` and the weighted
   `dst.val[j] = static_cast<float>(x * s_variance * w);`), the `else` branch dropped.
   `template <...>` header dropped; `namespace vllm { }` dropped (the kernel and helpers are at top level),
   so `vllm::vectorize_read_with_alignment<VEC_SIZE>(...)` became `vectorize_read_with_alignment(...)`.
2. `vec_n_t<float, 4>` instantiated as `struct __align__(4 * sizeof(float)) vec_n_t_float_4 { float val[4]; }`
   and every `vec_n_t<scalar_t, VEC_SIZE>` replaced by `vec_n_t_float_4`.
3. `vectorize_read_with_alignment<VEC_SIZE=4, InT=float, VecOp, ScaOp>` inlined as a device function
   template over `VecOp, ScaOp` only (the kernel passes lambdas, whose types cannot be named), with
   `VEC_SIZE` -> 4, `InT` -> float (`sizeof(InT)` -> `sizeof(float)`, `vec_n_t<InT, VEC_SIZE>` ->
   `vec_n_t_float_4`). Its `static_assert(VEC_SIZE > 0 && ...)` dropped (rule 5, compile-time check).
   Body otherwise verbatim, both the aligned fast path and the prefix/vector/tail path (which path runs
   is decided at run time from the pointer address, so both are kept).
4. `CubAddOp` = `cuda::std::plus<>` (CUB_VERSION >= 200800 branch of cub_helpers.h; the CUDA 12.8+/13
   toolchains vLLM builds with). Minimal declarations added for `cuda::std::plus<void>` and
   `cub::BlockReduce<T, BLOCK_DIM_X>` (TempStorage, constructor, `Reduce(T, Op, int)`), no bodies:
   the CUB call stays a call.
5. `#include <cstdint>` kept as the only include (upstream gets `int64_t`/`uintptr_t` through its
   include chain); all other includes dropped (torch / dispatch / host headers).
6. Kernel renamed `rms_norm_kernel` -> `rms_norm` (spec function); parameter `out` -> `ret` (spec
   output); `input`, `weight` kept.
7. Scalar parameters removed and declared as const locals at the top of the body with the values the
   launcher passes at these shapes: `input_stride_d2 = 8`, `input_stride_d3 = 0`, `input_stride_d4 = 0`,
   `input_shape_d2 = 0`, `input_shape_d3 = 0` (int64_t), `weight_stride = 0` (int64_t), `epsilon = 1e-06f`
   (float; the host passes double 1e-6 converted to float), `num_tokens = 2`, `hidden_size = 8` (int).
8. `// lemma: shape` and `// lemma: launch rms_norm grid 2 block 2` lines added; host code dropped.
No other change: lambdas, `#pragma unroll`, block-stride loops, `reinterpret_cast` to vector structs,
`uintptr_t` alignment test, `min`, CUB BlockReduce, `rsqrtf`, `__shared__ float s_variance`,
`__syncthreads()`, int64_t token index are as upstream.

## Spec

`spec.py` follows vLLM's native `rms_norm`: `variance = mean(x^2, -1)`, `x * rsqrt(variance + eps)`,
times weight. Lemma has no `rsqrt`, so it is written `1.0 / sqrt(...)`. No other spec gap (fp32 casts
are identities). A numpy emulation of the flattened kernel (scratch only) agrees with the reference to
1.2e-7 on random inputs; the reader did not get far enough for an interpreter check.

## Baseline verdict

`python benchmarks/production/run.py vllm-rmsnorm -v --timeout 300`: **refused, 0.1 s, stage front-end**:
`candidate rejected by the front-end: the only preprocessor directive is an object-like #define NAME value`
(the `#include <cstdint>`). (Before that, an apostrophe in one of my own comments gave `no character
literals`; the comment was reworded.)

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu):
include replaced by typedefs -> `the name '__align__' is reserved`; `__align__` removed ->
`use of undeclared identifier 'min'`; `min` replaced -> `use of undeclared identifier 'rsqrtf'`;
`rsqrtf` replaced -> `only function definitions may appear at the top level, found TypedefDecl int64_t`.
Probing stopped there: every remaining construct below needs reader support for non-function top-level
declarations first.

## Blockers (whole kernel)

1. `cub::BlockReduce<float, 1024>(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x)` with
   `__shared__ typename BlockReduce::TempStorage reduceStore;`: library block reduction (warp shuffles +
   shared memory inside CUB). Needs: a trusted model of BlockReduce::Reduce as "thread 0 receives the sum
   of the first num_valid lanes values" (other lanes undefined), with the `num_valid = blockDim.x` argument.
2. Lambdas capturing a local by reference (`[&variance](const vec_n_t_float_4& vec) { ... variance += x * x; }`)
   passed to a device function template (`VecOp&&`, `ScaOp&&`) and called inside its loops; the
   accumulation into `variance` happens through the capture.
3. Data-dependent control flow on pointer addresses: `uintptr_t addr = reinterpret_cast<uintptr_t>(in);`,
   `(addr & (WIDTH - 1)) == 0`, `misalignment_offset = addr & (WIDTH - 1)`, prefix/tail paths and early
   `return` from the helper. Needs: buffers known 16-byte aligned plus row offsets (`blockIdx.x * 8` floats
   = 32 bytes) so the fast path is selected, i.e. pointer-to-integer casts and bitwise `&` on addresses.
4. User structs: `struct __align__(16) vec_n_t_float_4 { float val[4]; }`, struct locals (`dst`, `src1`,
   `src2`, `tmp`), member arrays `vec.val[i]`, struct copies `v_out[i] = dst`, `src1 = v_in[i]` (16-byte
   vector load/store through `reinterpret_cast<const vec_n_t_float_4*>(input_row)`). Only float4 is known.
5. Top-level non-function declarations: `namespace`, `using CubAddOp = ...`, struct/class templates,
   function templates, `typedef`/includes for `int64_t`/`uintptr_t`; `using` aliases inside function
   bodies (`using vin_t = ...`, `using BlockReduce = ...`), `auto*` locals, `static_cast<float>`.
6. `__align__`, `min` (int), `rsqrtf` not known CUDA words; `rsqrtf(v)` must be read as `1 / sqrt(v)`
   (claim side: spec has `recip(sqrt(...))`).
7. `__shared__ float s_variance` written by lane 0 only (`if (threadIdx.x == 0)`) and read by every lane
   after `__syncthreads()` (scalar shared broadcast); `variance` holds the reduced value only on lane 0.
8. Pointer arithmetic and reassignment of a parameter-derived pointer inside the helper (`in += prefix_elems;
   len -= prefix_elems;`), pointer locals assigned after declaration (`input_row = input + ...`), int64_t
   index arithmetic (`blockIdx.x * input_stride_d2`, `token_idx * hidden_size`).
9. Block-stride loops `for (int i = threadIdx.x; i < hidden_size / 4; i += blockDim.x)` and inside the
   helper `i < num_vec` with `num_vec` a runtime local; `#pragma unroll` loops over struct members.
10. Prover/claim: the per-thread partial sum of 4 consecutive squares, combined across 2 lanes by CUB, must
    be matched to the spec `sum[v2:8]` (split sum `lane * 4 + k`), and `variance / hidden_size` with the
    spec `* 0.125`.
In-place read-modify-write (README first pass) does not apply to this kernel (it belongs to
`fused_add_rms_norm_kernel`, not ported here; `rms_norm_kernel` writes a separate `out`).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/vllm-rmsnorm/kernel.cu` says ok (c++14).
Scaffolding changes only, no statement of the kernel or the inlined helpers touched:

- `#include <cstdint>` removed; `typedef long long int64_t;` and `typedef unsigned long long uintptr_t;` added.
- Port-written stubs of `cuda::std::plus` and `cub::BlockReduce` deleted; `#include <cuda/std/functional>`
  (as upstream cub_helpers.h does) and `#include <cub/block/block_reduce.cuh>` added, so the call is the real CUB one.
- `min`, `rsqrtf`, `__align__` come from NVRTC already; nothing declared for them.
