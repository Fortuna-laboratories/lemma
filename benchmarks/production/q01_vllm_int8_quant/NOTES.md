# q01_vllm_int8_quant

## Provenance

- Kernel: vLLM `csrc/quantization/w8a8/int8/scaled_quant.cu` @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc.
  The pinned range (lines 10-263) holds three conversion helpers and four kernels:
  `static_scaled_int8_quant_kernel`, `static_scaled_int8_azp_quant_kernel`,
  `dynamic_scaled_int8_quant_kernel` and `dynamic_scaled_int8_azp_quant_kernel` (+ `MinMax`).
  Ported: **`dynamic_scaled_int8_quant_kernel` (lines 142-178)** with its helper `float_to_int8_rn`
  (lines 10-37). This is the default path of `ops.scaled_int8_quant(x)` (scale=None, symmetric=True:
  dynamic per-token quantization), and the one that carries the README's block-reduction blocker.
  One host operation launches exactly one of the four kernels, so kernel.cu holds one.
- Host launcher: same file, lines 300-333 (`dynamic_scaled_int8_quant(out, input, scales, azp)`):
  `grid = num_tokens`, `block = min(hidden_size, 256)`, no dynamic shared memory; dispatch via
  `VLLM_STABLE_DISPATCH_FLOATING_TYPES` (float, half, bfloat16); azp absent ->
  `dynamic_scaled_int8_quant_kernel<scalar_t, float>`.
- Python entry: `vllm/_custom_ops.py` `scaled_int8_quant` (scales allocated as float32
  `[num_tokens, 1]`; returns `(output, input_scales, None)`).
- Helpers inlined (same commit): `vec_n_t` (`csrc/quantization/vectorization.cuh` lines 13-16),
  `DefaultVecOp`, `vectorize_with_alignment` (both overloads), `DefaultReadVecOp`,
  `vectorize_read_with_alignment` (both overloads) (`csrc/quantization/vectorization_utils.cuh`
  lines 6-195), `CubMaxOp` (`csrc/cub_helpers.h`, CUB_VERSION >= 200800 branch).
- Reference semantics: `tests/kernels/quant_utils.py` `ref_dynamic_per_token_quant` (int8 branch).
- Raw upstream copies: scratchpad `upstream/q01_vllm_int8_quant/` (not in the repo).
- License: Apache-2.0.

## Instantiation

`dynamic_scaled_int8_quant_kernel<float, float>`: fp32 input (dispatched by
VLLM_STABLE_DISPATCH_FLOATING_TYPES), fp32 scales (the launcher always passes `float`), int8 output.
CUDA path (`USE_ROCM` undefined): `float_to_int8_rn` is the `cvt.rni.sat.s8.f32` inline PTX.
`vectorize_*_with_alignment<16>`: VEC_SIZE = 16, InT = float, OutT = int8_t.

## Shapes

input [2, 32], ret0 (int8 output) [2, 32], ret1 (scales) [2, 1]. num_tokens = 2 (two blocks);
hidden_size = 32: a multiple of VEC_SIZE = 16, and row offsets 32*4 = 128 B (input, multiple of
WIDTH = 64 B) and 32 B (output, multiple of OUT_WIDTH = 16 B) keep every row on the aligned fast path
(given 256-B aligned allocations). Two 16-wide vectors per row, so two lanes do vector work in both
phases; block = min(32, 256) = 32 threads (one full warp), so the CUB reduction runs over 32 lanes,
30 of which contribute their initial 0. hidden_size = 16 would be smaller but leaves one working lane.
Launch `grid 2 block 32`.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `scalar_t` -> `float`, `scale_t` -> `float`; `template <...>` header
   dropped; `namespace vllm { }` dropped (kernel and helpers at top level).
2. `float_to_int8_rn`: `#ifdef USE_ROCM` resolved to the `#else` (CUDA) branch; the ROCm branch
   (nearbyint + clamp) dropped. The CUDA branch (`uint32_t dst; asm volatile("cvt.rni.sat.s8.f32 %0, %1;"
   : "=r"(dst) : "f"(x)); return reinterpret_cast<const int8_t&>(dst);`) verbatim.
   `float_to_int32_rn` and `int32_to_int8` (only used by the azp kernels) not copied.
3. `vec_n_t<float, 16>` -> `struct __align__(16 * sizeof(float)) vec_n_t_float_16 { float val[16]; }`,
   `vec_n_t<int8_t, 16>` -> `struct __align__(16 * sizeof(int8_t)) vec_n_t_int8_t_16 { int8_t val[16]; }`.
4. `DefaultVecOp<16, float, int8_t, ScaOp>` -> `template <typename ScaOp> struct DefaultVecOp_16_float_int8_t`,
   `DefaultReadVecOp<16, float, ScaOp>` -> `template <typename ScaOp> struct DefaultReadVecOp_16_float`
   (ScaOp is the kernel's lambda type, which cannot be named, so it stays a template parameter);
   `VEC_SIZE` -> 16, `vec_n_t<...>` -> the structs of 3. Bodies verbatim (`#pragma unroll` kept).
5. `vectorize_with_alignment<16, float, int8_t, VecOp, ScaOp>` and its ScaOp-only overload,
   `vectorize_read_with_alignment<16, float, VecOp, ScaOp>` and its ScaOp-only overload: template
   parameters reduced to `VecOp, ScaOp` (resp. `ScaOp`); `VEC_SIZE` -> 16, `InT` -> float,
   `OutT` -> int8_t (`sizeof(InT)` -> `sizeof(float)`, `sizeof(OutT)` -> `sizeof(int8_t)`,
   `(VEC_SIZE - 1)` -> `(16 - 1)`, `vec_n_t<InT, VEC_SIZE>` -> `vec_n_t_float_16`, etc.).
   `static_assert(VEC_SIZE > 0 && ...)` dropped (rule 5, compile-time check). Inside the overloads
   `vectorize_with_alignment<VEC_SIZE>(...)` -> `vectorize_with_alignment(...)` (same for the read
   version), since VEC_SIZE is no longer a template parameter. Bodies otherwise verbatim, including
   comments, both the aligned fast path and the prefix / scalar-only / vector / tail paths (selected at
   run time from pointer addresses, so all are kept).
6. Kernel call sites `vllm::...` / `vectorize_with_alignment<16>(...)` and
   `vectorize_read_with_alignment<16>(...)` -> called without `<16>` (see 5). Lambdas verbatim with
   `scalar_t` -> `float` (`[&] __device__(const float& src)`, `[=] __device__(int8_t& dst, const float& src)`).
7. `CubMaxOp` = `cuda::maximum<>` (CUB_VERSION >= 200800 branch of cub_helpers.h). Minimal declarations
   added for `cuda::maximum<void>` and `cub::BlockReduce<T, BLOCK_DIM_X>` (TempStorage, constructor,
   `Reduce(T, Op, int)`), no bodies: the CUB call stays a call. `TempStorage` is declared as an empty
   `struct TempStorage {};`: an opaque type, enough for clang to parse
   `__shared__ typename BlockReduce::TempStorage tmp;`. It invents no shared-memory layout. (Real CUB's
   TempStorage is opaque `Uninitialized<_TempStorage>` byte storage. An earlier draft invented a
   `T storage[BLOCK_DIM_X]` member, which was removed after review.) Any layout or semantics the verifier
   gives `tmp` must come from a trusted CUB model, not from this declaration.
   `cuda::maximum<void>` is declared only with an `operator()` signature and no body. Binding it to
   max semantics is a separate trusted-model item (blocker 3b).
8. Includes: upstream's (torch / dispatch / utils / cub_helpers) dropped; `<cstdint>`,
   `<type_traits>` (std::decay_t) and `<utility>` (std::forward) added, which upstream gets through its
   include chain.
9. Kernel renamed `dynamic_scaled_int8_quant_kernel` -> `dynamic_scaled_int8_quant` (spec function);
   parameters `output` -> `ret0`, `scale_out` -> `ret1` (spec outputs, in the order `(out, scales)`
   that `scaled_int8_quant` returns); `input` kept.
10. Scalar parameter `hidden_size` removed and declared `const int hidden_size = 32;` at the top of the body.
11. `// lemma: shape` and `// lemma: launch dynamic_scaled_int8_quant grid 2 block 32` lines added;
    host code, `STD_TORCH_CHECK`s and the other three kernels dropped.
No other change: `fabsf`, `fmaxf`, `thread_max = 0.f`, CUB `BlockReduce<float, 256>` with
`num_valid = blockDim.x`, `__shared__ float absmax` written by lane 0, `absmax / 127.f`, the
`(absmax == 0.f) ? 0.f : 127.f / absmax` guard, `__syncthreads()`, int64_t token index, uintptr_t
alignment tests, reinterpret_cast to vector structs, `min`, are as upstream.

## Spec

`spec.py` follows `ref_dynamic_per_token_quant` (int8): `scales = max_k |x[t, k]| / 127`
(shape [N, 1]), `out = x * (1 / scales)`. Spec gaps:
- **rounding / saturation / int8 output**: the reference does `.round().clamp(-128, 127).to(int8)`
  (the kernel: `cvt.rni.sat.s8.f32`, round-to-nearest-even with saturation, stored as int8). Lemma has
  no round, no clamp-to-integer-range, and no integer output type, so ret0 is specified as the real
  value before rounding. A proof against this spec would therefore need either a spec-side
  `round_sat_s8` operation, or a claim stated up to rounding; as written the spec is NOT equal to the
  kernel's output (they differ by up to 0.5 per element) — the kernel cannot be proved equal to it
  without a rounding primitive. (Saturation never fires in exact reals: |x * 127 / absmax| <= 127.)
- **abs**: no surface `abs`; written `relu(x) + relu(-x)`.
- **row max**: no surface max reduction; written as a core `Max` over the row with initial value
  `|x[t, 0]|` (as vllm-topk-softmax does). The kernel starts from `0.f`; equal since every term is >= 0.
- **zero row**: when absmax = 0 the kernel and the reference produce inv_s = 0 / out 0 (reference:
  1/0 = inf, 0*inf = nan, round(nan) ... implementation-defined); the spec divides by zero. Lemma has
  no guarded division / select on a real condition at the surface.
- The reference's `1 / scales` (= 1 / (absmax / 127)) vs the kernel's `127.f / absmax` are equal reals.

Numeric check (numpy emulation in scratch, random normal [2, 32]): scales identical, spec `out` differs
from the emulated kernel by at most 0.497 and `rint(spec out)` equals the kernel's int8 exactly. The
reader did not get far enough for a Lemma-interpreter check of the lifted candidate.

## Baseline verdict

`python benchmarks/production/run.py q01_vllm_int8_quant -v --timeout 300` (re-run after the review fix to TempStorage): **refused, 0.1 s, stage front-end**:
`candidate rejected by the front-end: non-ASCII character` (the `≤` in upstream's comment
`// 0 ≤ prefix < 16` inside vectorize_with_alignment, kept verbatim).

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu):
`≤` -> `<=` in the comment: `no string literals` (the inline PTX `asm volatile("cvt.rni.sat.s8.f32 ...")`);
asm replaced: `the only preprocessor directive is an object-like #define NAME value` (the includes);
includes removed: `the name '__align__' is reserved`; `__align__` removed: `the name '__restrict__' is
reserved`. Probing stopped there (the same front-end sequence as vllm-rmsnorm).

## Blockers (whole kernel)

1. Inline PTX `asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));` followed by
   `reinterpret_cast<const int8_t&>(dst)` (low byte of a uint32 reinterpreted as int8): needs a trusted
   model of `cvt.rni.sat.s8.f32` as round-to-nearest-even + saturate to [-128, 127], and of the
   byte reinterpretation.
2. Rounding / saturation / int8 output (claim and spec side): the output is an integer-valued
   function of reals; Lemma's real-arithmetic claim cannot state it and the spec side has no round.
3. `cub::BlockReduce<float, 256>(tmp).Reduce(thread_max, CubMaxOp{}, blockDim.x)` with
   `__shared__ typename BlockReduce::TempStorage tmp;` and `CubMaxOp = cuda::maximum<>`: library block
   max reduction (warp shuffles + shared memory inside CUB). Needs a trusted model "lane 0 receives the
   max of the first num_valid lanes' values"; BLOCK_DIM_X = 256 template constant while blockDim.x = 32.
   Future-shape caveat: at these shapes block = 32 (one warp), so CUB's cross-warp combine
   (BLOCK_DIM_X = 256 means up to 8 warps) never runs. A trusted BlockReduce model must also cover
   num_valid > 32 (multi-warp, e.g. hidden_size >= 64 gives block = min(hidden, 256) > 32). Otherwise a
   proof at the small shape says nothing about the multi-warp path.
3b. `cuda::maximum<>` (`CubMaxOp{}`): the libcu++ functor has only a minimal declaration here. The
   verifier must bind it to real max semantics (a trusted-model item separate from BlockReduce).
4. `__shared__ float absmax` written by lane 0 only, read by all lanes after `__syncthreads()`; the
   second output `ret1[blockIdx.x] = absmax / 127.f` stored by lane 0 only.
5. Data-dependent real select `(absmax == 0.f) ? 0.f : 127.f / absmax` (comparison of a real with 0).
6. Lambdas: `[&] __device__` capturing `thread_max` by reference (accumulated through the capture with
   `fmaxf`), `[=] __device__` capturing `inv_s` by value; passed by forwarding reference to function
   templates, wrapped into functor structs (`DefaultVecOp...{scalar_op}`, aggregate init), and called
   through `operator()` inside `#pragma unroll` loops over struct members; `std::decay_t`, `std::forward`.
7. Pointer-address control flow: `reinterpret_cast<uintptr_t>(in)`, `addr & (WIDTH - 1)`, the
   fast-path test, prefix computation and early `return`s; four alternative loop nests. Needs buffers
   known to be aligned (and the row offsets) to select the fast path.
8. User structs with `__align__`: 64-byte `vec_n_t_float_16` loads (`vin_t src = v_in[i]`) and 16-byte
   `vec_n_t_int8_t_16` stores (`v_out[i] = tmp`) through reinterpret_cast pointers; struct locals,
   member arrays `dst.val[i]`. Only float4 is known.
9. Narrow int: `int8_t` output buffer and `int8_t&` lambda parameter, `uint32_t` temporaries.
10. Top-level non-function declarations: namespaces, `using CubMaxOp`, struct (templates), function
    templates and overloads, includes; `using` aliases inside bodies, `auto*`, `static_cast<float>`,
    `__restrict__`, `__forceinline__`, `static inline` device function, `constexpr` locals.
11. `fabsf`, `fmaxf`, `min` (int) — `fmaxf` is known, `fabsf` must be read as abs (spec side has
    relu(x) + relu(-x)); max starting from `0.f` vs spec's init `|x[t,0]|` (equal for non-negative terms).
12. Pointer arithmetic / reassignment of parameters inside helpers (`in += prefix_elems; out += ...;
    len -= prefix_elems;`), int64_t `token_idx * hidden_size` row offsets.
13. Block-stride loops `for (int i = tid; i < num_vec; i += stride)` with runtime `num_vec` locals.
14. Prover/claim: the row max is a per-lane max of 16 consecutive |x| combined across lanes by CUB
    (max split, `lane * 16 + k`), to be matched with the spec's `max[v2:32]`; `127.f / absmax` vs spec
    `recip(absmax / 127)`.

## NVRTC

**needs-statement-change.** `python benchmarks/production/nvrtc_check.py benchmarks/production/q01_vllm_int8_quant/kernel.cu`
(c++14, no `"std"` key needed) is rejected with exactly two errors, both on upstream statements in the kernel body,
which this port does not edit:

- `row_in, hidden_size, tid, stride, [&] __device__(const float& src) {` (line 252, the absmax pass), and
- `[=] __device__(int8_t& dst, const float& src) {` (line 270, the quantize pass),

each `error: __host__ or __device__ annotation on lambda requires --extended-lambda nvcc flag`. vLLM builds with
nvcc `--extended-lambda`; NVRTC 12.9 has no such option here (`--extended-lambda` and `--expt-extended-lambda` are
both `unrecognized option`, checked), and Lemma's launcher does not pass one. Only dropping the `__device__`
annotation of the two lambdas (a lambda defined in a `__global__` function is then implicitly `__device__`, which
NVRTC accepts: a scratch copy with both annotations dropped compiles ok) would make NVRTC accept the text; that is a statement change, left as
upstream.

Scaffolding changes made (the only other errors NVRTC gave, all gone):

- `#include <cstdint>`, `<type_traits>`, `<utility>` removed (host headers). Added `typedef signed char int8_t;`,
  `typedef unsigned int uint32_t;`, `typedef long long int64_t;`, `typedef unsigned long long uintptr_t;`, and
  `#include <cuda/std/type_traits>`, `#include <cuda/std/utility>` with `namespace std { using namespace ::cuda::std; }`
  for `std::decay_t` and `std::forward`.
- The stubs `namespace cuda { template <class T = void> struct maximum; ... }` and `namespace cub { class BlockReduce ...
  }` (declarations with no bodies, a call of nothing) deleted and replaced by the real `#include <cuda/functional>`
  (`cuda::maximum<>`) and `#include <cub/block/block_reduce.cuh>`, the headers upstream reaches through
  `csrc/cub_helpers.h`.
- Audit check of the functor: vLLM `csrc/cub_helpers.h` @ 8fd55d77 defines `CubMaxOp = cuda::maximum<>` for
  `CUB_VERSION >= 200800` and `cub::Max` below that; the gate's `cub/version.cuh` says `CUB_VERSION 200802`, so the
  kernel's `cuda::maximum<>` is the entity upstream uses with this CCCL.
