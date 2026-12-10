# q02_vllm_fp8_quant

## Provenance

- Kernel: vLLM `csrc/quantization/w8a8/fp8/common.cu` @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc.
  The pinned range (lines 57-259) holds `ScaledFp8QuantOp` and five kernels:
  `scaled_fp8_quant_kernel_strided_group_shape` (static), `absmax_reduction_flat`,
  `segmented_max_reduction_strided`, `scaled_fp8_quant_kernel_strided_dynamic` (these three make up
  the dynamic per-tensor op) and `dynamic_per_token_scaled_fp8_quant_kernel_strided`.
- Ported operation: **`dynamic_scaled_fp8_quant`** (host launcher, lines 417-479), i.e. per-tensor
  dynamic quantization, the default path of `vllm._custom_ops.scaled_fp8_quant(input)` (scale=None,
  use_per_token_if_dynamic=False). It is the one operation in the range that carries the README's
  atomics blocker as well as the block-max reduction. On its flat path (contiguous rows,
  hidden_size % 16 == 0, 64-B aligned input) the host:
  1. `cudaMemsetAsync(scale, 0, sizeof(float))`;
  2. launches `absmax_reduction_flat<scalar_t, fp8_t>` (lines 147-174) with
     `num_blocks = max(1, min(SMs * 8, ceil(num_vecs / 256)))`, block 256, no dynamic smem;
  3. launches `scaled_fp8_quant_kernel_strided_dynamic<scalar_t, fp8_t>` (lines 203-218), grid
     num_tokens, block 256.
  Both kernels are in kernel.cu, launched in that order. The memset is host code and has no
  counterpart in kernel.cu (see blockers).
  `segmented_max_reduction_strided` (non-flat path) cannot run at the chosen shapes and is not copied.
- Also used from common.cu: `kFp8QuantVecSize`, `kFp8QuantBlockSize` (lines 15-18), `warp_reduce_max`,
  `block_reduce_max` (lines 28-54), `ScaledFp8QuantOp` (lines 56-78).
- Helpers inlined (same commit):
  `csrc/quantization/w8a8/fp8/common.cuh`: `atomicMaxFloat` (48-56), `fp8_reciprocal_scale` (61-63),
  `scaled_fp8_conversion` (65-85), `scaled_fp8_conversion_vec` (87-112);
  `csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh`: `vec_conversion<c10::Float8_e4m3fn, float>` (30-41);
  `csrc/quantization/vectorization.cuh`: `vec_n_t` (13-16);
  `csrc/quantization/vectorization_utils.cuh`: `vectorize_with_alignment` 6-argument overload (19-105);
  `csrc/quantization/utils.cuh`: `quant_type_max_v` (value only, see change 6);
  `csrc/core/cuda_compat.h`: `WARP_SIZE` (32), `VLLM_SHFL_XOR_SYNC`, `VLLM_FP8_CVT_X2` (value only).
- Dispatch: `VLLM_STABLE_DISPATCH_FLOATING_TYPES` (float, half, bfloat16) x
  `VLLM_STABLE_DISPATCH_FP8_TYPES` (Float8_e4m3fn on CUDA).
- Reference semantics: `tests/kernels/quant_utils.py` `ref_dynamic_per_tensor_fp8_quant`.
- Raw upstream copies: scratchpad `upstream/q02_vllm_fp8_quant/` (not in the repo).
- License: Apache-2.0.

## Instantiation

`scalar_t = float` (fp32 input, preferred), `fp8_type = c10::Float8_e4m3fn` (the only CUDA FP8 type
dispatched). CUDA path (`USE_ROCM` undefined, `ENABLE_FP8` defined). Target sm_90 (Hopper, the
common FP8 deployment): `__CUDA_ARCH__ >= 800` selects the `__nv_cvt_float_to_fp8(a, __NV_SATFINITE,
fp8_type)` branch of `vec_conversion`, and `__CUDA_ARCH__ < 1000` makes `VLLM_FP8_CVT_X2 == 0`, so
`scaled_fp8_conversion_vec` is the plain loop of 16 `scaled_fp8_conversion` calls (on sm_100 the
x2 `__nv_cvt_float2_to_fp8x2` loop would be used instead). `ScaledFp8QuantOp<..., true>` (inverted
scale) is the one the per-tensor dynamic kernel uses.

## Shapes

input [2, 32] fp32 contiguous, ret0 (fp8 output) [2, 32], ret1 (scale) [1].
- Flat path preconditions: in_row_stride == hidden_size, 32 % 16 == 0, input 64-B aligned (torch
  allocations are). num_vecs = 64 / 16 = 4, num_blocks = max(1, min(SMs*8, ceil(4/256))) = 1:
  `// lemma: launch absmax_reduction_flat grid 1 block 256`. Upstream uses one block for any
  tensor of at most 4096 elements, so more blocks would need >= 4097 elements; at this size four
  lanes of warp 0 carry data and the other 252 lanes and 7 warps contribute their initial 0 to the
  shuffle and shared-memory exchange.
- Quant kernel: grid num_tokens = 2 (two blocks), block 256; row offsets 128 B (input, multiple of
  WIDTH = 64 B) and 32 B (fp8 output, multiple of OUT_WIDTH = 16 B), so every row takes the aligned
  vector fast path with two 16-wide vectors (lanes 0 and 1).
  `// lemma: launch scaled_fp8_quant_kernel_strided_dynamic grid 2 block 256`.
Same token/hidden shape as q01_vllm_int8_quant.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `scalar_t` -> `float`, `fp8_type` -> `c10::Float8_e4m3fn`,
   `is_scale_inverted` -> `true`, `N` -> 16; `template <...>` headers dropped; `namespace vllm {}`,
   the anonymous namespace and `namespace fp8 {}` dropped (everything at top level).
   `fp8_quant_vec_t<T>` alias resolved to the vec structs of 2.
2. `vec_n_t<float, 16>` -> `struct __align__(16 * sizeof(float)) vec_n_t_float_16 { float val[16]; }`;
   `vec_n_t<c10::Float8_e4m3fn, 16>` -> `struct __align__(16 * sizeof(c10::Float8_e4m3fn))
   vec_n_t_Float8_e4m3fn_16 { c10::Float8_e4m3fn val[16]; }`.
3. `ScaledFp8QuantOp<float, c10::Float8_e4m3fn, true>` -> `struct ScaledFp8QuantOp_float_Float8_e4m3fn_true`;
   inside, `scaled_fp8_conversion<is_scale_inverted, fp8_type>(...)` -> `scaled_fp8_conversion(...)`,
   `scaled_fp8_conversion_vec<is_scale_inverted, fp8_type, kFp8QuantVecSize>(...)` ->
   `scaled_fp8_conversion_vec(...)`, `fp8_quant_vec_t<...>` -> structs of 2. Bodies otherwise verbatim.
4. `scaled_fp8_conversion<true, c10::Float8_e4m3fn>`: `if constexpr (is_scale_inverted) { x = val * scale; }
   else { x = val / scale; }` resolved to the block `{ x = val * scale; }`; `#ifndef USE_ROCM` resolved
   to the CUDA branch; `fp8::vec_conversion<fp8_type, float>(r)` -> `vec_conversion_Float8_e4m3fn_float(r)`.
5. `scaled_fp8_conversion_vec<true, c10::Float8_e4m3fn, 16>`: `#if VLLM_FP8_CVT_X2` block (x2 cvt loop and
   its static_assert) dropped (VLLM_FP8_CVT_X2 == 0 on sm_90); `N` -> 16; the remaining
   `int i = 0; #pragma unroll for (; i < 16; ++i) dst[i] = scaled_fp8_conversion(val[i], scale);` verbatim.
6. `quant_type_max_v<c10::Float8_e4m3fn>` (= `std::numeric_limits<c10::Float8_e4m3fn>::max()`, the e4m3fn
   value 0x7E = 448, used as float) -> `448.0f`, in `scaled_fp8_conversion`
   (`fmaxf(-448.0f, fminf(x, 448.0f))`; upstream's unary minus on a Float8_e4m3fn is -448 exactly) and in
   `absmax_reduction_flat` (`block_max / 448.0f`).
7. `vec_conversion<c10::Float8_e4m3fn, float>` -> non-template `vec_conversion_Float8_e4m3fn_float`
   with the same signature (default `fp8_type = __NV_E4M3`); `#if __CUDA_ARCH__ < 800` resolved to the
   `#else` branch (`return c10::Float8_e4m3fn(__nv_cvt_float_to_fp8(a, __NV_SATFINITE, fp8_type),
   c10::Float8_e4m3fn::from_bits());`, verbatim).
8. `vectorize_with_alignment<16, float, c10::Float8_e4m3fn, VecOp, ScaOp>`, where the kernel passes the
   const lvalue `op` twice, so VecOp = ScaOp = `const ScaledFp8QuantOp<...>&` and `VecOp&&` / `ScaOp&&`
   collapse to `const ScaledFp8QuantOp<...>&`: written as a non-template function with those parameter
   types. `VEC_SIZE` -> 16, `InT` -> float, `OutT` -> c10::Float8_e4m3fn, `vec_n_t<...>` -> structs of 2.
   `static_assert(VEC_SIZE > 0 ...)` dropped (rule 5, compile-time check). Body otherwise verbatim,
   comments included (with `VEC_SIZE` left in the comments), both the aligned fast path and the
   prefix / scalar-only / vector / tail paths (selected at run time from pointer addresses, all kept).
   Placed after `ScaledFp8QuantOp` (it calls its operators, so the struct must be complete for a
   non-template). The 5-argument overload and DefaultVecOp are not used by these kernels and not copied.
9. `WARP_SIZE` -> `32` (CUDA branch of cuda_compat.h), `VLLM_SHFL_XOR_SYNC(v, offset)` ->
   `__shfl_xor_sync(uint32_t(-1), v, offset)` (macro body, CUDA branch).
10. Kernel call site `vectorize_with_alignment<kFp8QuantVecSize>(...)` -> `vectorize_with_alignment(...)`;
    `const ScaledFp8QuantOp<scalar_t, fp8_type, true> op{...}` -> `const ScaledFp8QuantOp_float_Float8_e4m3fn_true op{...}`.
11. Parameters renamed: `absmax_reduction_flat`: `scale` -> `ret1`;
    `scaled_fp8_quant_kernel_strided_dynamic`: `out` -> `ret0`, `scale` -> `ret1`; `input` kept.
    (ret0, ret1) = (output, scale), the order scaled_fp8_quant returns. Kernel names kept.
12. Scalar parameters removed and declared as const locals at the top of the body:
    `absmax_reduction_flat`: `const int64_t num_vecs = 4;`;
    `scaled_fp8_quant_kernel_strided_dynamic`: `const int hidden_size = 32; const int64_t in_row_stride = 32;
    const int64_t out_row_stride = 32;`.
13. Minimal external declarations added (not upstream code): from `cuda_fp8.h` (`__nv_fp8_storage_t`,
    `__nv_saturation_t`, `__nv_fp8_interpretation_t`, `__nv_cvt_float_to_fp8`, declaration only) and
    from PyTorch's `Float8_e4m3fn.h` (`c10::Float8_e4m3fn` with its `uint8_t x`, `from_bits_t`,
    `from_bits()` and the `(uint8_t, from_bits_t)` constructor, declarations only). Includes: upstream's
    torch / dispatch / utils headers dropped; `<cstdint>`, `<type_traits>`, `<utility>` kept as
    stand-ins for what upstream gets through its include chain.
14. Host code (`dynamic_scaled_fp8_quant`, `ptr_vec_aligned`, the memset, dispatch, checks) and the other
    kernels of the file dropped; `// lemma: shape` / `// lemma: launch` lines added.
No other change: `__launch_bounds__`, `__restrict__`, `#pragma unroll 4` / `#pragma unroll`, int64_t
grid-stride loop, `fabsf`/`fmaxf`/`fminf`, `__shared__ float warp_max[kFp8QuantBlockSize / 32]`, the
single `__syncthreads`, `atomicMaxFloat` (int/uint atomics on the float bits), `fp8_reciprocal_scale`'s
zero guard, uintptr_t alignment tests and reinterpret_casts are as upstream. The comment
`// 0 ≤ prefix < 16` keeps its non-ASCII character. clang 18 (`-x cuda --cuda-device-only
-nocudainc`, sm_90, with a scratch stub for CUDA builtins) parses kernel.cu with no error.

## Spec

`spec.py` follows `ref_dynamic_per_tensor_fp8_quant`: `scale = max |x| / 448` (shape [1]),
`out = clamp(x * (1 / scale), -448, 448)`. Spec gaps:
- **fp8 rounding / output type**: the reference ends with `.to(torch.float8_e4m3fn)` and the kernel
  with `__nv_cvt_float_to_fp8(r, __NV_SATFINITE, __NV_E4M3)` (round to nearest even onto the e4m3
  grid, saturating). Lemma has no fp8 type and no rounding, so ret0 is the real value before
  conversion. As written the spec is NOT equal to the kernel's stored bytes (they differ by up to half
  an e4m3 ulp, 6% relative); a proof needs a spec-side `round_e4m3` (or a claim up to that rounding)
  and a reader model of `__nv_cvt_float_to_fp8` + `c10::Float8_e4m3fn` storage.
- **abs / max-reduction / clamp** have no surface ops: `|x| = relu(x) + relu(-x)`, the whole-tensor max
  is a core `Max` over the flattened tensor with init `|x[0]|` (kernel starts from `0.0f`: equal, every
  term is >= 0), and `clamp(v, -448, 448) = max(-448, -max(-v, -448))` via one-element core `Max`
  reductions (as `F._maximum` does). In exact reals the clamp never fires (|x / scale| <= 448).
- **zero tensor**: kernel scale 0 -> `fp8_reciprocal_scale` gives 0 -> output 0; the reference gives
  1/0 = inf, NaN outputs; the spec divides by zero. Lemma has no real-valued select.
- `x * (1/scale)` (spec, reference) vs `x * fp8_reciprocal_scale(scale)` (kernel): equal reals for scale != 0.

Numeric check (scratch, random normal*3 [2, 32], Lemma's reference interpreter for the spec vs a numpy
emulation of the kernel): scale equal to 1e-9; spec `ret0` equals the kernel's pre-conversion value
`r` exactly; spec and kernel differ after the kernel's e4m3 conversion by up to 15.2 (5.6% relative),
and e4m3-rounding the spec's ret0 reproduces the kernel's fp8 output exactly. The reader did not get
far enough for a Lemma-interpreter check of a lifted candidate.

## Baseline verdict

`python benchmarks/production/run.py q02_vllm_fp8_quant -v --timeout 300`: **refused, 0.2 s, stage
front-end**: `candidate rejected by the front-end: non-ASCII character` (the `≤` in upstream's comment
in vectorize_with_alignment, kept verbatim).

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu):
`≤` -> `<=`: `the only preprocessor directive is an object-like #define NAME value` (includes, pragmas);
those removed: `the name '__nv_fp8_storage_t' is reserved`; `__nv_`/`__NV_`/`__align__`/`__restrict__`/
`__launch_bounds__`/`__inline__`/`__host__` removed: `the name '__int_as_float' is reserved`; bit-cast and
shuffle intrinsics renamed and declared: `only function definitions may appear at the top level, found
TypedefDecl` (then namespaces, structs, constexpr globals). Probing stopped there.

## Blockers (whole kernel)

1. Host-side initialization: the scale output is zeroed by `cudaMemsetAsync` before launch 1, and
   `absmax_reduction_flat` only combines into it. Lemma's launch form has no way to state that an
   output starts at 0 (no memset line); every output must be written whole by one store.
2. Atomics: `atomicMaxFloat(ret1, block_max / 448.0f)` = `atomicMax((int*)addr, __float_as_int(value))`
   for value >= 0 / `atomicMin((unsigned int*)addr, __float_as_uint(value))` otherwise: a float max
   implemented by integer atomics on reinterpreted bits (correct because IEEE ordering of non-negative
   floats matches their int ordering, and the initial value is +0). Needs a trusted atomic-max model
   and the bit-cast ordering lemma; with one block there is a single atomic, with more blocks an
   order-independent max over blocks.
3. Warp shuffles / block reduction: `warp_reduce_max` (`__shfl_xor_sync(uint32_t(-1), v, offset)` butterfly
   over offsets 16..1, `#pragma unroll`), then `block_reduce_max`: lane 0 of each warp stores to
   `__shared__ float warp_max[8]`, `__syncthreads()`, every thread folds `warp_max[0..num_warps)` with
   `num_warps = blockDim.x / 32` (a loop bound from blockDim). Needs a shuffle model (xor butterfly =
   all-reduce max) and a max split `lane * 16 + i` across 256 lanes matched to the spec's `max[v1:64]`.
4. Grid-stride loop with int64 counter `for (int64_t v = blockIdx.x * blockDim.x + threadIdx.x; v < num_vecs;
   v += stride)` with `stride = gridDim.x * blockDim.x` that only accumulates (`thread_max = fmaxf(...)`),
   under `#pragma unroll 4`; most lanes run zero iterations.
5. fp8 conversion: `__nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3)` (CUDA toolkit intrinsic:
   round-to-nearest-even onto e4m3 with saturation to +-448) wrapped into `c10::Float8_e4m3fn(bits,
   from_bits())`, a PyTorch struct holding a `uint8_t`; output buffer of type `c10::Float8_e4m3fn*`.
   Needs an fp8 element type (8-bit storage, read as reals) and a rounding model; spec side lacks
   `round_e4m3` (rounding / saturation, narrow int).
6. Clamp `fmaxf(-448.0f, fminf(x, 448.0f))` (fmaxf/fminf are known; spec side uses Max reductions with a
   constant init) - prover must match `fminf` to `-max(-v, -448)`.
7. Data-dependent real select: `fp8_reciprocal_scale`: `scale == 0.0f ? 0.0f : 1.0f / scale`
   (equality of a real with 0; not one of the max/min/relu/step forms).
8. Second launch reads the first launch's output through `const float* ret1` as a scalar `*ret1` (an
   address read as a pointer dereference, not `p[i]`), then builds the functor `op{...}` by aggregate init.
9. Pointer-address control flow in `vectorize_with_alignment`: `reinterpret_cast<uintptr_t>(in)`,
   `addr & (WIDTH - 1)`, the fast-path test, prefix computation, `min`, early `return`s, four alternative
   loop nests; pointer parameters reassigned (`in += prefix_elems; out += ...; len -= ...`). Needs
   buffers known to be aligned (and the row offsets) to pick the fast path.
10. User structs with `__align__`: 64-byte `vec_n_t_float_16` loads (`v_in[v]`, `vin_t src = v_in[i]`) and
    16-byte `vec_n_t_Float8_e4m3fn_16` stores (`v_out[i] = tmp`) through reinterpret_cast pointers; struct
    locals, member arrays `src.val[i]`, `dst.val`. Only float4 is known.
11. Functor struct `ScaledFp8QuantOp_float_Float8_e4m3fn_true` with a `float scale` member and two
    overloaded `operator()`s called as `vec_op(tmp, src)` / `scalar_op(out[i], in[i])` through const
    references; `fp8_type&` out-parameters; thread-local `float val[16]` filled in an unrolled loop and
    passed as a pointer to `scaled_fp8_conversion_vec`, which writes `dst[i]` through a pointer into the
    struct member array.
12. Top-level non-function declarations: typedefs/enums/namespaces/structs (stubs), `constexpr int`
    globals, function forward-declaration order; `using` aliases and `auto*` in bodies, `static_cast`,
    `__restrict__`, `__launch_bounds__`, `__inline__`, `__host__`, `__forceinline__`, default arguments,
    includes; reserved-name intrinsics `__int_as_float`, `__float_as_int`, `__uint_as_float`,
    `__float_as_uint`, `__shfl_xor_sync`, `__nv_cvt_float_to_fp8`; casts `(int*)`, `(unsigned int*)`,
    `uint32_t(-1)`.
13. int64_t index arithmetic (`token_idx * in_row_stride`, grid-stride counter), `uintptr_t`.
14. Block-stride loops `for (int i = tid; i < num_vec; i += stride)` with `stride = blockDim.x` and runtime
    `num_vec` locals (fine once constants are propagated).
15. Prover/claim: ret1 is a max over 64 terms split as 16 per lane x 256 lanes (xor butterfly within a
    warp, sequential fold across 8 warps, then an atomic max with the memset 0); ret0 depends on ret1
    through `1.0f / scale` vs the spec's `recip(ret1[0])`, and the clamp of 6.
16. (added after review) The CUDA device `min(int, int)` overload in `vectorize_with_alignment`
    (`prefix_elems = min(prefix_elems, len);`): an integer min on data-dependent (address-derived) values.
17. (added after review) `vout_t tmp;` is an uninitialised struct local. It is filled only through the
    out-parameter call `vec_op(tmp, src)`, then copied whole to global memory with `v_out[i] = tmp`. The
    reader has to track per-member definedness through a by-reference call and a whole-struct store.

## Review follow-up
The adversarial review had no must_fix items: the kernel was judged faithful, and the shapes and launches
valid. Its `spec_correct: false` refers only to the recorded fp8 rounding gap (the spec stops at the real
value before `.to(float8_e4m3fn)`), which Lemma cannot express today. So spec.py and kernel.cu are
unchanged. The two blockers it found that were implied but not named are added above as 16 and 17.
Soundness note for later verifier work: treating `c10::Float8_e4m3fn` / `__nv_cvt_float_to_fp8` as the
identity would wrongly prove ret0 equal to this spec. The claim needs a round-to-e4m3 (SATFINITE) model.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/q02_vllm_fp8_quant/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(20): catastrophic error: cannot open source file "cstdint"`. This supersedes change 13 above (the
external declarations). Scaffolding changes, nothing else:

- `#include <cstdint>`, `<type_traits>`, `<utility>` removed (host headers; no `std::` name is used by any line).
  Added `typedef unsigned char uint8_t;`, `typedef unsigned int uint32_t;`, `typedef long long int64_t;`,
  `typedef unsigned long long uintptr_t;`.
- The redeclarations of `<cuda_fp8.h>` deleted (`__nv_fp8_storage_t`, `__nv_saturation_t`,
  `__nv_fp8_interpretation_t`, and the bodiless `__nv_cvt_float_to_fp8`, a call of nothing) and replaced by the real
  `#include <cuda_fp8.h>`, which is in the CUDA toolkit headers the gate uses.
- The stub `c10::Float8_e4m3fn` (its `from_bits()` and `(uint8_t, from_bits_t)` constructor declared with no bodies)
  replaced by the struct of PyTorch `torch/headeronly/util/Float8_e4m3fn.h` at 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962
  (the commit the other torch ports pin), lines 38-54, verbatim with `C10_HOST_DEVICE` written as `__host__ __device__`
  and the four members the kernel never uses (`Float8_e4m3fn(float)`, `operator float`, `isnan`, `isinf`) left out. The
  vLLM commit does not pin a PyTorch version; the struct has been stable for years and the kernel uses only
  `from_bits()`, the bits constructor and the (trivial) copy.
