# q10_llamacpp_dequant_quantize_q8_1

## Provenance

- Kernel: llama.cpp `ggml/src/ggml-cuda/quantize.cu` @ 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12, pinned range
  lines 104-153 (`template <typename src_t> __launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1) static __global__ void
  quantize_q8_1`). The README entry is named "dequant_quantize_q8_1"; the pinned range contains only the q8_1
  quantizer (no dequantize kernel), so that is what is ported.
- Host path: `quantize_row_q8_1_cuda(const void *, ggml_type, ...)` (quantize.cu 667-673) ->
  `quantize_launch_typed` (640-649: F32 -> `const float *`) -> `quantize_row_q8_1_cuda<float>` (651-665: asserts
  `ne0 % QK8_1 == 0`, `ne2_fastdiv = init_fastdiv_values(ne2)`, grid `((ne0 + 255) / 256, ne1, ne2*ne3)`, block
  `(256, 1, 1)`, 0 bytes of dynamic shared memory). Caller used for the shapes: `ggml_cuda_mul_mat_vec_q`
  (mmvq.cu 1673-1680): `quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1, ne10, s11, s12, s13,
  ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING = 512), ne11, ne12, ne13)`.
- Helpers inlined (same commit): `common.cuh` `WARP_SIZE` (46), `GGML_CUDA_FULL_THREAD_MASK` (130),
  `ggml_cuda_pdl_sync` (146-150), `ggml_cuda_pdl_lc` (152-156), `GGML_CUDA_RESTRICT` (158-163),
  `ggml_cuda_get_physical_warp_size` (427-433), `ggml_cuda_shfl_xor` (458-461), `warp_reduce_sum_impl` (527-565),
  `warp_reduce_sum(int)` (567-574), `warp_reduce_max(float)` (629-636), `fastdiv` (1132-1139); `quantize.cuh`
  `CUDA_QUANTIZE_BLOCK_SIZE` (8); `convert.cuh` `ggml_cuda_cast` (40-43, the `is_same_v<dst_t, src_t>` branch);
  `ggml-common.h` CUDA branch `ggml_half`, `ggml_half2`, `GGML_COMMON_AGGR_U/S`, `GGML_EXTENSION`, `QK8_1`,
  `block_q8_1` (257-269); `vendors/cuda.h` `ggml_cuda_thread_mask_t`.
- Reference semantics for the spec: `ggml-quants.c` `quantize_row_q8_1_ref` (amax, `d = amax / 127`,
  `id = d ? 1/d : 0`, `qs = roundf(x * id)`, `s = d * sum(qs)`).
- Raw upstream copies: scratchpad `upstream/q10_llamacpp_dequant_quantize_q8_1/` (quantize.cu, quantize.cuh,
  common.cuh, convert.cuh, ggml-common.h); mmvq.cu from `upstream/q09_llamacpp_mmvq/`. Not in the repo.
- License: MIT.

## Instantiation

`quantize_q8_1<src_t = float>` (fp32 src1; the other real instantiation is `nv_bfloat16`), on an NVIDIA Ampere
GPU, sm_86 (`__CUDA_ARCH__ = 860`), same target as q09: `GGML_CUDA_USE_PDL` acts only at `>= HOPPER`, so
`ggml_cuda_pdl_lc()` / `ggml_cuda_pdl_sync()` are empty and `GGML_CUDA_RESTRICT` is `__restrict__`;
`warp_reduce_sum<int>` takes the `__reduce_add_sync` branch (`__CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE`, not HIP/MUSA).
`warp_reduce_max<QK8_1>` is the 5-step `__shfl_xor_sync` butterfly with `fmaxf`.

What the kernel computes: one thread per value, one warp per q8_1 block of 32. Thread `i0` loads `x[i0]`, the warp
max of `|x|` gives `amax`, `d = amax / 127`, `q = amax == 0 ? 0 : roundf(xi / d)` (int8), the warp sum of `q`,
then each lane stores `qs[iqs] = q` and lane 0 stores `ds = make_half2(d, d * sum)`.

## Shapes

`ne10 = ne00 = 512`, `ne10_padded = ne0 = 512` (smallest multiple of MATRIX_ROW_PADDING; the mmvq caller always
pads to 512, so upstream always launches >= 2 blocks), `ne11 = ne1 = 1`, `ne12 = ne13 = 1`, `s01 = s02 = s03 = 512`
(contiguous), `ne2 = init_fastdiv_values(1) = make_uint3(mp = 1, L = 0, d = 1)`. Grid `(2, 1, 1)`, block `(256,1,1)`:
all 512 threads active, 16 warps = 16 q8_1 blocks, 8 per CUDA block. Spec input `x_ptr [1, 512]`; outputs
`ret0 [16]` (d), `ret1 [16]` (s = ds.y), `ret2 [16, 32]` (qs). `ne00 = ne0` was chosen over a padded row
(`ne10 < 512`) because the padding lanes make whole all-zero blocks (`amax = 0`), which the spec cannot express
(division by zero, see spec gaps). Not exercised: the `i0 >= ne00` zero padding, `i0 >= ne0` early return,
`blockIdx.y/z > 0` (ne1, ne2, ne3 > 1).

## Changes made while flattening (check against upstream)

1. Template instantiated: `template <typename src_t>` dropped, `src_t` -> `float` in the parameter `x_ptr` and the
   local `x`.
2. Kernel parameters: `x_ptr` keeps its name (it is the spec input name; renaming to `x` would clash with the
   local `x`), `vy_ptr` keeps its name (a byte blob of `block_q8_1` holding the three spec outputs; no single spec
   buffer to name it after). Removed from the parameter list and declared as const locals at the top of the body
   with the host values (rule 3): `ne00 = 512`, `s01 = s02 = s03 = 512`, `ne0 = 512`, `ne1 = 1`,
   `ne2 = make_uint3(1, 0, 1)`.
3. Helpers inlined with the configuration's `#if` resolved (CUDA, not HIP/MUSA, sm_86): `ggml_cuda_pdl_sync`,
   `ggml_cuda_pdl_lc` -> empty bodies; `GGML_CUDA_RESTRICT` -> `__restrict__` (the `# define` line kept);
   `ggml_cuda_get_physical_warp_size` -> `return 32;`; `warp_reduce_sum_impl` -> the non-HIP block (kept in its
   braces; copied although the int overload does not call it on sm_86, harmless); `warp_reduce_sum(int)` ->
   `return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);`; `ggml_cuda_cast` -> the `is_same_v<dst_t, src_t>`
   branch (`return x;`, kept in braces, template kept so the call `ggml_cuda_cast<float>(...)` stays verbatim).
   Templates `ggml_cuda_shfl_xor`, `warp_reduce_sum_impl`, `warp_reduce_sum`, `warp_reduce_max`, `ggml_cuda_cast`
   kept as templates so call sites stay verbatim (precedent q07/q09). Only the overloads called are copied.
4. Minimal declarations added (not upstream code; each a blocker): `#define __host__`, `#define __launch_bounds__(...)`,
   `struct __half2` / `typedef half2`, `make_uint3`, `__umulhi`, `__shfl_xor_sync` (float), `__reduce_add_sync`,
   `make_half2`. `#include <cuda_fp16.h>`, `#include <cstdint>` as upstream's headers have them.
5. `// lemma: launch quantize_q8_1 grid 2 block 256`. The upstream launch is 3-D `(2,1,1) x (256,1,1)`; the
   kernel reads `blockIdx.y`, `blockIdx.z` (always 0 here).
6. Removed host code (launchers, `GGML_ASSERT`), the other kernels of quantize.cu, the HIP/MUSA/bf16/Blackwell
   branches of the helpers. Nothing else: the kernel body (comments, references `const int64_t & i00 = i0`,
   fastdiv, the `i0 < ne00` ternary, `roundf`, the int8 narrowing, the early returns, `make_half2`) is as upstream.

## Spec (spec.py)

`x = x_ptr` viewed as `[16, 32]`; `ret0 = d = max_j |x[b, j]| / 127`; `ret2 = x / d` (before rounding);
`ret1 = d * sum_j ret2[b, j]`.

Numerical check (scratch `q10probe/num.py`, outside the repo; the front end refuses the kernel so the lifted
candidate cannot be evaluated): a numpy emulation of the kernel as written (warp max, `amax / 127.0f`, `roundf`,
`d * sum`) against the spec evaluated by Lemma on 3 random draws of x ~ 3 N(0,1): `d` agrees exactly (<= 4e-9);
the spec's `ret2` agrees with `xi / d` before rounding to fp32 accuracy (<= 1.5e-5 on values up to 127); the
kernel's rounded q differs from it by < 0.5 and its `s` from the spec's by up to ~3 d (accumulated rounding), as
expected from the rounding gap.

Spec gaps:
- Rounding: no `roundf` (round half away from zero) and no int8 output type in Lemma, so `qs` is specified as the
  real `x / d`, and `s = d * sum(qs)` uses the unrounded values. Also the fp16 rounding of `d` and `d * sum` on the
  store into `half2 ds` is not modelled (Lemma reads half as reals).
- Saturation/narrowing: `const int8_t q = ... roundf(...)` (float -> int8 conversion; never out of range since
  `|x / d| <= 127`), `(int) q`: Lemma has no float->int conversion.
- `amax == 0.0f ? 0 : ...`: no select on a real comparison; an all-zero block divides by zero in the spec where
  the kernel gives qs = 0, ds = (0, 0). Avoided by the shapes (random inputs), not expressed.
- No abs and no max reduction on the surface: `|x| = relu(x) + relu(-x)`, block max via `core.Max`.
- No struct / mixed-type output buffers: the `block_q8_1` blob (`half2 ds` at bytes 0-3, `int8 qs[32]` at 4-35, 36
  bytes per block) is three spec outputs; the correspondence is outside what Lemma can state.

## Baseline verdict

`python benchmarks/production/run.py q10_llamacpp_dequant_quantize_q8_1 -v --timeout 300`:
**refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: the only preprocessor directive is an object-like `#define NAME value``.

## Blockers (whole kernel)

Found by reading the kernel and probing scratch copies (outside the repo, `q10probe/`): after expanding the
macros by hand: `the name '__half2' is reserved`; after renaming reserved names: `clang: unknown type name
'uint32_t'` (no `<cstdint>`), and then, as in q09, top-level typedefs/structs/templates.

1. Preprocessor (first failure): function-like `__launch_bounds__(...)`, `#include <cstdint>`, `#pragma unroll`,
   `# define GGML_CUDA_RESTRICT __restrict__`, `#define GGML_COMMON_AGGR_U` (empty), `#define GGML_EXTENSION __extension__`.
2. Top-level declarations other than functions: typedefs (`ggml_cuda_thread_mask_t`, `ggml_half`, `ggml_half2`,
   `block_q8_1`), a struct with an `__extension__` anonymous union of a named struct and a `half2`, a constexpr
   global (`GGML_CUDA_FULL_THREAD_MASK`), templates (`ggml_cuda_shfl_xor`, `warp_reduce_sum_impl`,
   `warp_reduce_sum`, `warp_reduce_max`, `ggml_cuda_cast`) with default template/function arguments, a
   `static constexpr __device__` function, `static __global__` kernel, `__launch_bounds__`.
3. Reserved names / intrinsics outside the reader's vocabulary: `__restrict__` on locals, `__extension__`,
   `__half2`, `__host__`, `__umulhi`, `__shfl_xor_sync`, `__reduce_add_sync`, `make_half2`, `make_uint3`; `uint32_t`
   / `int8_t` without `<cstdint>`.
4. Warp shuffle reduction: `warp_reduce_max<QK8_1>` = `for (offset = 16; offset > 0; offset >>= 1) x = fmaxf(x,
   __shfl_xor_sync(0xffffffff, x, offset, 32))` -- the reader must model the butterfly as a max over the 32 lanes
   of the warp, and the prover must equate it with `max[j:32] |x[b, j]|` (max is associative/commutative; needs
   lane = i0 % 32 and warp = q8_1 block).
5. Warp integer sum intrinsic: `warp_reduce_sum<QK8_1, true>((int) q)` -> `__reduce_add_sync(mask, x)` (sm_80+
   redux.sync): the reader needs it as a sum over the warp of an int value.
6. Rounding / narrowing: `roundf(xi / d)`, the implicit float -> `int8_t` conversion, `(int) q`, int -> float in
   `d * sum`, fp16 rounding in `make_half2(d, d * sum)`. Lemma has no rounding/int semantics (spec gap): even with
   the reader fixed the claim cannot be proved against the unrounded spec; Lemma needs a `round` primitive (and
   int8 / fp16 output types) on both sides.
7. Data-dependent select on reals: `amax == 0.0f ? 0 : roundf(...)` (float equality), and `i0 < ne00 ? ... : 0.0f`
   (index condition, always true here).
8. Type-punned struct output buffer: `void * vy_ptr` cast to `block_q8_1 *`, stores to `y[ib].qs[iqs]` (int8 field
   at byte offset 4 + iqs) and `y[ib].ds` (half2 at byte 0); the three spec outputs live inside one byte blob.
   Lemma would need byte-addressed buffers with typed views and a layout statement tying them to spec tensors.
9. Divergent early returns after a warp collective: lanes with `iqs > 0` return after the shuffle/reduce and only
   lane 0 writes `ds`; the `i0 >= ne0` return before the collectives (dead here, but present).
10. fastdiv on a `uint3`: `i3 = fastdiv(blockIdx.z, ne2)` = `(__umulhi(n, mp) + n) >> L`, then
    `i2 = blockIdx.z - i3*ne2.z`: 32-bit unsigned high multiply and shift (identity for divisor 1 with
    blockIdx.z = 0); `uint3` member access.
11. 3-D grid indices: `blockIdx.y`, `blockIdx.z` (the launch grammar is 1-D; 0 here), `int64_t` index arithmetic,
    reference locals `const int64_t & i00 = i0`.
12. Integer division/modulo for the block decomposition: `ib = i_cont / QK8_1`, `iqs = i_cont % QK8_1`.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/q10_llamacpp_dequant_quantize_q8_1/kernel.cu`: **ok**
with `--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(23): catastrophic error: cannot open source file "cstdint"`. Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header). Added `typedef signed char int8_t;`, `typedef unsigned int uint32_t;`,
  `typedef long long int64_t;`. `#include <cuda_fp16.h>` stays (the real header).
- The "minimal declarations for CUDA builtins / vector types" block deleted: the port had redefined `__host__` and
  `__launch_bounds__` as macros, defined its own `struct __half2 { half x, y; }` (cuda_fp16.h's real `__half2` is
  what `half2` is) and declared `make_uint3`, `__umulhi`, `__shfl_xor_sync(unsigned, float, int, int)`,
  `__reduce_add_sync` and `make_half2`, all of which NVRTC provides.
- `#define GGML_EXTENSION __extension__` changed to `#define GGML_EXTENSION` (empty), which is the `_MSC_VER` branch of
  ggml-common.h (lines 173-178): NVRTC does not know the GCC keyword `__extension__` (`this declaration has no
  storage class or type specifier` at the anonymous `GGML_EXTENSION union`). `__extension__` only silences
  pedantic warnings; it has no semantics.
