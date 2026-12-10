# q09_llamacpp_mmvq

## Provenance

- Kernel: llama.cpp `ggml/src/ggml-cuda/mmvq.cu` @ 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12, pinned range
  lines 722-993 (`template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k, bool halve_iters>
  mul_mat_vec_q`). Also from mmvq.cu: `vec_dot_q_cuda_t` (line 35), `get_vec_dot_q_cuda` / `get_vdr_mmvq`
  (37-91, resolved), `enum mmvq_parameter_table_id` (93-104), `get_device_table_id` (106-126, resolved),
  `calc_nwarps` (494-645) and `calc_rows_per_block` (661-720) (resolved).
- Host path (for the launch and to know which instantiation is real): `ggml_cuda_mul_mat_vec_q`
  (1578-1709: quantizes src1 to q8_1 with `quantize_row_q8_1_cuda`, computes the strides) ->
  `mul_mat_vec_q_switch_type` (1426-1576) -> `mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>` (1235-1424,
  `case 1`, `should_use_small_k` false for K >= 2048, `should_halve_iters` false off GB10 ->
  `launch(false_type, false_type)`) -> `calc_launch_params` (1157-1167: grid `(nrows_x / rpb, nchannels_dst,
  nsamples)`, block `(warp_size, nwarps, 1)`) -> `mul_mat_vec_q_switch_fusion<Q4_K, 1, false, false>`
  (1169-1199: no fusion -> `mul_mat_vec_q<Q4_K, 1, false, false, false>`, 0 bytes of dynamic shared memory).
- Helpers inlined (same commit): `vecdotq.cuh` `vec_dot_q4_K_q8_1` (973-1021), `vec_dot_q4_K_q8_1_impl_vmmq`
  (508-531), `VDR_Q4_K_Q8_1_MMVQ` (505); `common.cuh` `ggml_cuda_dp4a` (840-879), `warp_reduce_sum(float)`
  (576-579), `warp_reduce_sum_impl` (527-565), `ggml_cuda_shfl_xor` (458-461), `ggml_cuda_get_physical_warp_size`
  (427-433), `ggml_cuda_pdl_sync` (146-150), `GGML_CUDA_RESTRICT` (158-163), `GGML_CUDA_FULL_THREAD_MASK` (130),
  `WARP_SIZE` (46), `fastdiv` / `fastmodulo` (1132-1144), `ggml_cuda_mm_fusion_args_device` (1583-1595);
  `vendors/cuda.h` `ggml_cuda_thread_mask_t` (11); `ggml-common.h` (CUDA branch) `ggml_half`, `ggml_half2`,
  `GGML_COMMON_AGGR_U/S`, `GGML_EXTENSION`, `QK_K`, `K_SCALE_SIZE`, `QK8_1`, `QR8_1`, `QI8_1`, `QR4_K`,
  `QI4_K`, `block_q8_1`, `block_q4_K`; `ggml/include/ggml.h` `enum ggml_glu_op` and `GGML_UNUSED_VARS`
  (`__CUDACC__` branch, `ggml_unused_vars_impl`).
- Reference semantics for the spec: `ggml-common.h` block layouts, `ggml-quants.c` `dequantize_row_q4_K` /
  `get_scale_min_k4` (Q4_K) and q8_1 `y = d * qs`.
- Raw upstream copies: scratchpad `upstream/q09_llamacpp_mmvq/` (mmvq.cu, mmvq.cuh, vecdotq.cuh, common.cuh,
  quantize.cu(h), ggml-common.h, ggml.h, vendors_cuda.h), not in the repo.
- License: MIT.

## Instantiation

`mul_mat_vec_q<type = GGML_TYPE_Q4_K, ncols_dst = 1, has_fusion = false, small_k = false, halve_iters = false>`:
the plain token-generation GEMV (GGML_OP_MUL_MAT, src0 Q4_K, src1 one fp32 column, `ids == nullptr`, no fusion),
on an NVIDIA Ampere GPU, sm_86 (`__CUDA_ARCH__ = 860`): `get_device_table_id()` = `MMVQ_PARAMETERS_GENERIC`, so
`nwarps = 4`, `rows_per_cuda_block = 1` (Q4_K is not in `mmvq_two_rows_ncols1`), `warp_size = 32`; `qk = 256`,
`qi = QI4_K = 32`, `vdr = 2`, `blocks_per_iter = 8`. `ggml_cuda_dp4a` takes the `__dp4a` branch
(`__CUDA_ARCH__ >= 610`); `GGML_CUDA_USE_PDL` is defined but only acts at `>= GGML_CUDA_CC_HOPPER`, so
`ggml_cuda_pdl_sync()` is empty and `GGML_CUDA_RESTRICT` is `__restrict__`; the GB10 prefetch block is not
compiled. Q4_K has no fp32 variant: the weights are 4-bit quants with 6-bit sub-block scales/mins and fp16
super-block scales; the activation is q8_1 (int8 quants, fp16 scale). Every floating value is fp32 or fp16
(read as reals).

What the kernel computes (per output row r): `sum over the 8 super-blocks and 16 threads per super-block` of
`d * sum_i d8_i * sc_i * dp4a(nibbles, q8) - dmin * sum_i d8_i * m_i * dp4a(0x01010101, q8)`, i.e.
`ret[r] = sum_k W[r, k] * y[k]` with `W = dequantize_row_q4_K(vx)` and `y = d8 * q8` (checked, below).

The q8_1 quantization of the fp32 activation (`quantize_q8_1`, quantize.cu, launched by
`ggml_cuda_mul_mat_vec_q` before this kernel, with `roundf`, an amax warp reduction and a block sum `ds.y`) is a
separate launch with rounding Lemma cannot express; it is not ported. Its output (the q8_1 blocks) is the input
`vy` here. The kernel does not read `ds.y` (the Q4_K mmvq path sums the q8 values itself with dp4a), so the spec
has no `s` input.

## Shapes

`nrows_x = ne01 = 2`, `ncols_x = ne00 = ne10 = 2048` (`ne10_padded = 2048`, a multiple of MATRIX_ROW_PADDING 512),
one column (`ne11 = 1`), one channel and sample. Buffers: `vx` = 16 `block_q4_K` (2 rows x 8 super-blocks x 144
bytes), `vy` = 64 `block_q8_1` (36 bytes each), `ret` = 2 floats. Spec inputs (the fields of those structs):
`x_dm [16, 2]` (d, dmin), `x_scales [16, 12]` bytes, `x_qs [16, 128]` bytes, `y_d [64]` (ds.x), `y_qs [64, 32]`
int8 as bytes. Strides as the host computes them: `stride_row_x = s01 = 8`, `stride_col_y = s11 = 64`,
`stride_col_dst = s1 = 2`, `stride_channel_x = s02 = 16`, `stride_channel_y = s12 = 64`,
`stride_channel_dst = s2 = 2`, `stride_sample_x = s03 = 16`, `stride_sample_y = s13 = 64`,
`stride_sample_dst = s3 = 2`, `ids_stride = 0`; `nchannels_y = make_uint3(0, 0, 0)` (ids null),
`channel_ratio = sample_ratio = init_fastdiv_values(1) = (mp 1, L 0, d 1)`.
Launch: grid `(2, 1, 1)`, block `(32, 4, 1)`, no dynamic shared memory.

Why: K must be a multiple of 256 (QK_K). For K < 2048 upstream switches to the `small_k = true` instantiation
(`blocks_per_row_x < nwarps * blocks_per_iter_1warp = 8`), where rows_per_cuda_block = 4 and most threads idle.
K = 2048 is the smallest K on the general (`small_k = false`) path and gives every one of the 128 threads exactly
one super-block slice (kbx = tid / 16 in 0..7, kqs = 2 * (tid % 16)), so all four warps feed the shared-memory
reduction and all 32 lanes the shuffle reduction. M = 2 gives two blocks. Not exercised: more than one iteration
of the kbx loop (needs K >= 4096), the `rows_per_cuda_block > 1` row guard.

## Changes made while flattening (check against upstream)

1. Template instantiated: `template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k, bool halve_iters>`
   dropped. `ncols_dst` -> `1` (array extents `[ncols_dst]` -> `[1]`, loops `j < ncols_dst` -> `j < 1`, the
   condition `ncols_dst == 1 && ids` -> `1 == 1 && ids`); `has_fusion` -> `false` in
   `shared_expert = false && fusion.shared_up && ...` and in the `tmp_shared_gate` extent.
2. `__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)`
   -> `__launch_bounds__(4*32, 1)`.
3. constexpr locals resolved for the instantiation: `qk = ggml_cuda_type_traits<type>::qk` -> `QK_K`,
   `qi = ...::qi` -> `QI4_K`, `vdr = get_vdr_mmvq(type)` -> `VDR_Q4_K_Q8_1_MMVQ`, `table_id = get_device_table_id()`
   -> `MMVQ_PARAMETERS_GENERIC`, `nwarps = calc_nwarps(...)` -> `4`, `rows_per_cuda_block = calc_rows_per_block(...)`
   -> `1`, `vec_dot_q_cuda = get_vec_dot_q_cuda(type)` -> `vec_dot_q4_K_q8_1` (still through the
   `vec_dot_q_cuda_t` function pointer). `warp_size = ggml_cuda_get_physical_warp_size()` kept (helper inlined).
4. `if constexpr (has_fusion)` blocks (fusion setup, bias/scale prefetch, every `use_gate` gate accumulation /
   store / reduction, the GLU switch) removed: false in this instantiation. `if constexpr (!has_fusion) {...}` and
   `if constexpr (type != GGML_TYPE_NVFP4) {...}` resolved true: their bodies kept in plain braces.
5. `#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10` prefetch block removed (sm_86).
6. Kernel parameters: `dst_ptr` renamed `ret` (spec output). `vx_ptr`, `vy_ptr` keep their names (each is a byte
   blob of packed structs holding several spec inputs; no single spec buffer to name them after). Removed from
   the parameter list and declared as const locals at the top of the body with the host values (rule 3):
   `ids_ptr` (`const int32_t * ids_ptr = nullptr;`, MUL_MAT passes no ids), `fusion`
   (`const ggml_cuda_mm_fusion_args_device fusion{};`, the host passes `fusion_local{}`), `ncols_x`,
   `nchannels_y`, `stride_row_x`, `stride_col_y`, `stride_col_dst` (non-const as upstream: the kernel assigns it in
   the dead `shared_expert` branch), `channel_ratio`, `stride_channel_x`, `stride_channel_y`,
   `stride_channel_dst`, `sample_ratio`, `stride_sample_x`, `stride_sample_y`, `stride_sample_dst`, `ids_stride`
   (values in "Shapes"). The `uint3` values are written with `make_uint3`.
7. Helpers inlined with the configuration's `#if` resolved (CUDA, not HIP/MUSA, sm_86): `ggml_cuda_dp4a` -> its
   `__dp4a` line; `warp_reduce_sum_impl` -> the non-HIP block (kept inside its braces); `ggml_cuda_pdl_sync` ->
   empty body; `GGML_CUDA_RESTRICT` -> `__restrict__`; `ggml_cuda_get_physical_warp_size` -> `return 32;`;
   `GGML_UNUSED_VARS` -> the `__CUDACC__` definition. Only the `float` overload of `warp_reduce_sum` is copied
   (the one called). The helper templates (`ggml_cuda_shfl_xor`, `warp_reduce_sum_impl`, `warp_reduce_sum`,
   `ggml_unused_vars_impl`) are kept as templates so that the call sites stay verbatim (precedent: q07).
   `get_int_b*`, the other vec_dot functions and the fusion helpers are not used and not copied.
8. Minimal declarations added (not upstream code; each a blocker): `#define __host__`, `#define __launch_bounds__(...)`,
   `struct __half2` / `typedef half2` (cuda_fp16.h's type; Lemma's prelude has `half` only), `struct float2`,
   `make_uint3`, `__umulhi`, `__dp4a`, `__shfl_xor_sync`, `__low2float`, `__half22float2`. `uint3` comes from
   Lemma's prelude. `#include <cuda_fp16.h>` and `#include <cstdint>` as upstream's headers have them.
9. `// lemma:` lines: `shape ret 2`, `launch mul_mat_vec_q grid 2 block 128`. The launch grammar is 1-D, so the
   upstream block `(32, 4, 1)` is written as 128 threads; the kernel reads `threadIdx.y`, `blockIdx.y/z`,
   `gridDim.y` (blocker).
10. Nothing else: comments, `#pragma unroll`, the bit manipulations, casts, `[[maybe_unused]]`, dead branches
    (`shared_expert`, `ids`), `GGML_UNUSED_VARS`, loop bounds and the reduction are as upstream.

## Spec (spec.py)

`ret[r] = sum_k W[r, k] * y[k]`, `W` from the ggml reference dequantizer (`dequantize_row_q4_K` with
`get_scale_min_k4`), `y[k] = y_d[k // 32] * int8(y_qs[k // 32, k % 32])`.

Numerical check (scratch script `q09tools/numcheck.py`, outside the repo): a Python emulation of the kernel exactly
as written (per thread kbx / kqs, 32-bit little-endian words, the uint16 scale unpacking with the `hi` mask, signed
dp4a, per-thread partials, block reduction) agrees with a numpy port of ggml's `dequantize_row_q4_K` + dot to
1e-10 (float64), and with the Lemma spec's evaluated value to float32 accuracy (max relative difference ~1e-6 on
values ~3e5; Lemma evaluates in float32) on three random draws of all 256 byte values.

Spec gaps:
- No integer bit operations: `& 63`, `& 0xF`, `>> 4`, `>> 6`, `|` of disjoint bit fields written as `% 64`, `% 16`,
  `// 16`, `// 64`, `+ 16 * ...` of byte values (equal for 0 <= b < 256).
- No integer-to-real conversion: the integer quants and scales become reals through a 256-entry table
  `iota[t] = sum[s:t] 1.0 = t`, read at the integer; int8 is `iota[b] - 256 * iota[b // 128]`.
- No structs / mixed-type buffers and no fp16 bit decoding: the kernel reads two byte blobs (`vx`: `half2 dm`,
  `uint8 scales[12]`, `uint8 qs[128]` per block; `vy`: `half2 ds`, `int8 qs[32]` per block); the spec takes the
  fields as five separate tensors (fp16 fields as reals, byte fields as index tensors < 256). The correspondence
  between the blob layout and the five tensors is outside what Lemma can state.
- No unsigned / signed byte element type in the spec: int8 quants are index tensors holding the byte.
- Rounding: none modelled (fp16 -> fp32 exact, int32 dp4a sums exact for these ranges, fp32 accumulation taken
  as reals). The upstream q8_1 quantization (roundf) is outside this entry.

## Baseline verdict

`python benchmarks/production/run.py q09_llamacpp_mmvq -v --timeout 300`:
**refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: the only preprocessor directive is an object-like `#define NAME value``.

## Blockers (whole kernel)

Found by reading the kernel and probing scratch copies (outside the repo) with successive pieces stubbed out
(after the preprocessor: `the name '__half2' is reserved`; after renaming reserved names: `only function
definitions may appear at the top level, found TypedefDecl int8_t`).

1. Preprocessor: function-like macros (`GGML_UNUSED_VARS(...)`, `__launch_bounds__(...)`), `#include <cstdint>`,
   `#pragma unroll`, `# define GGML_CUDA_RESTRICT __restrict__` (first failure).
2. Top-level declarations other than functions: typedefs (`ggml_half`, `ggml_half2`, `ggml_cuda_thread_mask_t`,
   `vec_dot_q_cuda_t`, `block_q8_1`, `block_q4_K`), structs with `__extension__` anonymous unions, enums
   (`ggml_glu_op`, `mmvq_parameter_table_id`), a constexpr global (`GGML_CUDA_FULL_THREAD_MASK`), templates
   (`warp_reduce_sum`, `warp_reduce_sum_impl`, `ggml_cuda_shfl_xor`, variadic `ggml_unused_vars_impl`),
   `ggml_cuda_mm_fusion_args_device` with default member initializers.
3. Reserved names / intrinsics outside the reader's vocabulary: `__restrict__` on device-function parameters,
   `__extension__`, `__half2`, `__launch_bounds__`, `__host__`, `__dp4a`, `__umulhi`, `__shfl_xor_sync`,
   `__low2float`, `__half22float2`.
4. Type-punned struct buffers: `const void *` parameters cast to `const block_q4_K *` / `const block_q8_1 *`,
   member access through pointers (`bq4_K->qs`, `->scales`, `->dm`, `bq8i->ds`, `bq8i->qs`), 32-bit loads of
   byte arrays (`(const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4))`, `(const int *)bq8i->qs + ...`),
   a 16-bit view of the scales (`(const uint16_t *)bq4_K->scales`), fp16 values read out of a `half2` in the blob.
   Lemma would need byte-addressed buffers with typed views and a layout statement tying them to spec tensors.
5. Bitwise / narrow integers / dp4a: `>>`, `&`, `|`, `~`, hex masks (`0x0F0F0F0F`, `0x3f3f`, `0xc0c0`, `0x0f0f`),
   `(uint32_t) -(int32_t) (j >= 2)` (all-ones mask by negation), `uint16_t aux[2]` written with casts and re-read
   through `(const uint8_t *)aux`; `ggml_cuda_dp4a(v1i, u[..], ggml_cuda_dp4a(v0i, u[..], 0))` = four signed
   byte products summed in int32, and `dp4a(0x01010101, u, ...)` = sum of four int8. The reader would need a
   model of these as integer arithmetic over the bytes (nibble extraction, sign extension) and int -> float
   conversion of `dot1 * sc[i]`.
6. Integer data turned into reals: the quants, scales and mins come from data and are multiplied with floats
   (`d8[i] * (dot1 * sc[i])`); the spec side needs integer-to-real conversion (see spec gaps).
7. Indirect call: `constexpr vec_dot_q_cuda_t vec_dot_q_cuda = vec_dot_q4_K_q8_1;` then `vec_dot_q_cuda(...)`
   (function pointer); device functions with reference parameters (`const int & kbx`, `const half2 & dm4`),
   pointer parameters to local arrays (`v`, `u`, `sc`, `m`, `d8`), local `int` arrays (`int v[2]`, `int u[4]`).
8. 2-D block and 3-D grid: `tid = warp_size*threadIdx.y + threadIdx.x`, `threadIdx.y` conditions, `blockIdx.y`,
   `blockIdx.z`, `gridDim.y`; the `// lemma: launch` grammar has one dimension only.
9. Dead but present control flow that must be shown dead: `shared_expert = false && fusion.shared_up && ...`
   with pointer reassignment in `if (shared_expert)`, `if (1 == 1 && ids)` on a null pointer with an
   `ids[channel_dst]` load, an early return and a store; nullptr locals; `fusion{}` struct value; uninitialized
   `ggml_glu_op active_glu`; bool locals; `[[maybe_unused]]` attributes; `GGML_UNUSED_VARS` calls.
10. fastdiv: `channel_x = fastdiv(channel_dst, channel_ratio)` and `sample_x = fastdiv(sample_dst, sample_ratio)`
    with `uint3` values, `__umulhi` and a shift: identity for divisor 1, but the reader must evaluate it
    (`uint3` struct locals, member access `.x/.y/.z`).
11. Pointer arithmetic on outputs and inputs: `y = ((const block_q8_1 *) vy) + ...`, `dst += sample_dst*... + row0`,
    `&y[j*stride_col_y + kby]` passed to the dot function, `bq8_1 + bq8_offset + i`.
12. Loop structure: `for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter)` (start from
    the thread index, stride 8, accumulating into a 2-D thread array `tmp[1][1]` through a function call), plus the
    unrolled QR4_K loops. The prover would have to regroup `sum[k:2048] W[r,k] * y[k]` as super-block (kbx) x
    16 threads x 2 sub-blocks x 8 byte positions x (low, high nibble), with the per-sub-block scale and the min
    term factored out of the inner sums (`d * sum_i d8_i * sc_i * dot1_i - dmin * sum_i d8_i * m_i * dot2_i`):
    distributivity over sums whose structure comes from bit fields.
13. Cross-warp reduction: 4-D `__shared__ float tmp_shared[3][1][1][32]` written by warps 1..3 under
    `if (threadIdx.y > 0)`, `__syncthreads()`, then `if (threadIdx.y > 0) return;` (early return after the
    barrier), warp 0 adds the three partials.
14. Warp shuffle reduction: `warp_reduce_sum<warp_size, true>` = `for (offset = 16; offset > 0; offset >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, offset, 32)` (butterfly over 32 lanes), selected by
    `i == 0 ? warp_reduce_sum<warp_size, true>(..) : warp_reduce_sum<warp_size>(..)`; lane `threadIdx.x == i`
    stores.
15. Rounding: none in this kernel for these types beyond fp32 accumulation (exact fp16 -> fp32, exact int32 sums);
    the preceding q8_1 quantization (roundf) is the rounding step and is outside this entry.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/q09_llamacpp_mmvq/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(32): catastrophic error: cannot open source file "cstdint"`. Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header). Added `typedef signed char int8_t;`, `typedef int int32_t;`,
  `typedef unsigned char uint8_t;`, `typedef unsigned short uint16_t;`, `typedef unsigned int uint32_t;`.
  `#include <cuda_fp16.h>` stays (the real header).
- The "minimal declarations for CUDA builtins / vector types" block deleted: the port had redefined `__host__` and
  `__launch_bounds__` as macros, defined its own `struct __half2`, `typedef __half2 half2;` and `struct float2`, and
  declared `make_uint3`, `__umulhi`, `__dp4a`, `__shfl_xor_sync(unsigned long long, float, int, int)`, `__low2float`
  and `__half22float2`; NVRTC and `<cuda_fp16.h>` provide all of them (`half2` and `float2` are the real types).
- `#define GGML_EXTENSION __extension__` changed to `#define GGML_EXTENSION` (empty), which is the `_MSC_VER` branch of
  ggml-common.h: NVRTC does not know the GCC keyword `__extension__` (it has no semantics, only silences pedantic
  warnings on the anonymous unions of the `block_q*` structs).
