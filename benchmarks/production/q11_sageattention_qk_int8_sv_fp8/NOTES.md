# q11_sageattention_qk_int8_sv_fp8

SageAttention2 fused attention for sm89: INT8 Q/K (int32 tensor-core mma), fp32 online softmax in base 2,
P quantized to FP8 e4m3, FP8 tensor-core P.V with fp32 accumulation, per-channel V scale fused, fp16 output.

## Provenance

All files come from thu-ml/SageAttention @ eed55afe8c3213a2e32a7d6aec150fd79d6e49f5 (Apache-2.0).
Raw copies are in the session scratchpad (`upstream/q11_sageattention_qk_int8_sv_fp8/`), not in the repo.

- Kernel: `csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh` lines 44-704 (`qk_int_sv_f8_attn_kernel`; the pinned
  range is 44-700, the kernel's last statements and closing brace run to 704), plus the macros of lines 30-42.
- Host launcher and dispatch: `csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.cu` (the whole
  file: strides, `DISPATCH_HEAD_DIM / CAUSAL / QK_QUANT_GRAN / RETURN_LSE / PYTORCH_DTYPE_TO_CTYPE_FP16`,
  `CTA_Q = 128, CTA_K = 64, WARP_Q = 32, WARP_K = 64`, `smem_max`, `grid`, `block`, the template argument
  list with `fuse_v_scale = true`), `csrc/dispatch_utils.h` (the DISPATCH macros), `csrc/qattn/pybind_sm89.cpp`.
- Python entry: `sageattention/core.py` `sageattn_qk_int8_pv_fp8_cuda` (lines 642-830): `pv_accum_dtype ==
  "fp32"` and `smooth_v == False` call `qk_int8_sv_f8_accum_f32_fuse_v_scale_attn` (line 821);
  `per_warp_int8_cuda(..., BLKQ=128, WARPQ=32, BLKK=64)` (line 797) for `qk_quant_gran="per_warp"`;
  `per_channel_fp8(v, scale_max=448.0, smooth_v=False)` (line 815). `sageattention/quant.py` lines 105-165
  (`per_warp_int8`: scale shapes) and 224-293 (`per_channel_fp8`: V transposed to [b, h, d, L padded to 64]
  and permuted within every 16 keys by `[0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15]`).
- Helpers from the same commit, copied into kernel.cu (each copy is marked with its file and lines):
  - `csrc/qattn/attn_utils.cuh` lines 28-81 (macros `WARP_SIZE`, `S_FP8_OFFSET*`, `div_ceil`; enums
    `MaskMode`, `DataType`, `QuantGranularity`, `ComputeUnit`; `get_warp_id`, `get_lane_id`,
    `get_warp_idx_q`, `get_warp_idx_k`), 83-110 and 112-141 (`load_global_to_share` without / with
    predicate), 143-170 (`load_fp8_V_global_to_share`), 172-259 (`compute_int_qk`, the two-smem overload),
    325-351 (`apply_out_of_bound_mask`), 353-458 (`update_mdo`), 478-493 (`RS_32_to_8`), 529-556
    (`accumulate_d`), 721-775 (`normalize_d`), 777-811 (`compute_fp8_sv`)
  - `csrc/permuted_smem.cuh` lines 30-37 (`SwizzleMode`, `b128_t`), 52-195 (`smem_t`)
  - `csrc/cp_async.cuh` lines 24-34 (enums), 46-61 (`commit_group`, `wait_group`), 71-85 (`load_128b`),
    98-139 (`pred_load_128b`)
  - `csrc/mma.cuh` lines 62-65 (`MMAMode`), 93-103 (`ldmatrix_m8n8x4`), 369-415
    (`mma_sync_m16n16k32_row_col_s8s8s32`), 629-680 (`mma_sync_m16n16k32_row_col_f8f8f32`)
  - `csrc/math.cuh` lines 31-32 (`log2e`), 43-47 (`ptx_exp2(float)`), 84-88 (`ptx_rcp`)
  - `csrc/numeric_conversion.cuh` lines 46-61 (`floatx4_to_e4m3x4`)

## What it computes

With Qd = query * query_scale (per 32-row warp block), Kd = key * key_scale (per 64-key block),
S = 0.125 * Qd Kd^T, the kernel returns `ret[b, h, i, c] = value_scale[b, h, c] * sum_j softmax_j(S)[i, j] *
V[b, h, j, c]`, where `value` stores V transposed and permuted as above. The spec (`spec.py`) is written
from this definition and undoes the permutation with `unflatten` / `rearrange`.

Inside the kernel: `sm_scale *= log2e`; per 64-key tile an int8 m16n16k32 mma gives int32 S; the online
softmax keeps a running max `m` that includes an offset `-S_FP8_OFFSET` (8.807, so `exp2` values reach up
to 2^8.807 = 448, the e4m3 range); `P = exp2(S * scale - m)` is accumulated into the denominator `d` on CUDA
cores (fp32, before quantization) and converted to fp8 e4m3 (`cvt.rn.satfinite`) for the P.V fp8 mma.
The offset cancels in `O / d`. The first tile's scale is folded into `sm_scale`, the last two tiles fold it
into `RS_f32` (the loop is peeled into "main", "second last", "last").

## Instantiation

`qk_int_sv_f8_attn_kernel<128, 64, 32, 64, 64, DataType::kInt8, QuantGranularity::kPerWarp,
QuantGranularity::kPerWarp, float, false, half, ComputeUnit::kCudaCore, MaskMode::kNone, false, true,
false, false>`, compiled for sm89 with CUDA >= 12.4 (needed for the e4m3 mma and the fp8 cvt; below 12.4
the helpers compile to `__brkpt()`), i.e. what `sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout="HND",
is_causal=False, qk_quant_gran="per_warp", pv_accum_dtype="fp32", smooth_v=False, return_lse=False)`
launches for fp16 q/k/v with head_dim 64.

- Of the seven sm89 entry points, the plain `qk_int8_sv_f8_accum_f32_attn` (no V scale) is never called
  from Python; the `fp32` path with `smooth_v=False` calls the fuse-V-scale variant chosen here. It is the
  one with fp32 PV accumulation and no instruction buffer (`use_inst_buffer=false`, `use_pv_fp16_accu=false`),
  so the kernel's own fp32 code path is the one ported (the `sageattn` default on sm89 is
  `"fp32+fp16"`, the inst-buffer kernel with fp16 PV accumulation).
- `per_warp` (2) rather than the default `per_thread` (3): one scale per warp row block, the simpler of the
  two granularities the launcher accepts.
- head_dim 64 is the smallest `DISPATCH_HEAD_DIM`; it makes `num_tiles_qk_inner = 64 / 32 = 2`, so the
  two-smem `compute_int_qk` (kInit then kInplaceUpdate mma) is the live overload.
- fp16 output (`DISPATCH_PYTORCH_DTYPE_TO_CTYPE_FP16` first branch), not causal, no lse.
- Derived constants: `num_warps_q = 4`, `num_warps_k = 1`, `num_tiles_q = 2`, `num_tiles_k = 4`,
  `num_tiles_v = 4`, Q/K/V tiles `smem_t<SwizzleMode::k64B, 4>`, O tile `smem_t<SwizzleMode::k128B, 8>`,
  load geometry 4 lanes x 8 lines per warp (Q/K/V), 8 x 4 (O), `Q_smem_iters_col = 4`,
  `K_smem_iters_col = V_smem_iters_col = 2`, `O_smem_iters_col = 8`, `k_scale_advance_offset = 1`.

Host-side scalars (HND, contiguous): `qo_len = 256`, `kv_len = 192`, `num_kv_groups = 1`;
`stride_bz_q = stride_h_q = 256 * 64 = 16384`, `stride_seq_q = 64`; `stride_bz_k = stride_h_k = 12288`,
`stride_seq_k = 64`; value [1, 1, 64, 192]: `stride_bz_v = stride_h_v = 12288`, `stride_d_v = 192`
(value.stride(2) for HND); output like query; `sm_scale = 64 ** -0.5 = 0.125` (exact in fp32).

## Shapes

query [1, 1, 256, 64], key [1, 1, 192, 64] (HND), value [1, 1, 64, 192], query_scale [1, 1, 8]
(`div_ceil(256, 128) * (128 / 32)`), key_scale [1, 1, 3] (`div_ceil(192, 64) * (64 / 64)`), value_scale
[1, 1, 64], ret [1, 1, 256, 64].

- qo_len 256: two 128-row CTAs (grid dim3(2, 1, 1)); every one of the 4 warps owns 32 rows (2 m16 tiles).
- kv_len 192: `num_iterations = 3`, so the main loop runs once (`iter = 1`), then the peeled "second last"
  and "last" iterations; all three scale placements and the K/V prefetch chain run. kv_len 128 would skip
  the main loop. 192 is a multiple of 64, so `apply_out_of_bound_mask` masks nothing (it still runs) and
  value needs no padding.
- batch 1, 1 head (`num_kv_groups = 1`): blockIdx.y = blockIdx.z = 0.
- Upstream launch: grid dim3(2, 1, 1), block dim3(32, 4), 16384 bytes of dynamic shared memory
  (`max(128*64 + 64*64 + 64*64, 128*64*2)`). Written as `// lemma: launch qk_int_sv_f8_attn_kernel grid 2
  block 128` with the real geometry in a comment (the launch grammar is 1-D and has no dynamic smem field).

## Changes made while flattening (check against upstream)

kernel.cu = a header of declarations and instantiated helpers (written by hand from the listed upstream
lines) + the kernel body (upstream lines 54-704, transformed by exact, count-checked string replacements;
scratch script `q11build/body.py`).

1. **Minimal declarations, not upstream code (rule 2).** `typedef __SIZE_TYPE__ size_t`, `int8_t`
   (`signed char`), `int32_t`, `uint32_t`; structs `float2`, `uint4`, `half2`; `__float22half2_rn`,
   `__int2float_rz`, `__shfl_xor_sync(unsigned, float, int)`, `__syncwarp`, `__cvta_generic_to_shared`,
   CUDA `max(float, float)` and `min(unsigned, unsigned)`; a two-line `std::is_same` (libstdc++) for
   `pack_size`. `#include <cuda_fp16.h>` kept; `utils.cuh`, `cuda_pipeline_primitives.h`,
   `torch/extension.h`, `cuda/pipeline`, `cuda_fp8.h`, `cuda_bf16.h`, `cuda_runtime.h` includes and
   `#pragma once` dropped (host / torch, or declared above). The file parses with clang 18 and Lemma's
   prelude (`-std=c++14`) with only unused-variable warnings.
2. **Kernel template arguments (rule 1).** The `template<...>` header is dropped; each template parameter
   still used in the body is a `constexpr` local (or a `typedef` for `DTypeSVAccum = float`,
   `DTypeOut = half`) of the same name at the top of the body: `CTA_Q 128`, `CTA_K 64`, `WARP_Q 32`,
   `WARP_K 64`, `head_dim 64`, `DTypeQK kInt8`, `K_GRAN kPerWarp`, `mask_mode kNone`. Uses stay verbatim
   (e.g. `num_tiles_qk_inner = (DTypeQK == DataType::kInt8) ? ... : ...`, the
   `mask_mode == MaskMode::kCausal ? min(...) : kv_len` ternary, `k_scale_advance_offset`). The out
   parameter type `DTypeOut*` is written `half*`.
3. **`if constexpr` resolved for this instantiation (rule 1), dead branches dropped:**
   - `Q_GRAN` / `K_GRAN` chains: the `kPerWarp` bodies kept as plain `{ }` blocks; `kPerBlock` and
     `kPerThread` dropped.
   - RO init: float branch kept; the half branch dropped.
   - `num_tiles_qk_inner == 1` is false: the RQ preload block after Q's load is dropped (the declaration
     `uint32_t RQ[num_tiles_q][4];` stays), and in the three iteration blocks the `else` call
     `compute_int_qk(smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma)` is kept.
   - `update_mdo`: float `DTypeSVAccum` branch (`use_half_o_scale=false, exp_offset=true, fuse_scale=false`).
   - `DenominatorAccumUnit == kCudaCore`: `accumulate_d` kept, `accumulate_d_f8` (tensor core) dropped.
   - `!use_inst_buffer`: `compute_fp8_sv` kept; `compute_fp8_sv_inst_buf*` dropped.
   - `mask_mode == kCausal` false: both `apply_causal_mask` calls dropped; `apply_out_of_bound_mask` in the
     last iteration stays (it is unconditional upstream).
   - `fuse_v_scale` true: block kept; `fuse_v_mean` false: block dropped (with it the only use of `V_mean`).
   - O store: float accumulator / `DTypeOut == half` branch (`__float22half2_rn`) kept; bf16 branch and
     the empty half-accumulator TODO branch dropped.
   - `return_lse` false: the lse block dropped (with it the only use of `Lse`).
   Kept branches keep their braces as plain blocks.
4. **`static_assert`s dropped** (8 in the kernel; those in `load_*`, `compute_int_qk`, `update_mdo`,
   `accumulate_d`, `smem_t`'s constructor and member functions) - rule 5.
5. **Parameters (rule 3).** `Q, K, V, O, Q_scale, K_scale, V_scale` renamed `query, key, value, ret,
   query_scale, key_scale, value_scale` (the spec's buffers; these are also the host launcher's tensor
   names); each use renamed (7 sites). `Lse` and `V_mean` (both `nullptr` from this launcher, every use in
   a dropped branch) removed from the list. Scalars `qo_len, kv_len, num_kv_groups`, the 12 strides and
   `sm_scale` declared as locals with the same names and the host values above; `sm_scale` is a non-const
   `float` because the kernel reassigns it (`sm_scale *= math::log2e;`), as the by-value parameter was.
6. **Helpers instantiated (rule 1/2)**, each with its upstream lines and template arguments in a comment.
   The template header is dropped and each template parameter used in the body becomes a `constexpr`
   local (or `typedef int8_t T`) of the same name; array bounds in signatures are written as numbers
   (`int32_t RS[][4][8]`, `uint32_t RS_8[][4 / 2][4]`). Instantiated names, where two instantiations would
   otherwise clash or a member template is called with explicit arguments:
   - `load_global_to_share<..., Q_smem_iters_col=4, ..., CTA_Q>` -> `load_global_to_share_Q`; the two
     K instantiations (`K_smem_iters_col=2`, `CTA_K`, with / without predicate) -> overloads
     `load_global_to_share_K`. `load_fp8_V_global_to_share<...>`, `compute_int_qk<...>`, `update_mdo<...>`,
     `accumulate_d<...>`, `RS_32_to_8<...>`, `compute_fp8_sv<...>`, `normalize_d<...>`,
     `apply_out_of_bound_mask<...>`, `get_warp_idx_q/k<4, 1>` keep their names and are called without
     template arguments.
   - `smem_t<SwizzleMode::k64B, 4>` -> struct `smem_t_k64B_4`, `smem_t<SwizzleMode::k128B, 8>` ->
     `smem_t_k128B_8`. Member templates: `advance_offset_by_column<4>(o)` -> `advance_offset_by_column_4`,
     `advance_offset_by_column<2>(o, i)` -> `advance_offset_by_column_2`, `advance_offset_by_row<8|16>` ->
     `advance_offset_by_row_8|16` (k64B); `advance_offset_by_column<8>` -> `_8`, `advance_offset_by_row<4>`
     -> `_4` (k128B); `load_128b_async<kNoFill, int8_t>` and `load_128b_async<int8_t>` -> two overloads
     `load_128b_async`; `store_128b<half>` -> `store_128b`; the constructor template for `T = int8_t`.
     The class parameter `stride` and member parameter `step_size` are `constexpr` locals of each member.
     The swizzle-mode `if constexpr` chains are resolved per instantiation. Members never called are
     omitted (`set_base`, `ldmatrix_m8n8x2`, `ldmatrix_m8n8x4_trans`, the unused `advance_*` steps; for
     the O tile also `ldmatrix_m8n8x4` and the loads).
   - `cp_async::wait_group<0|1>` -> `wait_group_0|1` (`constexpr size_t n` local feeds the `"n"` operand);
     `load_128b<kPrefetch>` -> `load_128b_kPrefetch`; `pred_load_128b<kPrefetch, kNoFill>` ->
     `pred_load_128b_kPrefetch_kNoFill` (T = `b128_t`).
   - `mma::ldmatrix_m8n8x4<b128_t>` -> non-template; `mma_sync_m16n16k32_row_col_s8s8s32<kInit>` /
     `<kInplaceUpdate>` -> `_kInit` / `_kInplaceUpdate`; `mma_sync_m16n16k32_row_col_f8f8f32` (called with
     the default `kInplaceUpdate`) keeps its name, kInit branch dropped.
   - `#ifdef CP_ASYNC_ENABLED`, `LDMATRIX_M8N8X4_ENABLED`, `MMA_S8S8S32_M16N8K32_ENABLED`,
     `MMA_F8F8F32_M16N8K16_ENABLED`, `FP8_CAST_ENABLED` resolved as taken (sm89, CUDA >= 12.4); the
     `#else` fallbacks (`RUNTIME_ASSERT`, plain uint4 copies) dropped.
   - Call sites in the kernel: template argument lists removed / folded into the names above (a `diff`
     of upstream lines 54-704 against the kernel body in kernel.cu shows each one).
7. Namespaces `math`, `cp_async`, `mma` kept so `math::...`, `cp_async::...`, `mma::...` stay verbatim.
   `math` keeps only `log2e`, `ptx_exp2(float)`, `ptx_rcp`. Doxygen `/*! */` blocks dropped, other
   comments kept. Unused macros of attn_utils (`S_FP8_OFFSET_EXP*`, `WARP_SIZE`) kept as upstream.
8. `// lemma: launch qk_int_sv_f8_attn_kernel grid 2 block 128` added (rule 4); geometry in a comment.

No other change: inline PTX (`cp.async.*`, `ldmatrix`, `mma.sync` s8 / e4m3, `ex2.approx`,
`rcp.approx`, `cvt.rn.satfinite.e4m3x2.f32` with its `\` line continuations), `#pragma unroll`, the
`-5000000.0f` / `1.0f` initial values, swizzle XORs, pointer-to-pointer lane pointers, `reinterpret_cast`
/ C casts, the peeled loop structure and every index expression are as upstream.

## Spec

`spec.py`: q / k unflattened into scale blocks, one 4-operand `einsum` for the dequantized scores,
`* 0.125`, `F.softmax(-1)`, V un-permuted by `unflatten(3, (12, 4, 2, 2))` + `rearrange('b h c g a e x ->
b h c (g e a x)')`, `einsum` with value_scale. It traces (13 tensors).

Numerical check: the reader stops at the front end, so Lemma's interpreter cannot evaluate a candidate.
A float64 lane-level numpy emulation of the flattened kernel (scratch `q11emu/emulate.py`: swizzled smem
offsets, ldmatrix x4 and m16n8k32 fragment layouts, the peeled iterations with their scale placement,
4-lane shuffles, fp8 / int8 / fp16 rounding omitted, the smem_O round trip replaced by a direct store)
agrees with the spec formula to 2.2e-16 on random inputs; the same emulation against a spec that does not
undo V's permutation differs by 4e-2, which confirms the permutation in the spec.

What the claim must bridge (spec gaps / semantics):
- The kernel quantizes P to fp8 e4m3 with round-to-nearest and saturation (`cvt.rn.satfinite`), outputs
  fp16 (`__float22half2_rn`), converts int32 scores with `__int2float_rz`; the spec is real arithmetic.
  Lemma cannot state these roundings (and P's quantization is the kernel's main approximation).
- `d` starts at `1.0f` and is scaled by `exp2(-5000000 - m)` at the first tile: zero in fp32 by
  underflow, a positive (tiny) real over the reals. The kernel equals the spec over the reals only up to
  this term; a sound real-number claim needs either underflow semantics or a guard.
- int8 Q/K and fp8 V are integers / fp8 values read as reals; the spec cannot say they are integral.
- Base-2 exponent with `log2e = 1.44269504f`, `ex2.approx` / `rcp.approx` approximations, the 8.807
  offset that cancels in O / d, max taken on unscaled int scores times a positive scale (needs scale > 0),
  masking by -5e6.

## Baseline verdict

`python benchmarks/production/run.py q11_sageattention_qk_int8_sv_fp8 -v --timeout 300`: **refused, 0.2 s,
stage front-end**: `candidate rejected by the front-end: no backslashes (line continuations)` (the `\`
continuations and `"\n"` in the inline-PTX strings).

## Blockers (whole kernel)

1. Inline PTX (string literals, `\n`, `\` continuations): `cp.async.commit_group`, `cp.async.wait_group N`,
   `cp.async.cg.shared.global.L2::128B` (plain and predicated with `.reg .pred` / `setp` / `@p`),
   `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`,
   `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`,
   `cvt.rn.satfinite.e4m3x2.f32` + `mov.b32 {lo, hi}`. Needs a trusted reading of each.
2. Tensor cores: the int8 m16n8k32 and e4m3 m16n8k32 mma with their register fragment layouts, fed by
   ldmatrix x4 from swizzled smem; P is re-packed from the fp32 C layout into the fp8 A layout
   (`RS_32_to_8`), which only matches V because of per_channel_fp8's 16-key permutation.
3. Async copy pipeline: K prefetched while V is in flight, `wait_group<1>` / `<0>` group accounting
   across the peeled loop, `__syncthreads` around reuse of the K and V buffers.
4. Dynamic shared memory: `extern __shared__ int8_t smem[]` (16384 bytes) carved into Q / K / V tiles by
   offsets, accessed as `b128_t*` (uint4), and reused for the fp16 O tile (`smem_O(smem)` over Q's bytes,
   written as `uint32_t` pairs of halves, read back as `uint4`). Launch grammar has no dynamic smem field.
5. Bitwise index arithmetic: swizzles `j ^ ((i / 2) % 4)`, `j ^ (i % 8)`, `offset ^ 0x2`, `offset ^ 0x4`,
   `(step_idx % 2 == 1) * 4` (bool arithmetic).
6. Warp shuffles: `__shfl_xor_sync` butterflies over 4 lanes for the row max (`update_mdo`) and the
   denominator (`normalize_d`).
7. Multi-dimensional launch: `threadIdx.y` (warp id), `blockIdx.y/z`, `gridDim.x/y` (`num_qo_heads`,
   `num_warp_block_q`); block dim3(32, 4).
8. Narrow / integer data: `int8_t*` Q, K and fp8 bytes behind `int8_t* value`, `int32_t RS` accumulators,
   `__int2float_rz`, `uint32_t` registers holding 4 int8 / fp8 or 2 halves (`RS_f8`, `RO_f16`, `RQ`, `RK`,
   `RV`), `half2` / `float2` reinterpretation of `float RO[..][8]`, `float2` vector loads of value_scale.
9. Rounding / saturation: e4m3 quantization of P (round-to-nearest, satfinite), fp16 output rounding,
   int -> float with round-toward-zero.
10. C++ beyond the reader: structs with constructors, static and const member functions (`smem_t_*`),
    `enum class` values and comparisons, `constexpr` locals and ternaries on them, typedef / `using`,
    namespaces, `std::is_same`, macros (`div_ceil`, `S_FP8_OFFSET`, `PACK_SIZE_*`, `MMA_*`), reference
    parameters (`uint32_t &smem_offset`, `const float &sm_scale`), pointer-to-pointer `int8_t **lane_ptr`
    advanced through `*lane_ptr +=`, multi-dimensional array parameters (`float RS[][4][8]`), pointer
    arithmetic on parameters, `reinterpret_cast`, `__restrict__`, `__SIZE_TYPE__`, `__syncwarp`.
11. Control: peeled online-softmax loop (`for (iter = 1; iter < num_iterations - 1; iter++)`, then
    `if (num_iterations > 1)`, then the last block), with the dequant scale folded into `sm_scale` in the
    loop but into `RS_f32` in the peeled iterations; a `div_ceil` / ternary iteration count; the output
    store under `if (O_load_idx_lane_base < qo_len)`; masks by `?:` on unsigned index comparisons.
12. Online softmax per thread with 4-lane partial denominators, `d` initialized to 1.0 and `m` to -5e6
    (exact only by fp32 underflow), base-2 exp with an offset that cancels: the claim must show the
    rescaled sums equal softmax over the reals (see Spec).
13. Spec side: P's fp8 quantization and the narrow-type semantics are not expressible (spec gap); the
    quantization kernels that produce the inputs (per_warp_int8, per_channel_fp8) are outside this entry.

## NVRTC

`nvrtc_check.py` rejected the file as written (`identifier "__SIZE_TYPE__" is undefined`); it is now accepted
(c++14, sm_90). No statement of the kernel or of the inlined helpers was edited. The stub block of item 1
above ("Minimal declarations") is replaced by:

- kept, as typedefs: `int8_t` (`signed char`), `int32_t`, `uint32_t`;
- deleted, because NVRTC already declares them (the file compiles without them):
  `typedef __SIZE_TYPE__ size_t`, the structs `float2`, `uint4`, `half2` (the real ones come with
  `<cuda_fp16.h>` / vector_types), `__float22half2_rn`, `__int2float_rz`, `__shfl_xor_sync`, `__syncwarp`,
  `__cvta_generic_to_shared`, `max(float, float)`, `min(unsigned, unsigned)`;
- the two-line `std::is_same` replaced by the real `#include <cuda/std/type_traits>` plus
  `namespace std { using namespace ::cuda::std; }` (`std::is_same<T, half>::value` in the pack-size constants).
