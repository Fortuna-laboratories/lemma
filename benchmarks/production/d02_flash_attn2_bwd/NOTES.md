# d02_flash_attn2_bwd

FlashAttention-2 backward (dQ, dK, dV), the three launches `run_flash_bwd_seqk_parallel` makes.

## Provenance

All files come from Dao-AILab/flash-attention @ c3d14b2d2a112236824c13106848dbfb73d10087 (BSD-3-Clause),
under `csrc/flash_attn/` (and `flash_attn/flash_attn_interface.py` for the Python call). Raw copies are in
the session scratchpad (`upstream/d02_flash_attn2_bwd/`), not in the repo.

- Kernel bodies:
  - `src/flash_bwd_kernel.h`
    - lines 29-76: `make_tiled_copy_B_warpcontiguousN`, `make_tiled_copy_C_warpcontiguousN`
    - lines 80-795: `compute_dq_dk_dv_1colblock` (the pinned range)
    - lines 826-838: `compute_dq_dk_dv_seqk_parallel`, which reads blockIdx and loops over n-blocks
  - `src/flash_bwd_preprocess_kernel.h`
    - lines 24-51: `dot_do_o`
    - lines 57-140: `compute_dot_do_o` (D = rowsum(dO * O) and clearing dQaccum)
    - lines 184-268: `convert_dQ` (dQaccum * scale -> fp16 dQ)
- Entry points: `src/flash_bwd_launch_template.h` lines 42-49
  (`DEFINE_FLASH_BACKWARD_KERNEL(flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel, ...)`, with `ARCH_SUPPORTS_FLASH`),
  52-55 (`flash_bwd_dot_do_o_kernel`) and 62-65 (`flash_bwd_convert_dq_kernel`).
- Host launcher and dispatch:
  - `run_flash_bwd_seqk_parallel` (same file, lines 72-126): grid_m = `(ceil(seqlen_q / kBlockM), b, h)` for the
    first and third launch, grid_n = `(ceil(seqlen_k / kBlockN), b, h)` (not deterministic) for the main one,
    block `kNThreads`, dynamic shared memory 0 / `kSmemSize1colblock` / `kSmemdQSize`, the BOOL_SWITCH chain
    for the template flags, and `nsplits = !params.deterministic ? 1 : gridDimx`.
  - `run_flash_bwd` (128-133) and `run_mha_bwd_hdim32` (135-157), which picks
    `Flash_bwd_kernel_traits<32, 128, 128, 8, 4, 4, 4, true, false, T>`.
  - `src/flash_bwd_hdim32_fp16_sm80.cu`: `run_mha_bwd_<cutlass::half_t, 32, false>`.
  - `flash_api.cpp`: `mha_bwd` (lines 807-1010), `set_params_dgrad` (180-260), `set_params_fprop` (44-178),
    `set_params_alibi` (351-368), `run_mha_bwd` (796-805).
  - `flash_attn/flash_attn_interface.py` `_flash_attn_backward` (lines 253-303): flash_attn_func's backward
    passes the forward's `rng_state`, makes dout/q/k/v/out contiguous, and lets mha_bwd allocate dq/dk/dv.
- Helpers from the same commit, copied into kernel.cu:
  - `src/kernel_traits.h` lines 13-46 (`Flash_kernel_traits`) and 161-342 (`Flash_bwd_kernel_traits`)
  - `src/flash.h` lines 20-189 (`Qkv_params`, `Flash_fwd_params`, `Flash_bwd_params`)
  - `src/block_info.h` lines 12-45 (`BlockInfo`)
  - `src/utils.h` lines 64-87 (`convert_relu2`), 91-160 (`MaxOp`, `SumOp`, `Allreduce`, `gemm`), 186-212
    (`convert_layout_acc_rowcol`, `convert_layout_acc_Aregs`), 228-236 (`convert_type`), 256-277
    (`convert_type_relu`) and 296-361 (`copy`)
  - `src/softmax.h` lines 65-92 (`scale_apply_exp2`)
  - `src/mask.h` lines 14-82 (`apply_mask`, `apply_mask_local`, `apply_mask_causal`)
  - `src/alibi.h` lines 17-73 (`Alibi`)
  - `src/dropout.h` lines 13-25 (`Dropout`: members and constructor)
  - `src/namespace_config.h` lines 56-58 (`FLASH_NAMESPACE` = `flash`)
- Reference semantics: the standard attention backward. `tests/test_flash_attn.py::attention_ref`
  differentiated by autograd, which is the FlashAttention-2 paper's Algorithm 2. See Spec.

## Instantiation

The upstream dispatch for this call is `run_mha_bwd_hdim32<cutlass::half_t, Is_causal=false>` on sm80. It
launches three kernels with `Kernel_traits = Flash_bwd_kernel_traits<32, 128, 128, 8, AtomLayoutMSdP 4,
AtomLayoutNdKV 4, AtomLayoutMdQ 4, Is_V_in_regs true, No_double_buffer false, cutlass::half_t>`:

1. `flash_bwd_dot_do_o_kernel<Clear_dQaccum=true, Kernel_traits>`
2. `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<Kernel_traits, Is_dropout=false, Is_causal=false,
   Is_local=false, Has_alibi=false, Is_even_MN=true, Is_even_K=true, Is_softcap=false>`, which runs
   `compute_dq_dk_dv_1colblock<..., Is_first=false, Is_last=false, Seq_parallel=true>`
3. `flash_bwd_convert_dq_kernel<Kernel_traits>` with `nsplits = 1`

This is the backward of `flash_attn_func(q, k, v)` for fp16 q/k/v with head_dim 32 and the defaults:
dropout_p = 0, causal = False, window (-1, -1), softcap = 0, no alibi, deterministic = False,
softmax_scale = head_dim ** -0.5.

- fp16: the kernel has no fp32 path (mha_bwd checks for fp16/bf16). fp16 is the first FP16_SWITCH branch.
- head_dim 32 is the smallest head dimension, so it has the smallest tiles.
- Kernel_traits: `run_mha_bwd_hdim32` takes `Is_V_in_regs = true` when
  `max_smem_per_block >= 104 KB && !Is_dropout` (A100: 163 KB), and also in the "96 KB" branch. So every
  non-dropout fp16 hdim32 backward on sm80 uses these traits.
- Derived constants:
  - kBlockKSmem = 32, kSwizzle = 2, kGmemElemsPerLoad = 8, kGmemThreadsPerRow = 4, kNThreads = 256.
  - kSmemSize1colblock = 24576 + max(16384, 8192 + 32768 + 32768) = 98304 bytes; kSmemdQSize = 8192.
  - MMA_N_SdP = 128 / 32 = 4.
- dropout_p = 0 gives p_dropout = 1, so Is_dropout is false. Not causal and no window gives Is_causal and
  Is_local false. softcap 0 gives Is_softcap false. No alibi gives Has_alibi false.
- Is_even_MN: cu_seqlens null, seqlen_q % 128 == seqlen_k % 128 == 0, kHeadDim <= 128, not local, no alibi.
  Is_even_K: d == kHeadDim.
- deterministic = False: grid_n.x = num_n_block, Clear_dQaccum = true, nsplits = 1, dq_accum_split_stride = 0.
- `run_flash_bwd` calls `run_flash_bwd_seqk_parallel` (FLASHATTENTION_DISABLE_BACKWARD is not defined). The
  older `compute_dq_dk_dv` / `flash_bwd_dq_dk_dv_loop_kernel` path is not launched at this commit, so it is
  not ported.

Host-side Params (set_params_dgrad / set_params_fprop with contiguous [1, 256, 1, 32] tensors):

- row/head stride 32 and batch stride 8192, for q, k, v, out, dout, dq, dk and dv
- seqlen_q = seqlen_k = 256 (rounded 256), d = d_rounded = 32, b = h = h_k = 1, h_h_k_ratio = 1
- scale_softmax = 0.176776692f, scale_softmax_log2 = float(0.176776692 * M_LOG2E) = 0.255034864f
- scale_softmax_rp_dropout = 0.176776692f
- p_dropout = 1, p_dropout_in_uint8_t = 255, rp_dropout = 1
- window -1 / -1, is_causal false, is_seqlens_k_cumulative true, deterministic false
- dq_accum_ptr = mha_bwd's `dq_accum` (torch::empty [1, 256, 1, 32] fp32)
- dsoftmax_sum = `softmax_d` (torch::empty [1, 1, 256] fp32), which mha_bwd returns (`return { dq, dk, dv, softmax_d };`,
  flash_api.cpp line 1014). It is an output of the op: kernel buffer ret3
- dk_accum_ptr = dv_accum_ptr = nullptr, alibi_slopes_ptr = nullptr
- rng_state = the forward's rng_state tensor (2 x int64; the forward writes it only with dropout)
- every other field zero (`params = {}`)

## Shapes

dout, q, k, v and out_ are [batch 1, seqlen 256, heads 1, head_dim 32] fp16. softmax_lse is [1, 1, 256]
fp32. dq, dk and dv (ret0, ret1, ret2) are [1, 256, 1, 32] fp16. softmax_d (ret3) is [b, h, seqlen_q_rounded] =
[1, 1, 256] fp32. dq_accum [1, 256, 1, 32] fp32 stays private: mha_bwd allocates it and never returns it.

- seqlen_q = 256 gives two 128-row m-blocks. That is grid 2 for launches 1 and 3, and two iterations of
  the m-block loop in each CTA of launch 2. So these all run: the sQ double-buffer ping-pong, the Q and
  dO prefetch (`m_block > m_block_min`), and the LSE / dPsum pointer advance.
- seqlen_k = 256 gives two 128-key n-blocks, so launch 2 has grid 2 and two CTAs atomically accumulate
  into the same dq_accum rows. With 128 there would be one CTA and no cross-block accumulation.
- b = h = 1 keeps blockIdx.y = blockIdx.z = 0, which is what upstream launches at these shapes. A lemma
  launch line is one-dimensional.
- All 8 warps own slices of every MMA: the 4 x 2 warp layout of each TiledMMA, MMA_M = 2, and
  MMA_N = 8 or 2.

Launches (in order): `flash_bwd_dot_do_o_kernel grid 2 block 256` (0 bytes of dynamic shared memory),
`flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel grid 2 block 256` (98304) and
`flash_bwd_convert_dq_kernel grid 2 block 256` (8192). A lemma launch line cannot state the dynamic shared
memory, so the header comment of kernel.cu gives it.

## Changes made while flattening (check against upstream)

kernel.cu is assembled from the upstream files by a script in the scratchpad (`d02/build.py`,
`d02/kernel_edits.py`, `d02/mock.h`, `d02/header.txt`, `d02/global.cu`). Each `// --- file lines a-b`
marker gives the source of the code under it. Within a slice, every edit is an exact, unique string
replacement, as listed below.

1. **Minimal declarations, not upstream code (rule 2).** These are blockers. The CuTe part is the fa2-fwd
   mock, extended for the backward. They cover:
   - CUDA built-ins Lemma's prelude lacks: `__shfl_xor_sync`, `exp2f`, `max(float, float)`, `abs(int)`,
     `atomicAdd(float *, float)`, `float2`.
   - CUTLASS: `half_t`, `bfloat16_t` (storage only), `Array`, `NumericArrayConverter`.
   - CuTe:
     - integer constants `C`/`Int`/`_0.._32`, `Underscore _`, `tuple`/`Shape`/`Stride`/`Tile`
     - `Layout`, `ComposedLayout`, `Swizzle`, `GenRowMajor`
     - pointer and engine types, and `Tensor` (CTAD, `data()`, `layout()`, slicing / element
       `operator()`)
     - `size<>`, `get<>`, `shape`, `make_*`, `make_tile`, `composition`, `tile_to_shape`,
       `get_nonswizzle_portion`, `logical_divide`, `make_identity_tensor`, `make_fragment_like`,
       `make_tensor_like`, `recast`
     - MMA atoms (`MMA_Traits::Shape_MNK`), and `TiledMMA` (`AtomShape_MNK`, `tile_size_mnk<I>()`,
       `get_layoutB_TV()`, `get_layoutC_TV()`) with its thread slices and `partition_fragment_A/B/C`,
       `partition_C`
     - copy atoms, `TiledCopy`, `ThrCopy` partitions and retiles, `make_tiled_copy{,_A,_B,_C,_impl}`
     - `copy`, `clear`, `gemm`, `cp_async_fence`, `cp_async_wait<N>` and `ceil_div`
   - The macros `__host__` and `CUTE_HOST_DEVICE`.

   Library functions are declared without bodies, except where the kernel needs a compile-time value from
   them: `size<>` of a static shape, `get<>` of a static tuple, `tile_size_mnk<I>()` and `ceil_div`.
   To make `decltype(size(...))::value` compile where the kernel uses it, these carry static shapes:
   - `convert_type`'s `numel`
   - `lse`'s `Shape<Int<decltype(size(taccScS_row))::value>>`
   - `dot_do_o`'s reshape

   These static shapes, all computed by hand from CuTe's semantics:
   - Accumulator fragments `partition_fragment_C`: (4, 2, 2) for 128 x 32 and (4, 2, 8) for 128 x 128.
   - The C partition of the 128 x 128 identity tensor: (4, 2, 8).
   - `logical_divide(Tensor (4, M, N), Shape<_2>)` = ((2, 2), M, N).
   - The partition of a static (M, N) tile by a `make_tiled_copy(atom, (TM, TN) threads, (VM, VN)
     values)` copy: (VM*VN, M/(TM*VM), N/(TN*VN)). That gives (8, 2, 1) for the gmem Q/K/V/dO/dQ/dKV
     copies, (4, 4, 1) for dQaccum and (1, 16, 1) for dQaccum atomics.
   - Slices keep the modes they index with `_`.
   - `get<I>` of a static layout and `make_layout` of layouts concatenate modes.

   Everything else is Opaque. The real CuTe layout algebra (swizzles, TV layouts, the warp-contiguous
   tilers) is not in the file.
2. **`#include`s:** `<cstdint> <cstdlib> <cmath> <tuple> <type_traits> <algorithm>` (inherited from the
   fa2-fwd mock). Upstream gets these through its own headers and CUTLASS.
3. **`#if` resolved for sm80 (rule 1):**
   - kernel_traits.h: `Element = elem_type`, `Has_cp_async = true`, the SM80 `MMA_Atom_Arch`, and the
     SM75 ldmatrix copy atoms.
   - utils.h: `convert_relu2` (the whole block is under `__CUDA_ARCH__ >= 800`, so the `#if` / `#endif`
     lines were dropped). `convert_type_relu` keeps the `>= 800` branch (recast to float2, `convert_relu2`)
     and drops the `#else` branch (convert_type + relu_).
   - softmax.h `scale_apply_exp2`: `UNFUSE_FMA` (set by PyTorch builds, not FlashAttention) is not
     defined, so the `#else` branch is kept.
   - launch template: `ARCH_SUPPORTS_FLASH` is defined.
4. **Assertions removed (rule 5):** all 44 single-line `static_assert` / `CUTE_STATIC_ASSERT_V`, which
   the mock cannot evaluate. That is 8 in kernel_traits.h, 20 in utils.h, 3 in softmax.h, 2 in mask.h,
   1 in alibi.h, 4 in flash_bwd_preprocess_kernel.h and 6 in flash_bwd_kernel.h. The scratchpad file
   `d02/asserts_removed.txt` lists each one. In the launch template,
   `static_assert(!(Is_causal && Is_local))` went with the instantiation (item 8).
5. **Helper templates kept as templates:**
   - dot_do_o, gemm, copy, convert_layout_*, convert_type(_relu), scale_apply_exp2, apply_mask*,
     Allreduce, BlockInfo, Alibi, and the two make_tiled_copy_*_warpcontiguousN helpers.
   - They keep their template headers and bodies verbatim (apart from items 3-4), because their other
     parameters are CuTe types only the library can name. `convert_layout_acc_Aregs` keeps its
     `if constexpr`, which selects `mma_shape_K == 16`.
6. **Not copied (unused):** relu2, relu_, convert_layout_acc_dropout, gemm_rs, copy_w_min_idx,
   apply_softcap, calculate_dtanh, cp_async_wait in utils.h (the backward calls CuTe's
   `cute::cp_async_wait`), the softmax reductions and Softmax, Mask, apply_mask_causal_w_idx, philox.cuh,
   clear_dKVaccum, convert_dKV, compute_dq_dk_dv and the other launch functions. `Dropout` is copied with
   its members and constructor only. Its `apply_dropout` is called only in the `if constexpr (Is_dropout)`
   block removed in item 7.
7. **compute_dq_dk_dv_1colblock instantiated (rule 1).** The template header was dropped, and
   `const Params &params` became `const Flash_bwd_params &params`. At the top of the body the template
   arguments are constants with the same names: `using Kernel_traits = Flash_bwd_kernel_traits<32, 128,
   128, 8, 4, 4, 4, true, false, cutlass::half_t>;`, `constexpr bool Is_dropout = false; ... Is_first =
   false; Is_last = false; Seq_parallel = true;` and `using Params = Flash_bwd_params;`. These `if constexpr`
   statements are false and were removed:
   - `if constexpr (Is_softcap) { apply_softcap(...) }`
   - `if constexpr (Is_softcap) { calculate_dtanh(...) }`
   - `if constexpr (Is_dropout) { ... apply_dropout ... }` (10 lines, including a static_assert)
   - `if constexpr (Is_softcap) { scaled_ds *= dtanh(mi, ni); }`

   **Plain `if`s on template constants are KEPT, unlike in fa2-fwd.** Rule 5 allows removing them, but
   keeping them is the smaller change. The lifter must fold these constant conditions:
   - `if (Is_local)`, `if (!Is_even_K)`
   - the early exit `if ((Is_local || !Is_even_MN) && m_block < m_block_min) {...}`
   - `if (!Is_first) ... else`, `if (Is_first)` (twice)
   - `if (Has_alibi)`, the mask chain `if (!Is_causal && !Is_local) ... else if (Is_causal) ... else if
     (Is_local)`
   - `if (Is_first || Seq_parallel) ... else`, `if (!Is_last) ... else`, `if (!Seq_parallel) ... else`,
     `if (Is_last)` (twice)
   - `if (Is_dropout)`
   - the ternary `!Is_dropout ? convert_type : convert_type_relu`

   They are why mask.h, alibi.h, convert_type_relu and convert_relu2 are copied.
8. **The other functions instantiated (rule 1), the same way:**
   - `compute_dq_dk_dv_seqk_parallel`: constants for its 8 template arguments. Its call
     `compute_dq_dk_dv_1colblock<Kernel_traits, ..., false, false, /*Seq_parallel=*/true>(params, ...)` lost
     its template argument list.
   - `compute_dot_do_o`: `Clear_dQaccum = true`, Kernel_traits, Params.
   - `convert_dQ`: Kernel_traits, Params.
   - The three `__global__` kernels: template headers dropped. `KERNEL_PARAM_MODIFIER`
     (`__grid_constant__`) and `static_assert(!(Is_causal && Is_local))` gone. The calls to
     `compute_dot_do_o<Clear_dQaccum, Kernel_traits>`, `compute_dq_dk_dv_seqk_parallel<...>` and
     `convert_dQ<Kernel_traits>` lost their template argument lists.
9. **Kernel parameters (rules 3 and 5, stretched; same precedent as fa2-fwd / cutlass-gemm).** Upstream,
   each kernel takes `const Flash_bwd_params params`. Here:
   - Each kernel takes the twelve buffers the struct points to, named after the spec:
     `dout, q, k, v, out_, softmax_lse, rng_state, ret0 (dq), ret1 (dk), ret2 (dv), dq_accum, ret3 (softmax_d)`.
     (`params.dsoftmax_sum = ret3;` the struct member keeps its upstream name.)
     The spec's `out` is called `out_` because Lemma renames that input when tracing.
   - Each kernel fills a local `Flash_bwd_params params` through one non-upstream `__device__` helper,
     `lemma_host_params`. It holds exactly the assignments set_params_fprop / set_params_dgrad / mha_bwd /
     set_params_alibi make for this call (values above).
   - `flash_bwd_convert_dq_kernel`'s scalar parameter `nsplits` became `const int nsplits = 1;` at the top
     of its body (rule 3).
   - Deviations from the host:
     - The pointers are `const_cast` of the parameters. Upstream uses `data_ptr()` of at::Half / float
       tensors, which the kernels read as `cutlass::half_t*` / `float*`.
     - `philox_args` stays zero, as in mha_bwd when rng_state is given.
   - The three kernels sit inside `namespace flash`, as upstream.
10. **Lemma lines added (rule 4):**
    - `// lemma: shape` for all 12 buffers
    - three `// lemma: launch` lines, in upstream order
    - a comment giving each launch's dynamic shared memory

Nothing else changed. These are verbatim:
- comments and `#pragma unroll`s
- loop structure: the reverse m-block loop, and the n-block loop strided by gridDim.x
- indexing and the pointer advances
- every `__syncthreads()`, cp.async fence and wait
- the sQ double-buffer ping-pong and the atomicAdd into dq_accum
- the exp2 / M_LOG2E arithmetic and the scale multiplications

The file parses and type-checks with clang 18 as C++17:
`-x cuda --cuda-device-only -nocudainc -nocudalib -std=c++17 -Xclang -fnative-half-arguments-and-returns`,
plus Lemma's prelude. A probe with extra static_asserts (scratchpad only) checked the mock's static shapes:
- size(lse) = 4, size(tdQgdQaccum) = 16, tdOgdO = (8, 2, ...), size(acc_dk) = 16
- MMA_N_SdP = 4
- kSmemSize1colblock = 98304, kSmemdQSize = 8192

## Spec

`spec.py` is written from the definition: the attention backward given the saved forward outputs. That is
`flash_attn_gpu.bwd(dout, q, k, v, out, softmax_lse, ..., rng_state)`:

    P  = exp(scale * q k^T - lse)
    dV = P^T dout
    dP = dout v^T
    D  = rowsum(dout * out)
    dS = P * (dP - D)
    dQ = scale * dS k
    dK = scale * dS^T q

These hold per batch and head, with einsum over the [b, s, h, d] layout. `scale = 0.176776692` is the fp32
value that reaches the kernel as `scale_softmax` / `scale_softmax_rp_dropout`. The function takes
`rng_state` (as the op does) but does not use it, so the traced spec drops it. It returns
(dq, dk, dv, softmax_d) as ret0, ret1, ret2, ret3, matching mha_bwd's `{dq, dk, dv, softmax_d}`.
softmax_d = D * p_dropout with p_dropout = 1 - dropout_p = 1, laid out [b, h, seqlen_q_rounded]; with
seqlen_q = 256 there are no padding rows.

Spec gaps and semantic caveats:

- **exp2 and the pre-multiplied log2(e) constant.** The kernel computes
  `P = exp2f(S * scale_softmax_log2 - lse * float(M_LOG2E))`. Over the reals that is
  `exp(S * 0.255034864 * ln 2 - lse * fl32(log2 e) * ln 2)`. These constants differ from the spec's
  `exp(0.176776692 * S - lse)`: the product with the scale differs by about 4.6e-9, and the lse factor by
  `fl32(log2 e) * ln 2 - 1`, about -1.3e-8. The dS -> dQ/dK scale uses scale_softmax exactly.
  - An exact real-arithmetic proof needs Lemma to have `exp2` (or `exp` with a ln 2 factor), and to treat
    M_LOG2E and the host-rounded products as the constants they are.
  - Lemma's spec side has `exp` and `log` but no `exp2`/`log2`, and its literals are rationals.
- **Unused input.** The kernel reads `params.rng_state[0]` and `[1]` unconditionally (the Dropout
  constructor), but the values are dead without dropout. The traced spec drops unused inputs. So to Lemma,
  `rng_state` is private memory that no launch writes before it is read. Lemma cannot express "an input
  the operation takes and ignores", and it cannot express an int64 input.
- fp16 inputs/outputs are read as reals. So are these conversions: fp32 -> fp16 of P and dS before their
  GEMMs (`convert_type<Element>`), of dK/dV/dQ before the stores, and fp16 -> fp32 of dO/O in dot_do_o.
  That rounding is not modelled.
- The atomicAdd accumulation of dQ across n-block CTAs is order-nondeterministic in floating point. Over
  the reals it is a sum, which is the spec's `sum_j`.
- `max(mi) == -INFINITY ? 0.f : ...` in scale_apply_exp2 (lse is finite here), and the dead INFINITY /
  -INFINITY paths: Lemma has no float special values.

Numerical check: the front end refuses the kernel, so the lifted candidate could not be evaluated. As a
check on my reading only, I wrote a float64 numpy model of what this instantiation computes, in the
scratchpad (`d02/numcheck.py`):
- D = rowsum(dO * O)
- two CTAs, each over the m-blocks 1 then 0: exp2 with scale_softmax_log2 and lse * log2e, dS = P(dP - D),
  dV += P^T dO, dQaccum += dS K (atomic), dK += dS^T Q
- dK *= scale, dQ = dQaccum * scale

The spec, traced and run with `lemma.core.run` (float32), was evaluated on random q/k/v/dout with out and
lse from a genuine forward. The two agree to 4.1e-7 (dq), 3.2e-7 (dk) and 3.2e-7 (dv) absolute, with
outputs of magnitude about 0.6. That is float32 noise in the interpreter, plus the scale-constant
mismatch above.

## Baseline verdict

`python benchmarks/production/run.py d02_flash_attn2_bwd -v --timeout 300`: **refused, 0.2 s, stage front-end**:

    candidate rejected by the front-end: no backslashes (line continuations)

The cause is the `"\n"` in `convert_relu2`'s inline PTX strings (`"cvt.rn.relu.f16x2.f32 %0, %1, %2;\n"`).
Upstream comments with `printf("...\n")` also contain backslashes.

Probes, on scratch copies only (never this kernel.cu). Each step removed one construct and reran:

1. All comments removed: still `no backslashes` (the asm strings).
2. asm removed: `` `#define __host__` redefines a reserved name ``.
3. Preprocessor lines removed, `__host__` / `CUTE_HOST_DEVICE` / `FLASH_NAMESPACE` expanded:
   `the name '__shfl_xor_sync' is reserved`.
4. `__shfl_xor_sync`, `__restrict__` renamed or removed: `the name '__attribute__' is reserved` (the
   float2 mock).
5. That removed: `clang: unknown type name 'uint64_t'` (no standard headers).

Beyond this lie the same walls as fa2-fwd and cutlass-gemm: C++14 vs C++17, and a reader that takes only
free functions at the top level, not namespaces, classes or templates.

## Blockers (whole kernel)

In the flattened text:

1. **Inline PTX**: `convert_relu2<half_t>` / `<bfloat16_t>` are `asm volatile("cvt.rn.relu.f16x2.f32 ...")`.
   They are reachable through the `convert_type_relu` arm of `!Is_dropout ? convert_type : convert_type_relu`,
   which is instantiated but not taken. Inside the opaque CuTe calls there is more:
   - `cp.async.cg.shared.global` (Q/K/V/dO loads)
   - `cp.async.commit_group` (`cp_async_fence`)
   - `cp.async.wait_group` / `wait_all` (`cute::cp_async_wait<0/1>`)
   - `ldmatrix.sync.aligned.x4[.trans].m8n8.shared.b16`
   - `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
2. **Tensor cores / async copy**: five GEMMs per m-block iteration, all `cute::gemm` over SM80_16x8x16 mma
   atoms in the `FLASH_NAMESPACE::gemm` wrapper:
   - S = Q K^T, dP = dO V^T (V held in registers, `B_in_regs = Is_V_in_regs`)
   - dV += P^T dO, dQ = dS K, dK += dS^T Q (from transposed, non-swizzled smem views via ldmatrix.trans)

   Q, dO, K and V reach shared memory by cp.async in a software pipeline. sQ is double-buffered, and the
   next Q tile is prefetched while the current one is used. The next dO tile is loaded after the dV GEMM.
   V goes smem -> registers once, after `cp_async_wait<1>`. Lemma would need a semantics for asynchronous
   copies and their commit/wait groups.
3. **Atomics**: `atomicAdd(&tdQgdQaccum(i), acc_dq(i))`. The CTAs of different n-blocks add their
   partial dQ into the same dq_accum rows. Launch 1 zeroes dq_accum (`clear` + `cute::copy`), and launch 3
   reads it back, scales it and converts it. Lemma would need commutative cross-block accumulation (a sum
   over n_block split across CTAs). Its rules currently say a multi-block launch writes each element once.
4. **Warp shuffles**: `Allreduce<4>::run` in dot_do_o does `__shfl_xor_sync(uint32_t(-1), x, 2)` then `(..., 1)`.
   It sums the 4 lanes that hold one row's 32 columns of dO * O.
5. **Library calls (CuTe/CUTLASS) left opaque**: the whole data movement and all GEMMs.
   - make_tensor / partition_* / retile_* / cute::copy / cute::gemm / clear / make_identity_tensor
   - logical_divide / make_layout / recast (register re-layouts)
   - make_tiled_copy_impl with `get_layoutB_TV` / `get_layoutC_TV` and the warp-contiguous tilers
   - TiledMMA::tile_size_mnk
   - cutlass::NumericArrayConverter: fp32 -> fp16 for P, dS, dQ, dK and dV; fp16 -> fp32 for dO and O

   Lemma would need the CuTe layout algebra or contracts for these calls.
6. **Dynamic shared memory**: `extern __shared__ char smem_[]`.
   - Main kernel, 98304 bytes, reinterpreted as fp16 and carved into sQ (two buffers), sdO, sK, sV, sdS,
     sP and sdQ, plus transposed and NoSwizzle views:
     - sdS aliases sV (Is_V_in_regs).
     - sdQ aliases sP.
     - The epilogue's sdK / sdV alias sK / sV.
   - convert_dQ: 8192 bytes for sdQ.
   - The launch line has no dynamic-smem size.
7. **Swizzled layouts / bitwise addressing**: `Swizzle<2, 3, 3>` on the Q/dO/K/V/dK/dV/dQ smem tiles and
   `Swizzle<3, 3, 3>` on P/dS (XOR of address bits inside the CuTe layouts). The transposed operands use
   `get_nonswizzle_portion`.
8. **Narrow / reinterpreted types**:
   - `cutlass::half_t` buffers via `reinterpret_cast<Element *>(void *)`
   - `uint8_t p_dropout_in_uint8_t`, `uint64_t *rng_state`, `unsigned long long` Dropout members
   - `int64_t` strides (`index_t`), `128ll * bidb`
   - `reinterpret_cast<const cutlass::Array<...>*>(tensor.data())` in convert_type
   - `uint32_t` / `float2` / `reinterpret_cast<const uint32_t&>` in convert_type_relu / convert_relu2
9. **Addresses and control from the parameter struct**: every pointer and stride comes from
   `params.*`. Values read from it decide control flow:
   - BlockInfo reads `cu_seqlens_q/k`, `leftpad_k`, `seqused_k` and `knew_ptr` when non-null.
   - Early returns: `n_block * kBlockN >= actual_seqlen_k` and `m_block * kBlockM >= actual_seqlen_q`.
   - `m_block_max` comes from actual_seqlen_q.
   - The n-block loop is `for (n_block = blockIdx.x; n_block < ceil(params.seqlen_k / kBlockN); n_block += gridDim.x)`.
   - `if ((!Is_first && !Seq_parallel) || params.deterministic) { __syncthreads(); }` is a barrier under
     a runtime (uniform) branch.
   - `alibi_slopes_ptr` is read under a condition.
   - `params.rng_state[0], [1]` are read for the Dropout constructor.

   At these shapes they are constants, but they reach the code through the struct.
10. **Loop structure the prover does not follow yet**:
    - The m-block loop runs in reverse (`for (; m_block >= m_block_min; --m_block)`) with struct-derived bounds.
    - `__syncthreads()` appears inside branches of the loop body: `if (!Double_buffer && m_block > m_block_min)`
      and `if (Is_last)`, both dead here but present.
    - The loop carries pointers across iterations: the sQ ping-pong `tQsQ.data() += ±size(sQ)`, and
      `tSsQ`, `tdKsQt`, `tQgQ`, `tdOgdO`, `gLSE`, `gdPsum` and `tdQgdQaccum` advanced each iteration.
      Lemma refuses integers and pointers carried in loops.
    - The accumulators acc_dk / acc_dv are register fragments carried across iterations (sums over m-blocks).
    - lse / dP_sum are reloaded at the end of each iteration for the next one.
    - The outer n-block loop is strided by gridDim.x.
11. **Multi-launch reduction**: dQ = scale * sum over n-blocks (atomics in launch 2, then the conversion in
    launch 3). D = rowsum(dO * O) is computed in launch 1 into the output ret3 (softmax_d) and read back in
    launch 2; dq_accum is a private buffer zeroed in launch 1, atomically accumulated in launch 2 and read in
    launch 3. Lemma needs to read an output written by one launch and read by a later one, and the private
    buffer combined with atomics.
12. **exp2f and the M_LOG2E / scale_log2 constants** (see Spec): a spec gap for exact real equality.
13. **NaN/inf**: `max(mi) == -INFINITY ? 0.f : ...` (taken with lse), and the dead `INFINITY` lse fill
    and `-INFINITY` masks. Lemma has no float special values.
14. **C++ front end**:
    - namespaces (`flash`, `cute`, `cutlass`) and `using namespace cute`
    - class templates with static constexpr members and inheritance (Flash_bwd_kernel_traits,
      Alibi<Is_causal>, BlockInfo<Varlen>, Allreduce<N> with recursion and specialization)
    - struct inheritance (Flash_bwd_params : Flash_fwd_params : Qkv_params), and a struct passed by reference
    - member templates called with `.template`, CTAD (`Tensor x = ...`, `const BlockInfo binfo(...)`),
      `auto` / `decltype`
    - a lambda (`pointwise_mult`), `std::conditional_t`, `if constexpr`, `[[maybe_unused]]`
    - constructors with member-initializer lists
    - `std::max` / `std::min`, `#include`s, `__restrict__`, `__host__`
    - C++17 (Lemma parses `-std=c++14`)
15. **Dead-but-present code** (kept, see change 7). Lemma must fold constant template conditions and show
    these inert:
    - the local / uneven early-exit block
    - the Is_first register-dO path with its dot_do_o call
    - the Is_last dQ write-out
    - alibi and masking
    - the Seq_parallel `else` copy
    - Dropout construction (which reads rng_state)
16. **Output staging**: dK/dV go registers -> swizzled smem (aliasing sK/sV) -> 128-bit vector copies to
    gmem. dQ in convert_dQ goes the same way through sdQ.

What a full inlining of the opaque calls would expose in this instantiation:
- 16-byte cp.async gmem -> smem copies (8 fp16 per thread, 4 threads per 32-element row, 64 rows per pass)
  with an XOR swizzle.
- ldmatrix x4 and x4.trans into m16n8k16 fp16 fragments.
- fp32 accumulators (4, 2, 8) for S/dP and (4, 2, 2) for dK/dV/dQ.
- The fp32 -> fp16 repack of P/dS into smem through a warp-contiguous C tiler.
- 16 per-thread scalar float atomicAdds (1 value x 16 rows) into dq_accum.

## Review fixes

- Adversarial review: "the spec leaves out softmax_d". Checked against the pinned flash_api.cpp: mha_bwd
  allocates `softmax_d = torch::empty({batch_size, num_heads, seqlen_q_rounded}, fp32)` (line 927), passes it as
  dsoftmax_sum_d to set_params_dgrad (line 968; set_params_dgrad stores `params.dsoftmax_sum = dsoftmax_sum_d`,
  line 257), and returns `{ dq, dk, dv, softmax_d }` (line 1014); flash_attn_interface.py's _flash_attn_backward
  also returns softmax_d. Accepted. spec.py now returns D as a fourth output (ret3, [1, 1, 256]); in kernel.cu
  the buffer parameter dsoftmax_sum was alpha-renamed to ret3 (rule 3) in lemma_host_params and the three
  `__global__` kernels, with a `// lemma: shape ret3 1 1 256` line. No kernel code changed.
- Re-run after the fix: still `refused` at the front end, "candidate rejected by the front-end: no backslashes
  (line continuations)" (0.2 s). The traced spec has `output ret0, ret1, ret2, ret3`.

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked on the CUTLASS / CuTe headers.

As written: `catastrophic error: cannot open source file "cstdint"`. With the host includes replaced by typedefs
in a scratch copy, the next errors are mechanical (redeclarations of NVRTC built-ins in the mock block:
`__shfl_xor_sync` "redefinition of default argument", `float2` "already been defined"; and `std::tuple_element_t`,
`std::false_type`, `std::disjunction`, `std::enable_if_t` missing once `<tuple>` / `<type_traits>` are gone,
which `<cuda/std/tuple>` / `<cuda/std/type_traits>` would supply). Behind them the mock `namespace cutlass`
(line 80) and `namespace cute` (lines 93-485, including `TiledMma` and `TiledCopy`), which the kernel is
written in, are declarations without bodies; that is the part only the real CuTe / CUTLASS headers can replace.
The ptxas stage was not reached in the scratch run (the mechanical errors come first).

No change was made to kernel.cu or meta.json: the mechanical fixes (typedefs for the fixed-width integers,
libcu++ headers instead of the host ones, deleting redeclarations of NVRTC built-ins) would not make the text
accepted, and the real CUTLASS / CuTe headers are not on the gate's include path
(`nvrtc_check.py --where` lists the CUDA toolkit runtime headers and CCCL only; CUTLASS and CuTe are separate
header-only packages, neither is installed here).
