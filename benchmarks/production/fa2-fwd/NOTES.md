# fa2-fwd

## Provenance

All files come from Dao-AILab/flash-attention @ c3d14b2d2a112236824c13106848dbfb73d10087 (BSD-3-Clause),
under `csrc/flash_attn/`. Raw copies are in the session scratchpad (`upstream/fa2-fwd/`), not in the repo.

- Kernel body: `src/flash_fwd_kernel.h`
  - lines 32-54: `get_lse_tile`
  - lines 56-503: `compute_attn_1rowblock` (the pinned range)
  - lines 1087-1104: `compute_attn`, which reads blockIdx and calls compute_attn_1rowblock
- Entry point: `src/flash_fwd_launch_template.h` lines 28-40, `DEFINE_FLASH_FORWARD_KERNEL(flash_fwd_kernel, ...)`,
  with `ARCH_SUPPORTS_FLASH` (sm80).
- Host launcher and dispatch:
  - `run_flash_fwd` (same file, lines 54-100): grid `(ceil(seqlen_q / kBlockM), b, h)`, block `kNThreads`,
    dynamic shared memory `kSmemSize`. It also holds the BOOL_SWITCH chain that sets the template flags.
  - `run_mha_fwd_hdim32` (lines 196-203) picks `Flash_fwd_kernel_traits<32, 128, 128, 4, false, false, T>`.
  - `flash_api.cpp`: `mha_fwd` (from line 371), `set_params_fprop` (lines 44-178), `set_params_splitkv`
    (lines 319-349) with `num_splits_heuristic` (282-317), `set_params_alibi`, and `run_mha_fwd` (262-274),
    which uses the non-split kernel when num_splits <= 1.
- Helpers from the same commit, copied into kernel.cu:
  - `src/kernel_traits.h` lines 13-159 (`Flash_kernel_traits`, `Flash_fwd_kernel_traits`)
  - `src/flash.h` lines 20-147 (`Qkv_params`, `Flash_fwd_params`)
  - `src/block_info.h` lines 12-45 (`BlockInfo`)
  - `src/utils.h` lines 91-131 (`MaxOp`, `SumOp`, `Allreduce`), 135-212 (`gemm`, `gemm_rs`,
    `convert_layout_acc_rowcol`, `convert_layout_acc_Aregs`), 228-236
    (`convert_type`) and 281-361 (`cp_async_wait`, `copy`)
  - `src/softmax.h` lines 23-92 (`thread_reduce_`, `quad_allreduce_`, `reduce_`, `reduce_max`, `reduce_sum`,
    `scale_apply_exp2`) and 126-187 (`Softmax`)
  - `src/mask.h` lines 111-212 (`Mask`)
  - `src/dropout.h` lines 13-25 (`Dropout`: members and constructor)
  - `src/namespace_config.h` lines 52-54 (`FLASH_NAMESPACE` = `flash`)
- Reference semantics: `tests/test_flash_attn.py::attention_ref`, i.e.
  `softmax(einsum("bthd,bshd->bhts", q * scale, k)) @ v`. The softmax_lse output is the log-sum-exp of
  the same scaled scores.

## Instantiation

The kernel is `flash_fwd_kernel<Flash_fwd_kernel_traits<32, 128, 128, 4, false, false, cutlass::half_t>,
Is_dropout=false, Is_causal=false, Is_local=false, Has_alibi=false, Is_even_MN=true, Is_even_K=true,
Is_softcap=false, Return_softmax=false>`, compiled for sm80. This is what `flash_attn_func(q, k, v)` launches
for fp16 q/k/v with head_dim 32 and the defaults: dropout_p = 0, causal = False, window (-1, -1),
softcap = 0, no alibi, softmax_scale = head_dim ** -0.5.

- fp16: the kernel has no fp32 path (mha_fwd checks for fp16/bf16). fp16 is the first FP16_SWITCH branch.
- head_dim 32 is the smallest head dimension, so it has the smallest tiles: kBlockM = kBlockN = 128,
  4 warps, kBlockKSmem = 32, kSwizzle = 2, 24576 bytes of shared memory.
- dropout_p = 0 gives params.p_dropout = 1, so `DROPOUT_SWITCH(p_dropout < 1.f)` makes Is_dropout false.
  It also makes `return_softmax` false (p_ptr = nullptr), so Return_softmax is false.
- Not causal and no window, so Is_causal and Is_local are false. softcap 0 gives Is_softcap false.
  No alibi gives Has_alibi false.
- seqlen_q % 128 == 0, seqlen_k % 128 == 0, no cu_seqlens / leftpad / seqused_k, and kHeadDim <= 128, so
  Is_even_MN is true. d == kHeadDim, so Is_even_K is true.
- The split-KV kernel is not used. With hdim <= 64, set_params_splitkv uses block_n = 256, so
  num_n_blocks = ceil(256 / 256) = 1. Then `max_splits = min(128, SMs, 1) = 1` and num_splits = 1, and
  run_mha_fwd calls run_mha_fwd_ (the kernel here). seqlenq_ngroups_swapped is false (seqlen_q != 1).

Host-side Params (set_params_fprop with contiguous [1, 256, 1, 32] tensors):

- row/head stride 32, batch stride 8192
- seqlen_q = seqlen_k = 256 (rounded: 256), d = d_rounded = 32, b = h = h_k = 1, h_h_k_ratio = 1
- scale_softmax = 0.176776692f, scale_softmax_log2 = float(0.176776692 * M_LOG2E) = 0.255034864f
- p_dropout = 1, p_dropout_in_uint8_t = 255, rp_dropout = 1
- window -1 / -1, is_seqlens_k_cumulative = true, every other field zero (`params = {}`)

## Shapes

q, k, v and out (ret0) are [batch 1, seqlen 256, heads 1, head_dim 32]; softmax_lse (ret1) is [1, 1, 256].

- seqlen_q = 256 gives two 128-row m-blocks, so grid (2, 1, 1). Upstream uses several CTAs, and this keeps
  the grid one-dimensional, which is the only form a lemma launch line has. b = h = 1 keep
  blockIdx.y = blockIdx.z = 0, which is what upstream launches at these shapes.
- seqlen_k = 256 gives two 128-key n-blocks. The kernel walks them in reverse: one "masking" iteration
  (n_masking_steps = 1, which also loads the first V tile with Clear_OOB_MN) and one iteration of the
  unmasked loop. So both loops, the K prefetch, the online-softmax rescale (Is_first = false) and the
  final normalisation all run. With seqlen_k = 128 the second loop would not run at all.
- head_dim 32 is the smallest instantiated head dimension. All 4 warps own 16-row slices of each
  64-row MMA tile (MMA_M = 2).

Launch: `grid 2 block 128`, plus 24576 bytes of dynamic shared memory. A lemma launch line cannot state
the dynamic shared memory, so a comment in kernel.cu gives it.

## Changes made while flattening (check against upstream)

kernel.cu is assembled from the upstream files by a script (scratchpad `fa2/build.py` and
`kernel_edits.py`). Each `// --- file lines a-b` marker gives the source of the code under it. Within a
slice, every edit is an exact, unique string replacement, as listed below.

1. **Minimal declarations, not upstream code (rule 2).** These are blockers. They cover:
   - CUDA built-ins Lemma's prelude lacks: `__shfl_xor_sync`, `exp2f`, `__logf`, `max(float, float)`,
     `abs(int)`.
   - PyTorch: `at::PhiloxCudaState` (data members) and `at::cuda::philox::unpack`, declared with no body.
   - CUTLASS: `half_t`, `bfloat16_t` (storage only), `Array`, `NumericArrayConverter`.
   - CuTe: integer constants `C`/`Int`/`_0.._16`, `Underscore _`, `tuple`/`Shape`/`Stride`/`Tile`,
     `Layout`, `ComposedLayout`, `Swizzle`, `GenRowMajor`, pointer and engine types, `Tensor` (CTAD,
     `data()`, `layout()`, slicing / element `operator()`), `size<>`, `get<>`, `shape`, `make_*`,
     `composition`, `tile_to_shape`, `get_nonswizzle_portion`, `logical_divide`, `local_tile`,
     `make_identity_tensor`, `make_fragment_like`, MMA atoms / `MMA_Traits::Shape_MNK`, `TiledMMA` /
     thread slices / `partition_fragment_A/B/C` / `partition_C`, copy atoms / `TiledCopy` / `ThrCopy`
     partitions and retiles, `copy`, `clear`, `gemm`, `cp_async_fence` and `ceil_div`.
   - The macros `__host__` and `CUTE_HOST_DEVICE`.

   Library functions are declared without bodies, with these exceptions. `size<>` of a static shape,
   `get<>` of a static tuple and `ceil_div` have one-line bodies, because the kernel uses them as
   compile-time constants (`Softmax<2 * size<1>(acc_o)>`, `numel` in convert_type, `kSmemQSize`,
   `mma_shape_K`). The two `partition_fragment_C` overloads state the accumulator shapes of this
   TiledMMA, which I computed by hand: (4, 2, 4) for 128 x 32 and (4, 2, 16) for 128 x 128. These are
   all mocks: the real CuTe layout algebra (swizzles, thread-value partitions, ldmatrix/mma register
   layouts) is not in the file.
2. **`#include`s:** `<cstdint> <cstdlib> <cmath> <tuple> <type_traits> <algorithm>` for `int64_t`,
   `std::tuple`/`std::get`, `INFINITY`/`M_LOG2E`, `std::conditional_t`/`is_same_v` and `std::max/min`.
   Upstream gets these through its own headers and CUTLASS.
3. **`#if` resolved for sm80 (rule 1):**
   - kernel_traits.h: `Element = elem_type`, `Has_cp_async = true`, the SM80 `MMA_Atom_Arch`, and the
     SM75 ldmatrix copy atoms.
   - utils.h `cp_async_wait`: `CUTE_ARCH_CP_ASYNC_SM80_ENABLED` is defined, so the inline-PTX
     `cp.async.wait_group` stays.
   - softmax.h `scale_apply_exp2`: `UNFUSE_FMA` (set by PyTorch builds, not FlashAttention) is not
     defined, so the `#else` branch is kept.
   - flash_fwd_kernel.h: `FLASHATTENTION_DISABLE_DROPOUT` is not defined, so the
     `at::cuda::philox::unpack` branch is kept.
   - launch template: `ARCH_SUPPORTS_FLASH` is defined.
4. **Assertions removed (rule 5):** every `static_assert` and `CUTE_STATIC_ASSERT_V`. That is 3 in
   kernel_traits.h, 9 in gemm/gemm_rs, 5 in the convert_layout helpers, 6 in copy, 10 in softmax.h,
   3 in Mask::apply_mask, 2 in compute_attn_1rowblock (the `CUTE_STATIC_ASSERT_V` in the removed
   Share_Q_K_smem blocks went with them) and `static_assert(!(Is_causal && Is_local))` in
   flash_fwd_kernel. The mock cannot evaluate most of them.
5. **Helper templates kept as templates.** gemm, gemm_rs, convert_layout_*, convert_type, copy, the
   reductions, Softmax, Mask, BlockInfo and get_lse_tile keep their template headers and bodies verbatim
   (apart from items 3-4). Their call sites pass template arguments explicitly, and their other
   parameters are CuTe types only the library can name. The `if constexpr` statements in
   `convert_layout_acc_Aregs` and `Mask::apply_mask` therefore stay. For this instantiation they select
   the `mma_shape_K == 16` branch, and `Need_masking == false`, which makes apply_mask a no-op.
6. **Unused helpers not copied:** relu2, convert_relu2, relu_, convert_layout_acc_dropout, convert_type_relu, copy_w_min_idx,
   apply_softcap, calculate_dtanh, max_scale_exp2_sum, the free apply_mask* functions, Flash_bwd_params,
   Alibi, philox.cuh and rotary.h. `Dropout` is copied with its members and constructor only. Its member
   template `apply_dropout` is called only in the `Return_softmax` / `Is_dropout` blocks removed in 8.
7. **compute_attn_1rowblock and compute_attn instantiated (rule 1).**
   - The template headers were dropped. `const Params &params` became `const Flash_fwd_params &params`.
   - At the top of compute_attn_1rowblock, the template arguments are constants with the same names:
     `using Kernel_traits = Flash_fwd_kernel_traits<32, 128, 128, 4, false, false, cutlass::half_t>;`,
     `constexpr bool Is_dropout = false; ... Return_softmax = false;` and `using Params = Flash_fwd_params;`.
     Every use stays verbatim, including `copy<Is_even_MN, Is_even_K>`,
     `apply_mask<Is_causal, Is_even_MN>`, `Check_inf = Is_causal || Is_local`, `n_masking_steps` and
     `get_lse_tile<ElementAccum, Params, kBlockM, Is_even_MN>`.
   - In compute_attn, the call `compute_attn_1rowblock<Kernel_traits, Is_dropout, ...>(params, ...)`
     lost its template argument list, because the callee is no longer a template.
8. **Code that cannot run in this instantiation, removed (rule 5).** These are statements whose condition
   is false by the template arguments alone:
   - `if (Is_dropout && blockIdx.x == 0 && ...) { params.rng_state[...] = ...; }`
   - `if (Is_causal || Is_local) { n_block_max = std::min(...); }`
   - the early exit `if ((Is_causal || Is_local || !Is_even_MN) && n_block_max <= n_block_min) {...; return; }`,
     with its two comment lines (upstream lines 101-137)
   - both `if (!Is_even_K) {...}` predicate loops (prologue and epilogue)
   - `if (Kernel_traits::Is_Q_in_regs) { cute::cp_async_fence(); }`
   - `if (Kernel_traits::Share_Q_K_smem) {...}` (prologue)
   - `if (Kernel_traits::Is_Q_in_regs && !Kernel_traits::Share_Q_K_smem) {...}`
   - `if (Kernel_traits::Share_Q_K_smem) { __syncthreads(); }` (epilogue)
   - both `if (Return_softmax) {...}` and both `if (Is_dropout) {...}` blocks (masking loop and main loop)
   - both `if constexpr (Is_softcap) {...}` blocks (rule 1)

   Kept, although dead at these values: `if (n_masking_steps > 1 && n_block <= n_block_min) { --n_block; break; }`
   (a local constexpr, part of the loop's structure), the ternaries on template constants
   (`!Is_local ? 0 : ...`, `!Has_alibi || ... ? 0.0f : ...`, `masking_step == 0 ? ... : ...`), the
   Dropout object and the philox unpack, `gP`/`tSgS` (built from `p_ptr = nullptr`),
   `block_row_idx`/`block_col_idx`, and the `if (masking_step > 0) ... else ...` in the masking loop.
9. **The kernel parameter `const Flash_fwd_params params` was replaced (rules 3 and 5, stretched).**
   This follows the cutlass-gemm precedent.
   - `flash_fwd_kernel` takes the five buffers its pointers point to, named after the spec:
     `const __half *q, const __half *k, const __half *v, __half *ret0, float *ret1`.
   - The body starts with a local `Flash_fwd_params params; params = {};` and then the assignments
     set_params_fprop / set_params_splitkv / set_params_alibi make for this call (values above), and
     calls `FLASH_NAMESPACE::compute_attn(params)`.
   - Deviations from the host: (a) `rng_state = nullptr` instead of a 2-element int64 device tensor
     (it is only written under Is_dropout); (b) the pointers are `const_cast<__half *>` of the parameters
     (upstream `data_ptr()` of at::Half tensors; the kernel reads them as `cutlass::half_t*`);
     (c) `philox_args` stays zero, as in mha_fwd with p_dropout == 0.
   - Upstream marks the parameter `__grid_constant__`. A local has no such qualifier.
10. **Lemma lines added (rule 4):** `// lemma: shape` for q, k, v, ret0, ret1 and
    `// lemma: launch flash_fwd_kernel grid 2 block 128`, with a comment giving the 24576-byte dynamic
    shared memory.

Nothing else changed. Comments, loop structure, the `#pragma unroll`s, indexing, `__syncthreads()`, the
cp.async fences and waits, the reverse order over n-blocks, and the exp2/scale_log2 arithmetic are
verbatim.

The file parses and type-checks with clang 18 as C++17:
`-x cuda --cuda-device-only -nocudainc -nocudalib -std=c++17 -Xclang -fnative-half-arguments-and-returns`,
plus Lemma's prelude. It does not parse under Lemma's `-std=c++14`: upstream needs C++17 for class
template argument deduction (`Tensor x = ...`), `std::is_same_v`, `if constexpr` and fold expressions in
the mock.

## Spec

`spec.py` is written from the definition (attention_ref in upstream tests):
`out = softmax(scale * q k^T) v` and `softmax_lse = log sum_j exp(scale * q k^T)`, per batch and head,
with einsum over the [b, s, h, d] layout. `scale = 0.176776692` is the fp32 value that reaches the kernel
as `params.scale_softmax`. The function returns (out, lse) as ret0 [1, 256, 1, 32] and ret1 [1, 1, 256].

Spec gaps and semantic caveats:

- **exp2 and the pre-multiplied log2(e) constant.** The kernel never computes exp(scale * s). It computes
  `exp2f(s * scale_softmax_log2 - max * scale_softmax_log2)`, with
  `scale_softmax_log2 = fl32(scale * log2(e)) = 0.255034864`. Over the reals,
  `exp2(x * 0.255034864) = exp(x * 0.255034864 * ln 2)`, and `0.255034864 * ln 2` differs from
  `0.176776692` by about 4.6e-9. So the kernel's out is the softmax at a slightly different scale. The
  kernel's lse mixes the two constants: `row_max * scale_softmax + log(sum exp2(...))`. An exact
  real-arithmetic proof needs Lemma to have `exp2` (or `exp` with a ln 2 factor) and to treat `M_LOG2E`
  and the host-rounded product as the constants they are. In practice that means a spec written with
  both scale constants, or a tolerance. Lemma's spec side has `exp` and `log` but no `exp2`/`log2`, and
  its literals are rationals, so `ln 2` cannot be written.
- `__logf` (fast, approximate log) and `exp2f` read as exact functions. That is a rounding question, out
  of scope for the real-number semantics.
- fp16 inputs/outputs and the fp32 -> fp16 conversion of P before the second GEMM (`convert_type<Element>`)
  are read as reals. That rounding is not modelled.
- The lse fallback `(sum == 0 || sum != sum) ? INFINITY : ...` (a NaN test) cannot occur for finite
  inputs, but Lemma has no NaN/infinity semantics.

Numerical check: the front end refuses the kernel, so the lifted candidate could not be evaluated. As a
check on my reading only, I wrote a numpy model in the scratchpad of what this instantiation computes in
real arithmetic: two 128-key blocks in reverse order, running max, exp2 with scale_softmax_log2, rescale
by `exp2((m_prev - m_new) * scale_log2)`, final division, `lse = m * scale + log(l)`. On random inputs
it matches the spec to 3e-10 (out) and 2e-8 (lse). The residual is the scale-constant mismatch above.

## Baseline verdict

`python benchmarks/production/run.py fa2-fwd -v --timeout 300`: **refused, 0.1-0.2 s, stage front-end**:

    candidate rejected by the front-end: no backslashes (line continuations)

The cause is the `"\n"` in `cp_async_wait`'s inline PTX string,
`asm volatile("cp.async.wait_group %0;\n" :: "n"(N));`. Upstream comments with `printf("...\n")` also
contain backslashes.

Probes, on scratch copies only (never this kernel.cu). Each step removed one construct and reran:

1. All comments removed: `no string literals` (the asm statement).
2. asm removed: `` `#define __host__` redefines a reserved name ``.
3. `__host__` removed: `the only preprocessor directive is an object-like #define NAME value`
   (`#include`, `#ifndef FLASH_NAMESPACE`, `#define CUTE_HOST_DEVICE`).
4. Those removed: `the name '__shfl_xor_sync' is reserved`, then `'__logf'`, then `'__restrict__'`
   (Flash_fwd_params).
5. Those renamed or removed: `clang: unknown type name 'uint64_t'` (no standard headers). Beyond this
   lie C++14 vs C++17 and the structural wall that cutlass-gemm hits: the reader takes only free
   functions at the top level, not namespaces, classes or templates.

## Blockers (whole kernel)

In the flattened text:

1. **Inline PTX**: `cp_async_wait<N>` is `asm volatile("cp.async.wait_group %0;\n" :: "n"(N))`.
   Inside the opaque CuTe calls there is more: `cp.async.cg.shared.global` (SM80_CP_ASYNC_CACHEGLOBAL),
   `cp.async.commit_group` (cp_async_fence), `ldmatrix.sync.aligned.x4[.trans].m8n8.shared.b16`
   (SM75_U32x4_LDSM_N / SM75_U16x8_LDSM_T) and `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
2. **Tensor cores / async copy**: the S = Q K^T and O += P V products are `cute::gemm` over
   SM80_16x8x16 mma atoms. Q/K/V tiles move global -> shared with cp.async (`cute::copy` with the
   cp.async atom) in a software pipeline. V(n) is issued before S(n) is computed, and K(n-1) before the
   softmax of block n, ordered by `cp_async_fence` / `cp_async_wait<0>` / `__syncthreads()`. Lemma
   would need a semantics for asynchronous copies and their commit/wait groups.
3. **Warp shuffles**: `Allreduce<4>::run` does `__shfl_xor_sync(uint32_t(-1), x, 2)` then `(..., 1)`.
   The row max (every block) and the row sum (once, in normalize_softmax_lse) are reduced across the
   4 lanes of a quad that share a row.
4. **Library calls (CuTe/CUTLASS/PyTorch) left opaque**: the whole data movement and both GEMMs.
   - make_tensor / local_tile / partition_* / retile_* / cute::copy / cute::gemm / clear
   - make_identity_tensor (predicates), logical_divide / make_layout (register re-layouts in
     convert_layout_acc_rowcol / _Aregs)
   - cutlass::NumericArrayConverter (fp32 -> fp16 for P and O)
   - at::cuda::philox::unpack

   Lemma would need either the CuTe layout algebra (swizzled smem layouts, TV layouts of the
   ldmatrix/mma atoms) or contracts for these calls. Without them, the file has no visible arithmetic
   for the GEMMs at all.
5. **Dynamic shared memory**: `extern __shared__ char smem_[]`, 24576 bytes, reinterpreted as fp16 and
   carved into sQ, sK, sV. sO aliases sQ in the epilogue. sVt / sVtNoSwizzle are transposed views of sV.
   The launch line has no dynamic-smem size.
6. **Swizzled layouts / bitwise addressing**: `Swizzle<2, 3, 3>` (XOR of address bits) on every
   shared-memory tile. These are inside the CuTe layouts, so they are bit operations on indices.
7. **Narrow / reinterpreted types**: `cutlass::half_t` buffers via `reinterpret_cast<Element*>(void*)`,
   `uint8_t p_dropout_in_uint8_t`, `uint64_t philox_args[4]` reinterpreted as `at::PhiloxCudaState`,
   `int64_t` strides (`index_t`), `reinterpret_cast<const cutlass::Array<...>*>(tensor.data())` in
   convert_type.
8. **Addresses and control from the parameter struct**: `params.*` pointers (void*, reinterpreted),
   strides, `cu_seqlens_q/k`, `leftpad_k`, `seqused_k`, `knew_ptr` (BlockInfo reads them when non-null),
   `n_block_max` from `actual_seqlen_k`, `m_block * kBlockM >= actual_seqlen_q` early return, and
   `params.alibi_slopes_ptr`. The KV loop bounds come from runtime sequence lengths. At these shapes
   they are constants, but they reach the code through the struct.
9. **Loop structure the prover does not follow yet**:
   - The n-blocks run in reverse (`for (; n_block >= n_block_min; --n_block)`).
   - One iteration is peeled into a separate "masking" loop with a `break`.
   - It is a flash-attention online softmax over tiles: running max, `exp2f((m_prev - m_cur) * scale_log2)`
     rescale of row_sum and acc_o, and the sum reduced across lanes only at the end.
   - Lemma's rules describe a carried online softmax in a plain loop. This one is split across two loops,
     a quad shuffle, register fragments and a reverse walk.
10. **exp2f / __logf and two scale constants** (see Spec): a spec gap for exact real equality.
11. **NaN/inf tests**: `max(mi) == -INFINITY ? 0.f : ...`, `sum != sum`. Lemma has no float special
    values.
12. **C++ front end**:
    - namespaces (`flash`, `cute`, `cutlass`, `at`) and `using namespace cute`
    - class templates with static constexpr members and inheritance (Flash_fwd_kernel_traits,
      Softmax<kNRows>, Mask<...>, BlockInfo<Varlen>, Allreduce<N> with recursion and specialization)
    - function templates with explicit template arguments (`softmax.template softmax_rescale_o<...>`,
      `mask.template apply_mask<...>`), CTAD (`Tensor x = ...`), `auto` / `decltype`,
      `std::conditional_t`, `if constexpr`
    - member function calls on class objects, constructors with member-initializer lists, a struct
      passed by reference (`const Flash_fwd_params &`)
    - `std::tuple` / `std::get` / `std::max` / `std::min`, `#include`s, `__restrict__`, `__host__`
    - C++17 (Lemma parses `-std=c++14`)
13. **Dead-but-present code paths**: `if (n_masking_steps > 1 && ...) break;`, the Dropout construction
    and philox unpack, `gP`/`tSgS` built over a null `p_ptr` with pointer arithmetic on nullptr. Lemma
    must at least prove these are inert.

What a full inlining of the opaque calls would expose in this instantiation:

- 16-byte vectorised cp.async global -> shared copies (8 fp16 per thread per row chunk, 4 threads per
  32-element row, 32 rows per pass) with an XOR swizzle.
- ldmatrix x4 loads from shared memory into mma fragments, plus the transposed ldmatrix for V.
- m16n8k16 fp16 mma with fp32 accumulators in register fragments of shape (4, MMA_M = 2, MMA_N),
  where each lane holds rows `lane / 4` and `lane / 4 + 8` and columns `(lane % 4) * 2 + {0, 1}`.
- The fp32 -> fp16 repack of P into A-operand registers.
- The epilogue: O goes through swizzled shared memory (sO = sQ) and out with 128-bit stores; lse is
  written by the lanes with column 0.

## Faithfulness concerns

- The CuTe/CUTLASS components are mock declarations, not upstream code. The file has the kernel's
  orchestration and the softmax arithmetic, but no GEMM arithmetic and no data movement. A proof of
  this file would need Lemma to model CuTe, or the benchmark to inline CuTe (thousands of lines).
- The two accumulator shapes in the `partition_fragment_C` mock and the "static shape" plumbing of the
  mock were derived by hand from CuTe's semantics, not checked against a real CuTe build (no CUTLASS
  checkout here).
- `Flash_fwd_params` is a local filled with hand-computed host values (strides, scale constants,
  num_splits = 1). `rng_state` is nullptr instead of a device buffer.
- The plain-`if` blocks removed under rule 5 are dead for this template configuration, but
  `__syncthreads()` and `cp_async_fence()` calls are among them (Share_Q_K_smem / Is_Q_in_regs paths).
- Kept as templates, not instantiated: gemm, copy, the softmax reductions, Mask, Softmax and BlockInfo.
  See change 5.
- The spec uses the fp32 `scale_softmax` constant. The kernel's exp2 path uses the separately rounded
  `scale_softmax_log2`, so even a perfect reader would see a ~5e-9 relative discrepancy in real
  arithmetic.

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked on the CUTLASS / CuTe headers.

As written: `catastrophic error: cannot open source file "cstdint"`. With the host includes replaced by typedefs
in a scratch copy, the next errors are mechanical (the `__shfl_xor_sync` redeclaration "redefinition of default
argument"; `std::tuple`, `std::tuple_element_t`, `std::false_type`, `std::disjunction`, `std::enable_if_t` missing
once `<tuple>` / `<type_traits>` are gone, which `<cuda/std/tuple>` / `<cuda/std/type_traits>` would supply).
Behind them the mock `namespace at` / `cuda::philox` (lines 53-67), `namespace cutlass` (line 68) and
`namespace cute` (lines 81-372) are declarations without bodies; that is the part only the real CuTe / CUTLASS
headers (and `at::PhiloxCudaState`) can replace. The ptxas stage was not reached in the scratch run.

No change was made to kernel.cu or meta.json: the mechanical fixes (typedefs for the fixed-width integers,
libcu++ headers instead of the host ones, deleting redeclarations of NVRTC built-ins) would not make the text
accepted, and the real CUTLASS / CuTe headers are not on the gate's include path
(`nvrtc_check.py --where` lists the CUDA toolkit runtime headers and CCCL only; CUTLASS and CuTe are separate
header-only packages, neither is installed here).
