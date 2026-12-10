# q08_vllm_w8a8_scaled_mm

## Provenance

Pinned link: vLLM @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc,
`csrc/quantization/w8a8/cutlass/scaled_mm_c2x.cuh` lines 40-96 (Apache-2.0). That range is
`vllm::cutlass_2x_gemm`, a **type composition**. It contains no device code: it builds
`KernelType = enable_sm80_to_sm89<DefaultGemmWithVisitor<...>::GemmKernel>` and
`Op = GemmUniversalAdapter<KernelType>`. The device code that runs comes from:

- vLLM, same commit:
  - `csrc/cutlass_extensions/common.hpp` lines 61-74: `enable_sm80_to_sm89<Kernel>::invoke`. Inlined.
  - `csrc/cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp` lines 93-129: `c2x::ScaledEpilogue`, the
    EVT tree. Its type is spelled in a comment. It stays opaque (see below).
  - `csrc/cutlass_extensions/epilogue/broadcast_load_epilogue_c2x.hpp`: `VisitorRowOrScalarBroadcast` and
    `VisitorColOrScalarBroadcast`, the scale loads. These are inside the opaque epilogue.
  - The host side used for the launch and the instantiation choice:
    - `scaled_mm_c2x.cuh` lines 98-165 (`cutlass_gemm_caller`) and 167-192 (`fallback_cutlass_gemm_caller`).
    - `scaled_mm_c2x_sm80_dispatch.cuh` (configs and `cutlass_gemm_sm80_dispatch`).
    - `scaled_mm_c2x.cu` (`cutlass_scaled_mm_sm80`, `cutlass_scaled_mm_sm80_epilogue`).
    - `scaled_mm_entry.cu`.
- NVIDIA CUTLASS **v4.7.1** (BSD-3-Clause). vLLM's `CMakeLists.txt` line 576 at the pinned commit sets
  `CUTLASS_REVISION "v4.7.1"`, so this is the CUTLASS that vLLM compiles. Files used:
  - `include/cutlass/device_kernel.h` lines 89-101: `Kernel2<Operator>`, the `__global__` entry point.
  - `include/cutlass/gemm/kernel/default_gemm_universal_with_visitor.h` lines 57-149: selects
    `GemmWithEpilogueVisitorStreamk`, because `ThreadblockSwizzleStreamK` advertises `StreamkFeature`.
  - `include/cutlass/gemm/kernel/gemm_universal_with_visitor_streamk.h` lines 57-887: the kernel class.
  - `include/cutlass/gemm/kernel/gemm_universal_streamk.h` lines 471-512: `Base::TileWorkDesc` and
    `Base::SharedStorage`.
  - `include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h` lines 62-794: `ThreadblockSwizzleStreamK`.
  - `include/cutlass/fast_math.h` lines 324-446: `FastDivmod`.
  - `include/cutlass/barrier.h` lines 50-56 and 81-213: `Barrier = GenericBarrier<detail::SyncthreadsSync>`.
  - `include/cutlass/gemm/threadblock/index_remat.h` lines 65-81.
  - `include/cutlass/arch/synclog.hpp`: `synclog_print`, which is empty without `CUTLASS_ENABLE_SYNCLOG`.
  - `include/cutlass/gemm/device/gemm_universal_base.h`: launch at line 462
    (`Kernel2<GemmKernel><<<grid, block, kSharedStorageSize, stream>>>(params_)`). Workspace at lines 414-418,
    initialised only when `mode == kGemm`.
  - `include/cutlass/epilogue/threadblock/epilogue_with_visitor_callbacks.h`,
    `epilogue/threadblock/epilogue_base_streamk.h` (line 83, `kAccumulatorFragments`) and
    `epilogue/warp/tensor_op_policy.h` (lines 87-90): used for the constants of the opaque epilogue.
  - `include/cutlass/block_striped.h` lines 196-219: `BlockStripedReduce`, opaque.
- Reference semantics: vLLM `tests/kernels/utils.py` `baseline_scaled_mm`,
  `torch.mm(scale_a * a.float(), scale_b * b.float()).to(out_dtype)`, and the comment on ScaledEpilogue.

Raw upstream copies are in the session scratchpad (`upstream/q08_vllm_w8a8_scaled_mm/`), not in the repo.
I re-fetched the CUTLASS files from tag v4.7.1 and compared them byte for byte with the scratch copies.

## Instantiation

The path: `cutlass_scaled_mm` -> `cutlass_scaled_mm_sm80` (Ampere, sm80) without bias -> `c2x::ScaledEpilogue` ->
out dtype fp16 (`cutlass::half_t`; vLLM supports only fp16/bf16 out, there is no fp32 option) ->
`cutlass_gemm_sm80_dispatch<int8_t, half_t, ScaledEpilogue>`. With M = 16, `mp2 = max(16, next_pow_2(16)) = 16`,
so the dispatcher picks **`sm80_config_M16`**:

- `cutlass_2x_gemm<Sm80, enable_sm80_to_sm89, int8_t, half_t, ScaledEpilogue, GemmShape<16,64,128>,
  GemmShape<16,64,64>, GemmShape<16,8,32>, 5>`.
- `ElementAcc = int32_t`, `Operator = OpMultiplyAddSaturate` (int8), `OpClassTensorOp`, A `RowMajor`,
  B `ColumnMajor`, AlignmentAB = 16, AlignmentCD = 4, `ThreadblockSwizzleStreamK`, 5 main-loop stages,
  1 epilogue stage.
- The fallback (M32) applies only when the shared memory does not fit. 51200 B fits on every sm80-sm89 part.

Derived values:

- WarpCount = (16/16) x (64/64) x (128/64) = 1 x 1 x 2, so kThreadCount = 64. The two warps split each 128-deep
  k tile in halves (slice-K, kPartitionsK = 2), and the epilogue adds them.
- AccumulatorTile = `Mma::FragmentC` = `Array<int32_t, 32>` (a 16 x 64 warp tile over 32 lanes).
- Main-loop shared memory = 5 x (16 x 128 + 128 x 64) int8 = 51200 B. This matches vLLM's comment
  "Shared Memory required by this Gemm - 51200 bytes". `SharedStorage` is a union with the epilogue's storage.
- `Epilogue::kAccumulatorFragments` = OperatorCount::kRow (1) x kIterationsPerInstruction (16/8) = 2.

The Arguments that `cutlass_gemm_caller` builds:

- `mode = kGemmSplitKParallel`, problem (16, 128, 256), batch_count 1, `ptr_C = ptr_D = nullptr`.
- lda = a.stride(0) = 256, ldb = b.stride(1) = 256, ldc = ldd = out.stride(0) = 128.
- `avail_sms` is the default -1.

**Important consequence:** `ThreadblockSwizzleStreamK` does stream-K load balancing only when
`mode == kGemm` (threadblock_swizzle_streamk.h line 461). vLLM passes `kGemmSplitKParallel`, so the swizzle is
purely data-parallel:

- dp_tiles = output_tiles = 1 x 2 = 2.
- sk_blocks = sk_tiles = sk_waves = reduction_blocks = 0.
- cohort_raster = false, because dp_blocks (2) < 2 * gpu_occupancy.
- remap_block_indices = false. It is computed only when sk_blocks > 0.
- iters_per_tile = ceil(256 / 128) = 2.
- The `div_mod_sk_*` members keep their default initialisers (divisor 1, multiplier 0, shift 0), so
  `sk_regions() * sk_blocks_per_region() = 1`.

GemmUniversalBase does not initialise the workspace either (mode != kGemm), so barrier_workspace =
partials_workspace = nullptr. At run time every block takes the `dp_block` path. In `process_tile`,
`reduction_blocks == 0` and `tile_finished` is true, so it goes straight to `do_epilogue`.

The host values that depend on the device are those of an A100: device_sms = avail_sms = 108 and sm_occupancy 3.
They do not affect control flow in this configuration. The only uses are `dp_block_idx >= avail_sms`, which is
false, and the cohort test.

## Shapes

| buffer | shape | meaning |
| --- | --- | --- |
| `a` | [16, 256] int8 | A, M x K row-major |
| `b` | [128, 256] int8 | B is K x N column-major (vLLM requires b.stride(0) == 1), so memory is N x K |
| `a_scales` | [16, 1] fp32 | per token (numel != 1, so `col_broadcast = true`) |
| `b_scales` | [1, 128] fp32 | per channel (`row_broadcast = true`) |
| `ret` | [16, 128] fp16 | vLLM's `out` |

Why these shapes:

- M = 16 is the smallest M bucket. Its 16-row tile is full.
- N = 128 gives two 64-wide output tiles, so the grid has 2 blocks and the tile index runs through
  `get_tile_offset`. The column-major raster applies because tiled m (1) < tiled n (2).
- K = 256 gives two 128-deep main-loop iterations per tile (iters_per_tile = 2) and both slice-K warps.
- All alignments are met: K % 16 == 0 and N % 4 == 0. There are no partial tiles.

Launch: `grid 2 block 64`, plus 51200 bytes of dynamic shared memory, which a lemma launch line cannot express.

## Changes made while flattening (check against upstream)

1. **Templates instantiated** (rule 1).
   - `Mma` is an alias of the opaque class `MmaMultistage_s8_tensorop_16x64x128_16x64x64_5stage`. Its full
     upstream type is spelled in a comment.
   - `Epilogue` is the opaque `EpilogueWithVisitorCallbacks_s8_16x64x128`, with `FusionCallbacks` =
     opaque `ScaledEpilogueFusionCallbacks_f16`. That stands for `Sm80EVT<VisitorAuxStore<..., half_t, ...>,
     Sm80EVT<Compute1(multiplies), ColOrScalarBroadcast(a_scales), Sm80EVT<Compute0(multiplies),
     RowOrScalarBroadcast(b_scales), VisitorAccFetch>>>`.
   - `ThreadblockSwizzle` is `ThreadblockSwizzleStreamK`. ElementA/B = `int8_t`, ElementC = `float` (upstream `Epilogue::OutputTileIterator::Element`; vLLM's
     `cutlass_2x_gemm` passes `float, RowMajor, AlignmentCD` as ElementC_ to `DefaultGemmWithVisitor`, so the
     `DefaultEpilogueTensorOp` / `LinearCombination<float, 4, int32_t, float>` output element is float; fp16 is
     written only by the `VisitorAuxStore` D visitor). The opaque epilogue's `OutputTileIterator::Element` is
     float too. ElementC is used on device only through `sizeof` in host-side swizzle setup, so this changes no
     device behaviour. (Corrected after review: an earlier version wrongly had `cutlass::half_t`.)
   - `kThreadCount = 32 * WarpCount::kCount` is written `32 * 2`.
   - `Base` (`GemmUniversalStreamk<Mma, Epilogue, Swizzle>`) became `GemmUniversalStreamk_Base`. It holds only
     the two member types the visitor kernel uses: `TileWorkDesc`, lines 471-504, and `SharedStorage`,
     lines 508-512. `Base::TileWorkDesc::tile_finished(Base::Params const&)` was omitted. It is hidden by the
     derived `TileWorkDesc::tile_finished` and never called. Note that the derived `TileWorkDesc` declares
     its own `int k_end`, which shadows the base member. That is kept verbatim (upstream quirk).
   - `enable_sm80_to_sm89<Kernel>` was instantiated as a non-template struct deriving from the kernel class.
     Its variadic `invoke(Args&&...)` with `std::forward` became `invoke(Params const&, SharedStorage&)`.
     The `#if __CUDA_ARCH__ >= 800 && < 890` branch was resolved to `Kernel::invoke(...)`, and the
     printf / `asm("trap;")` branch was dropped (sm80).
   - The `template <>` headers were dropped.
   - `CUTLASS_DEVICE` became `__forceinline__ __device__`, `CUTLASS_HOST_DEVICE` became
     `__forceinline__ __device__ __host__` and `CUTLASS_GLOBAL` became `__global__ static`.
   - `CUTLASS_PRAGMA_NO_UNROLL` became `#pragma unroll 1`.
   - `FastDivmod::fast_divmod`: `#if defined(__CUDA_ARCH__)` was resolved to the `__umulhi` branch.
   - `Barrier`: `#if (__CUDA_ARCH__ >= 700)` was resolved to the PTX `ld.global.acquire.gpu` and
     `fence.acq_rel.gpu` + `red.relaxed.gpu.global.add.s32` branches. `GenericBarrier<detail::SyncthreadsSync>`
     became a struct `Barrier` with `using Sync = detail::SyncthreadsSync;`.
2. **Library components left as calls (rule 2), with minimal declarations and no bodies.**
   - The main loop `MmaMultistage`: `IteratorA` / `IteratorB` with their `Params(layout)` and 5-argument
     constructors (the defaulted trailing gather-indices parameter is not declared), `FragmentC`,
     `SharedStorage` with the upstream byte sizes, the constructor and `operator()`.
   - The epilogue `EpilogueWithVisitorCallbacks` with vLLM's ScaledEpilogue EVT: `OutputOp`, `Params`,
     `OutputTileIterator::Params`, `kAccumulatorFragments = 2`, `SharedStorage`, the constructor,
     `operator()`, `reduce` and `EpilogueBaseStreamK::share`.
     - `FusionCallbacks::Arguments` is declared with a constructor taking (a_scales ptr, col_broadcast,
       b_scales ptr, row_broadcast, D ptr, ldc). This flattens the nested aggregate
       `EVTD::Arguments{ {a_args, {b_args, {}, {}}, {}}, {c_ptr, c_stride} }` that `cutlass_gemm_caller` /
       `ScaledEpilogue::prepare_args` build. **Not upstream code.**
     - The epilogue `SharedStorage` size is not spelled out. It is declared as one int32. Upstream it is
       `acc_smem[1]` plus empty callback storage, and the union stays at the main loop's 51200 B.
   - `BlockStripedReduce<64, Array<int32_t, 32>>`: `load_add`, `store`, `reduce`.
   - `cutlass::Array<T, N>::clear`.
   - `cute::Shape<int32_t, int32_t, int32_t>` (a cute::tuple) is declared as a 3-field aggregate.
   - `cutlass::half_t` is declared as `using half_t = __half`. Upstream it is a struct holding one `__half`.
   - `layout::RowMajor(int64_t)` and `layout::ColumnMajor(int64_t)` are opaque constructors.
   - Small value types are declared with trimmed upstream bodies, as in benchmarks/production/cutlass-gemm:
     `Coord`, `make_Coord`, `MatrixCoord`, `GemmCoord` and `enum class GemmUniversalMode` (v4.7.1 enumerators).
3. **Helpers inlined with their bodies verbatim** (rule 2, from CUTLASS v4.7.1, the revision vLLM pins).
   - `FastDivmod`: only `fast_divmod(int&, int&, int)`, `operator()`, `div` and `operator int`. The host
     constructor and the int64 / U64 variants were dropped.
   - `detail::SyncthreadsSync` and `GenericBarrier` (as `Barrier`). The typo `namepspace` in the upstream
     comment was kept.
   - `RematerializeBlockIdxX/Y/Z` and `synclog_print` (empty).
   - `ThreadblockSwizzleStreamK`: every data member and constant (`kReductionStrategy = kMixed`, cohort
     constants, heuristic constants), the host+device accessors and the whole device-side interface. Its
     host-only members were dropped: `Print`, `get_sk_blocks`, `get_blocks`, the constructor body,
     `get_num_active_blocks`, `get_num_blocks`, `get_grid_dims` and the empty `KernelTraits` template.
   - The whole `GemmWithEpilogueVisitorStreamk` device part, verbatim:
     - constructor, `invoke`, `operator()`, `gemm`, `process_tile`;
     - `init_iterator_A/B`, `init_dp_tile_work`, `init_sk_tile_work`;
     - `share_accumulators`, `acquire_accumulators`, `do_epilogue`, `separate_reduction`.
     Its host-only parts were dropped: `Params` methods (constructor, workspace sizing, `init_workspace`,
     `update`, `get_grid_dims`, ...), `can_implement`, `kWorkspaceBytesPerBlock`, and the unused type aliases
     (`LayoutA`, `kTransformA`, `OperatorClass`, `ArchTag`, ...). All `Params` data members are kept, in
     upstream order with their default member initialisers.
   - The dead stream-K / separate-reduction code (`init_sk_tile_work`, `share_accumulators`,
     `acquire_accumulators`, `separate_reduction`, `Barrier`, `epilogue.share`) was **kept**. It is selected
     by run-time Params fields, not by the instantiation.
4. **The kernel parameter `typename Operator::Params params` was replaced** (rules 3 and 5, stretched, the same
   as in cutlass-gemm).
   - `Kernel2` takes the five buffers `const int8_t* a, const int8_t* b, const float* a_scales,
     const float* b_scales, __half* ret`.
   - `Params params;` is a local. Each data member is assigned the value the host constructor
     `Params(args, device_sms, sm_occupancy)` computes for the arguments above. This includes the
     `ThreadblockSwizzleStreamK` fields. The FastDivmod fields are written out as (divisor, multiplier,
     shift_right): (1, 0, 0) for tiled m and cohort n, and (2, 2^31, 0) for tiled n and iters_per_tile.
   - `output_op` is built by the opaque `FusionCallbacks::to_underlying_arguments`.
   - This is the one change that is not a pure renaming: a Params struct passed by value has no lemma
     launch form.
5. `#include <cstdint>` and `#include <cuda_fp16.h>` were added. Upstream gets them through cutlass.h and half.h.
6. `// lemma: shape` and `// lemma: launch Kernel2 grid 2 block 64` lines were added, with a comment giving the
   51200-byte dynamic shared memory. vLLM's `out` is named `ret`, the spec's output.

Nothing else in the copied bodies was changed: arithmetic, loops, indexing, synchronization, intrinsics
(`__shfl_sync`, `__umulhi`, `atomicCAS`, `__syncthreads`, inline PTX), `max` / `min` and comments are verbatim.
`clang -fsyntax-only -x cuda --cuda-device-only -std=c++14` and `-std=c++17` accept the file with no errors or
warnings. The command used Lemma's prelude plus declarations for `__host__`, `__shfl_sync`, `__umulhi`,
`atomicCAS`, `max` and `min`.

**Faithfulness caveat on rule 2.** By the letter of rule 2, all of CUTLASS is "a big external library" and
should stay a call. That would leave only `Kernel2 -> enable_sm80_to_sm89::invoke -> <opaque>`, with no
structure at all. I followed the benchmarks/production/cutlass-gemm precedent instead: I inlined CUTLASS's
kernel layer at the revision vLLM pins (Kernel2, the stream-K kernel class, the swizzle, FastDivmod, Barrier)
and kept the heavy components opaque (MmaMultistage, the EVT epilogue, BlockStripedReduce).

## Spec

`spec.py`: `scaled_mm(a, b, a_scales, b_scales) = einsum("m k, n k -> m n", a_scales * a, b) * b_scales`. It is
written from `baseline_scaled_mm`, `mm(scale_a * A, scale_b * B)`. Here b holds B^T, and the per-column
scale of B is the per-column scale of the output: the same real number. The traced spec has 3 tensors:
t0 = a_scales * a, t1 = the sum over k = 256, ret = t1 * b_scales.

Spec gaps:
- int8 operands and int32 accumulation are read as reals. With |a|, |b| <= 128 and K = 256 the int32 sum
  cannot overflow, so the real sum is exact. Lemma has no int8 data type (only int8 *index* buffers). The
  inputs are integer-valued reals, so the "integer" precondition is not expressed.
- The fp16 output rounding (`round_to_nearest` in VisitorCompute / AuxStore) and the float rounding of the
  two scale multiplies are outside Lemma's real model.
- `OpMultiplyAddSaturate` (saturating int32 accumulate in `mma.sync ... .satfinite`) is not expressible. It
  is not reached at these magnitudes.
- Per-tensor scales (numel == 1, `row/col_broadcast = false`) select a different, data-dependent path in the
  broadcast visitors. Only the per-token / per-channel case is specified.

No numerical comparison of kernel and spec was possible. The reader stops at the front end, and all of the
GEMM and epilogue arithmetic sits in the opaque components.

## Baseline verdict

`python benchmarks/production/run.py q08_vllm_w8a8_scaled_mm -v --timeout 300`: **refused, 0.2 s, stage
front-end**: `candidate rejected by the front-end: no backslashes (line continuations)`. The cause is the
`"\n"` in Barrier's inline PTX strings.

I ran further probes on scratch copies only (never this kernel.cu). Each step removed one construct and reran:
1. With the `asm volatile` lines removed: `no string literals`. Double quotes in upstream comments, for
   example `"finishing" SK blocks`, trigger it too.
2. With the quotes removed, `__host__` removed, `int64_t`/`int32_t`/`int8_t`/`uint32_t` spelled as builtins
   and `#pragma unroll 1` removed: `the name '__umulhi' is reserved`.
3. With `__umulhi`, `__shfl_sync` and `atomicCAS` removed: `clang: use of undeclared identifier 'max'`.
   The CUDA device `max` / `min` are not in the prelude.
4. With `max` / `min` removed: `only function definitions may appear at the top level, found
   UnsupportedNAMESPACE cute`. This is the structural wall: the reader takes only free functions.

## Review fixes

An adversarial review raised two must-fix items, both checked against vLLM 8fd55d77 `scaled_mm_c2x.cuh`
(`cutlass_2x_gemm` passes `float, cutlass::layout::RowMajor, AlignmentCD` as ElementC_) and CUTLASS v4.7.1
`default_gemm_universal_with_visitor.h` (`LinearCombination<ElementC_, kAlignmentC, ...>`). Both were right
and are applied:
1. `GemmWithEpilogueVisitorStreamk::ElementC` is now `float` (was `cutlass::half_t`). The opaque
   `EpilogueWithVisitorCallbacks_s8_16x64x128::OutputTileIterator::Element` and its type comment
   (`LinearCombination<float, 4, int32_t, float>`) were fixed the same way.
2. The Kernel2 comment giving the `ThreadblockSwizzleStreamK(...)` arguments now has `sizeof(ElementC) = 4`.
   The computed Params values do not depend on it in kGemmSplitKParallel mode (no stream-K, no workspace).
ElementC is not used in device code, so the rerun verdict is unchanged: refused, front-end,
`no backslashes (line continuations)`.

## Blockers (whole kernel, including what the opaque components do in this instantiation)

In the flattened text:

1. **Inline PTX with string literals** in Barrier: `ld.global.acquire.gpu.b32`, `fence.acq_rel.gpu` and
   `red.relaxed.gpu.global.add.s32`. Dead in this configuration, but present.
2. **Spin-waits and atomics**: `Barrier::wait_lt` / `wait_eq` (`while(ld_acquire(flag_ptr) < count) {}`),
   `wait_eq_reset` (`while(atomicCAS(flag_ptr, val, 0) != val) {}`) and `red_release`. Inter-CTA
   synchronization through a global flag workspace, dead at kGemmSplitKParallel.
3. **Warp shuffle**: `warp_idx(__shfl_sync(0xffffffff, threadIdx.x / 32, 0))`.
4. **Integer tricks**: `FastDivmod` divides with `__umulhi(dividend, multiplier) >> shift_right` and
   precomputed magic numbers. Lemma would need to prove the magic-number division equal to `/` and `%`
   for the values used, or read FastDivmod as division.
5. **Data-dependent control flow from a parameter struct**:
   - `gemm()` decides dp / sk / reduce block roles from `params.block_mapping` fields.
   - `while (true) { ... break; }` is a persistent tile loop.
   - `return` exits early. The `cohort_raster` and `remap_block_indices` branches exist.
   - `params.mode` selects the kBatched / kArray pointer paths. kArray reads operand pointers from memory.
6. **Dynamic shared memory**: `extern __shared__ int SharedStorageBase[]` is reinterpret_cast to
   `union SharedStorage` (the main loop and epilogue alias), 51200 B. The launch line cannot state it.
7. **C++ front end**:
   - namespaces; classes and structs with constructors, member initialiser lists, reference members
     (`SharedStorage &shared_storage`) and inheritance (`TileWorkDesc : Base::TileWorkDesc` with a shadowed
     member, `enable_sm80_to_sm89 : Kernel`);
   - member functions and `operator()`; templates (`Coord`, `Array`, `cute::Shape`, the template
     `ProblemShape` member functions); `union`; `enum` / `enum class`; `using` aliases;
   - default member initialisers; `static_cast` / `const_cast` / `reinterpret_cast` through `void*`;
     brace-initialised coordinates;
   - `__host__`; `<cstdint>` types; `max` / `min`; quotes in comments; class-typed locals returned by value.
8. **Opaque library calls**: `MmaMultistage`, `EpilogueWithVisitorCallbacks` + `ScaledEpilogue` EVT,
   `BlockStripedReduce`, `Array::clear`. Lemma cannot see the GEMM's arithmetic at all unless these are
   inlined (many thousands of template lines) or given contracts.
9. **Code generation**: the pinned file is a type composition. The real kernel exists only after template
   instantiation of CUTLASS (README's "code generation / not a plain file").

Inside the opaque components (sm80 int8 tensor-op instantiation):

10. **Async copy**: global -> shared through `cp.async` (`cp.async.cg.shared.global` 16 B, zero-fill
    predication via `src-size`) in a 5-stage pipeline with `cp.async.commit_group` / `wait_group`.
    Iterator predicate masks are packed bits, with the crosswise swizzled shared layouts
    `RowMajorTensorOpMultiplicandCrosswise<8, 128>` (XOR-based addressing).
11. **Tensor cores**: `ldmatrix.sync.aligned.m8n8.x4.shared.b16` and
    `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite` (OpMultiplyAddSaturate), all inline PTX on
    int8 fragments packed 4 per 32-bit register.
12. **Narrow ints / dp4a-like arithmetic**: int8 operands and int32 accumulation, with saturation
    (`.satfinite`). The epilogue converts int32 -> float (`NumericArrayConverter`) and
    float -> half_t with round_to_nearest (**rounding**).
13. **Slice-K reduction**: the two warps' partial accumulators (kPartitionsK = 2) are staged through shared
    memory and added in the epilogue (`plus<Fragment>`).
14. **Epilogue visitor tree (vLLM code)**:
    - `VisitorRowOrScalarBroadcast::begin_epilogue` loads b_scales with
      `cutlass::arch::global_load<VecType>` (inline PTX) under a column guard, or fills them from the
      scalar when `row_broadcast` is false.
    - `VisitorColOrScalarBroadcast` loads a_scales with `copy_if(pred, ...)` over CuTe tensors.
    - `VisitorCompute<multiplies>` applies the scales twice. `VisitorAuxStore` writes fp16 with predicated
      vector stores.
    - All of it goes through CuTe layouts (`make_tensor`, `local_partition`, `recast`, `filter`,
      `make_identity_tensor`) and `OutputTileThreadLayout` thread maps.
    - The broadcast-vs-scalar choice is a **data-dependent** runtime bool.

## Faithfulness concerns

- The main loop and the epilogue (including all of vLLM's own epilogue code) are opaque. The flattened file
  contains the kernel's orchestration and no GEMM or scaling arithmetic.
- CUTLASS's kernel layer was inlined from CUTLASS v4.7.1. That is the revision vLLM pins, but a different
  repository than the pinned vLLM file. This stretches rule 2 (see the caveat above).
- `Params` became a local filled with hand-computed host values: the swizzle fields and the FastDivmod
  magic numbers. The device-dependent values (108 SMs, occupancy 3) are an A100 assumption, and they do not
  change control flow here.
- `FusionCallbacks::Arguments` has an invented flat constructor standing for the upstream nested aggregate.
  `cutlass::half_t` is aliased to `__half`. `cute::Shape` is a 3-field struct.
- The epilogue `SharedStorage` size is not reproduced. The 51200 B union size comes from vLLM's comment and
  the main-loop arithmetic, and was not checked with nvcc.
- Out dtype fp16 was chosen (bf16 is the other dispatch). fp32 output is not supported upstream.

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked on the CUTLASS / CuTe headers.

As written: `catastrophic error: cannot open source file "cstdint"`. With the host include replaced by typedefs
in a scratch copy the only remaining error is `ptxas fatal : Unresolved extern function '..cutlass..gemm..
threadblock..MmaMultistage_s8_tensorop_16x64x128_16x64x64_5stage..IteratorA..Params..'`: the mock CuTe / CUTLASS
classes of "Minimal declarations of CuTe / CUTLASS library types" (kernel.cu lines 47 onward) have no bodies,
and the kernel calls them (`MmaMultistage`, the visitor epilogue and `BlockStripedReduce` stay calls). Real
bodies mean the real CUTLASS / CuTe headers.

No change was made to kernel.cu or meta.json: the mechanical fixes (typedefs for the fixed-width integers,
libcu++ headers instead of the host ones, deleting redeclarations of NVRTC built-ins) would not make the text
accepted, and the real CUTLASS / CuTe headers are not on the gate's include path
(`nvrtc_check.py --where` lists the CUDA toolkit runtime headers and CCCL only; CUTLASS and CuTe are separate
header-only packages, neither is installed here).
