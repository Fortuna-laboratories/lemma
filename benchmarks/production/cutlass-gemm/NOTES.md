# cutlass-gemm

## Status: NOT a faithful flattening. This kernel cannot be flattened under the rules in this phase, and the entry cannot be proved as it stands

`kernel.cu` contains only the orchestration code of the kernel: Kernel2, GemmUniversal::invoke,
operator() and run_with_swizzle, verbatim, plus the swizzle, the semaphore and the warp-index helpers.
**It contains none of the GEMM arithmetic.** The threadblock main loop (`MmaPipelined` with its
`PredicatedTileIterator`/`RegularTileIterator` and the warp-level `MmaSimt` / `thread::Mma`), the
`Epilogue` (`FragmentIteratorSimt`, `TileIteratorSimt`, `SharedLoadIterator`, the epilogue
`PredicatedTileIterator`) and `LinearCombination` appear only as declarations I wrote, with no bodies.
Those declarations are not upstream code. The bodies that write `ret` are not in the file, so no
improvement to the verifier could soundly prove this entry. A correct verifier must refuse it, at the
latest because of calls to undefined functions.

Adversarial review (accepted): rule 2's "CUTLASS stays as calls" exception is for kernels that call
into CUTLASS from another library. Here the kernel *is* CUTLASS, so these components are device code
"from the SAME pinned commit of the same repo" and must be inlined, instantiated verbatim. I checked
this against the pinned headers, and the reviewer is right.

Why they were not inlined in this pass: the components for this one instantiation are spread over
about 25 pinned headers. Some line counts at 53cf432: transform/threadblock/predicated_tile_iterator.h
1887, predicated_tile_access_iterator.h 2118, regular_tile_iterator_pitch_linear.h 552,
transform/pitch_linear_thread_map.h 926, gemm/warp/mma_simt_tile_iterator.h 1890, mma_simt.h 263,
gemm/thread/mma_sm50.h 540, gemm/threadblock/mma_pipelined.h 439 plus mma_base.h 236,
epilogue/threadblock/epilogue.h 550 plus epilogue_base.h 236, epilogue/threadblock/predicated_tile_iterator.h
1414 plus _params.h 483, shared_load_iterator.h 223, epilogue/warp/fragment_iterator_simt.h 164,
tile_iterator_simt.h 785, output_tile_thread_map.h 646, linear_combination.h 527, array.h 2887,
numeric_conversion.h 8540, layout/matrix.h 1349, plus coord/tensor_ref/pitch_linear. Each is a
class template with partial specialisations chosen by layout and thread map. A verbatim
instantiation means choosing the right specialisation of each by hand and writing out an estimated
3000-6000 lines of member functions, `Array<>` operators, `NumericArrayConverter`s and thread-map
constants. Every one of those choices is a place where the port could silently stop being
upstream. That rewrite is far larger than a flattening and could not be checked with a compiler here
(no CUDA toolkit or CUTLASS build), so it was not done in this pass. Whatever form a later port
takes, the reader also stops much earlier, at namespaces/classes/templates (see the probes below), so
the verdict of the benchmark entry would not change today.

**Benchmark consequence:** treat this entry as "cannot be flattened under the rules (orchestration
only)". Its refusal is correct, but it is not evidence about the GEMM. To make it a real entry, a
later port must inline the components listed above for the instantiation below, verbatim, from 53cf432.

## Provenance

All files are from NVIDIA CUTLASS @ 53cf432ba9159479f80a175964ba06265c1e41a7 (BSD-3-Clause).

- Kernel body: `include/cutlass/gemm/kernel/gemm_universal.h` lines 454-693. That is
  `GemmUniversal<Mma, Epilogue, ThreadblockSwizzle>::invoke` / `operator()` / `run_with_swizzle`
  (2.x API); the pinned range is 465-693. The member types come from the same file: lines 76-85
  (`Mma`, `Epilogue`, `EpilogueOutputOp`, `ThreadblockSwizzle`, `ElementA/B/C`), 253-294 (`Params`)
  and 352-355 (`union SharedStorage`).
- Entry point: `include/cutlass/device_kernel.h` lines 93-108, `Kernel2<GemmKernel>`, which takes the
  dynamic shared memory base and calls `GemmKernel::invoke`.
- Host launcher: `include/cutlass/gemm/device/gemm_universal_base.h` lines 438-462:
  `block = dim3(GemmKernel::kThreadCount, 1, 1)`, `grid = params_.get_grid_dims()`,
  `Kernel2<GemmKernel><<<grid, block, kSharedStorageSize, stream>>>(params_)`. Params is built by
  `GemmUniversal::Params(args, ...)`, `UniversalParamsBase::init_grid_tiled_shape`
  (`params_universal_base.h` lines 115-122 and 222-255).
- Configuration: `include/cutlass/gemm/device/gemm_universal.h` (the template defaults) and
  `include/cutlass/gemm/device/default_gemm_configuration.h` lines 73-96 (the SIMT default).
  Shared memory sizes come from `gemm/threadblock/default_mma_core_simt.h` (RowMajor A / RowMajor B
  specialisation, `kPaddingM = simt_transpose_padding(32, 8, 32) = 4`), `gemm/threadblock/mma_base.h`
  lines 140-165, `epilogue/threadblock/epilogue_base.h` lines 137-168,
  `epilogue/warp/tile_iterator_simt.h` lines 43 and 107-113 (padding 4 * 4 + 1 = 17, because
  CUTLASS_SIMT_EPILOGUE_USE_SCALAR_STORES = 1) and `epilogue/warp/simt_policy.h`.
- Helpers inlined: `cutlass.h` line 96 (`NumThreadsPerWarp`) and lines 125-133
  (`canonical_warp_idx_sync`); `arch/synclog.hpp` lines 961-1271 (`synclog_print`, empty when
  CUTLASS_ENABLE_SYNCLOG is not defined); `gemm/threadblock/index_remat.h` lines 65-81
  (`RematerializeBlockIdxX/Y/Z`); `gemm/threadblock/threadblock_swizzle.h` lines 56-60 and 130-140
  (`GemmIdentityThreadblockSwizzle<1>`: constructor and `get_tile_offset(int)`); `semaphore.h`
  lines 52-112 (`Semaphore`, verbatim).
- Reference semantics: the CUTLASS host reference GEMM (`tools/util/include/cutlass/util/reference/host/gemm.h`):
  `D = alpha * A B + beta * C`. This is the formula of `epilogue::thread::LinearCombination`
  (ScaleType::Default).

Raw upstream copies are in the session scratchpad (`upstream/cutlass-gemm/include/...`), not in the repo.

## Instantiation

I used `cutlass::gemm::device::GemmUniversal<float, layout::RowMajor, float, layout::RowMajor, float,
layout::RowMajor>` with every other template argument left at its default. This is the plain fp32
SGEMM that CUTLASS builds when no options are given (for example the SIMT sgemm in the profiler and
`test/unit/gemm/device/*simt_f32*`). The defaults are:

- ElementAccumulator = float, OpClassSimt, ArchTag Sm70.
- ThreadblockShape GemmShape<128,128,8>, WarpShape GemmShape<32,64,8>, InstructionShape 1x1x1.
- 2 stages, so DefaultMma picks `MmaPipelined`. AlignmentA/B/C = 1.
- EpilogueOutputOp `LinearCombination<float, 1, float, float>`.
- ThreadblockSwizzle `GemmIdentityThreadblockSwizzle<1>`.

From that:

- WarpCount is 4x2x1, so kThreadCount = 256.
- Per-warp lane layout: 4x8 lanes, RowMajorInterleaved<2>, LaneMmaShape 4x4x1. Each thread accumulates
  64 values (`Array<float, 64>`).
- Shared memory: the main loop takes (132*16 + 16*128) * 4 = 16640 bytes and the epilogue takes
  16 * 145 * 4 = 9280 bytes. They share a union, so `kSharedStorageSize` = 16640 bytes.

Why fp32: the task rule says to prefer fp32 when the kernel supports it, and the GemmUniversal kernel
template is type-generic. The README row lists "fp16 operands with fp16 accumulator". That is the
tensor-op instantiation (OpClassTensorOp, Sm80, 128x256x64 tiles, MmaMultistage with cp.async,
ldmatrix and mma.sync). That instantiation shares this kernel body but has a different main loop and
epilogue, and it would add the blockers "tensor cores / async copy" and "inline PTX" inside the
library components.

Arguments: mode kGemm, batch_count 1 (no split-K), alpha = 1, beta = 1, lda = K = 16,
ldb = ldc = ldd = N = 128, no workspace (semaphore = nullptr), no gather/scatter indices. beta = 1 was
chosen so that the epilogue reads C (with beta = 0 LinearCombination skips the source).

Host-computed Params for M = 256, N = 128, K = 16:

- grid_tiled_shape = (2, 1, 1).
- swizzle_log_tile = 0 (template N = 1).
- kAlignK = max(128/32, 128/32) = 4. The cacheline rule does not apply because K % 32 != 0, so
  gemm_k_size = round_up(16, 4) = 16 and grid_tiled_shape.k() = ceil(16 / 16) = 1.

## Shapes

A [256, 16], B [16, 128], C [256, 128], D = ret [256, 128].

- M = 256 gives two 128-row threadblock tiles, so the grid has 2 blocks. Upstream would launch several
  CTAs, so the block index is exercised.
- N = 128 is one 128-column tile.
- K = 16 gives two 8-deep main-loop iterations, so the 2-stage pipeline runs its prologue, its steady
  state and its drain.
- No partial tiles, so all predicates are true.

Smaller is not possible with more than one block and every warp populated: a tile is 128x128 and all
8 warps own a 32x64 sub-tile of it. Launch: `grid 2 block 256`, plus 16640 bytes of dynamic shared
memory (not expressible in a lemma launch line).

## Changes made while flattening (check against upstream)

1. **Templates instantiated.** The configuration above was substituted:
   - `ElementA/B/C` are aliases for `float`.
   - `Mma` is an alias for an opaque class `cutlass::gemm::threadblock::MmaPipelined_f32_simt_128x128x8_32x64x8`
     (its full upstream type is spelled in a comment).
   - `Epilogue` is an alias for an opaque `cutlass::epilogue::threadblock::Epilogue_f32_simt_128x128`.
   - `EpilogueOutputOp` is `Epilogue::OutputOp` = opaque `LinearCombination_f32_1`.
   - `ThreadblockSwizzle` is `GemmIdentityThreadblockSwizzle<1>`.
   - The `template <>` headers of Kernel2 / GemmUniversal were dropped.
   - `#if defined(__CUDA_ARCH__)` resolved to the device branch (canonical_warp_idx_sync), and
     `__CUDA_ARCH__ >= 700` resolved to the `.acquire.gpu` / `.release.gpu` asm (Semaphore). Sm70+ is
     the ArchTag.
   - `CUTLASS_DEVICE` became `__forceinline__ __device__`, `CUTLASS_HOST_DEVICE` became
     `__forceinline__ __device__ __host__` and `CUTLASS_GLOBAL` became `__global__ static`.
   - `CUTLASS_PRAGMA_MMA_THROUGHPUT` expands to nothing (CUDA < 13.3), so it was dropped.
   - `CUTLASS_GRID_CONSTANT` is not used by Kernel2.
2. **RULE VIOLATION (see Status): CUTLASS library components left as calls, with porter-written declarations and no bodies.** Rule 2 does not allow this for a kernel that is itself CUTLASS.
   This covers:
   - The threadblock main loop `MmaPipelined` (its `IteratorA`/`IteratorB` = `PredicatedTileIterator`
     and their `Params(Layout)`, `FragmentC` = `Array<float, 64>` with `clear()`, `SharedStorage`,
     the constructor and `operator()`).
   - The `Epilogue` (`OutputTileIterator` = `epilogue::threadblock::PredicatedTileIterator` and its
     `Params(Layout)`, `SharedStorage`, the constructor and `operator()`).
   - `LinearCombination` (`Params(alpha, beta)`, the constructor and `set_k_partition`).
   - `layout::RowMajor(int ldm)` and `Array<T, N>::clear()`.

   The declared `SharedStorage` member arrays have the upstream sizes, so `sizeof(SharedStorage)` is
   the upstream 16640 bytes. Defaulted trailing parameters (`TransformA/B` of `MmaPipelined::operator()`)
   are not declared.

   Small value types were declared *with* their upstream bodies, trimmed to the members the kernel
   uses: `Coord<Rank, int>` (index array, default and array constructors, `at`), `make_Coord` (2 and 3
   arguments), `MatrixCoord`, `GemmCoord` and `enum class GemmUniversalMode`.
3. **Helpers inlined with their bodies verbatim.** These are `canonical_warp_idx_sync`,
   `arch::synclog_print` (empty), `RematerializeBlockIdxX/Y/Z`, `GemmIdentityThreadblockSwizzle<N>`
   (only its constructor and `get_tile_offset(int)`) and `Semaphore` (whole class). They are kept as
   functions and classes in their upstream namespaces.
4. **Kernel2, GemmUniversal::invoke, operator() and run_with_swizzle inlined into one `__global__`.**
   - `Operator::invoke(params, *shared_storage)` became `GemmUniversal op; op(params, shared_storage)`,
     which became `ThreadblockSwizzle threadblock_swizzle; run_with_swizzle(...)`. The three call levels
     are a comment, and the body of run_with_swizzle sits verbatim in a `{ }` block.
   - The reference parameter `SharedStorage &shared_storage` (bound to `*shared_storage`) has the same
     name as Kernel2's pointer, so its two uses are written `shared_storage->main_loop` and
     `shared_storage->epilogue` instead of `shared_storage.main_loop` and `shared_storage.epilogue`.
   - The unqualified `GemmUniversalMode::kX` (in scope inside namespace cutlass::gemm::kernel) is
     written `cutlass::gemm::GemmUniversalMode::kX`.
   - `canonical_warp_idx_sync()` is written `cutlass::canonical_warp_idx_sync()`,
     `Semaphore` is written `cutlass::Semaphore` and `MatrixCoord` is written `cutlass::MatrixCoord`.
   - `cutlass::arch::synclog_print();` follows the block, as in Kernel2.

   Nothing else in the body changed. That includes the dead mode branches (kBatched, kArray,
   kGemmSplitKParallel) and the split-K semaphore code (dead at grid_tiled_shape.k() = 1). Those
   branches are selected by run-time Params fields, so they were kept.
5. **RULE DEVIATION (not an allowed transformation): the by-value kernel parameter
   `typename Operator::Params params` was replaced.** Rule 3 allows only scalar runtime parameters to
   become const locals with the same name. `Params` is a struct, so this change is outside the rules.
   It was needed because a by-value struct parameter has no lemma launch form.
   - The kernel takes the four buffers `const float* A, const float* B, const float* C, float* ret`.
   - A local `Params params_host;` is filled field by field at the top of the body (struct `Params` =
     UniversalParamsBase members followed by GemmUniversal::Params members, same names and types, no
     default member initialisers). The values are the ones the host constructor computes for the
     chosen arguments. For the pointers this includes `const_cast<void*>`, as in the host constructor.
   - The body then sees only `Params const &params = params_host;`. This matches upstream, where
     run_with_swizzle receives `Params const &params`, and it means no write to `params` after
     initialisation is possible. This was added after review. Before it, `params` itself was a mutable
     local.
   - Iterator params are written `IteratorX::Params(layout::RowMajor(ld))`, as
     `make_Coord_with_padding(ld)` / the stride would give. Those constructors are opaque (see change 2).

6. `#include <cstdint>` was added for `int64_t` (upstream gets it through `cutlass/cutlass.h`).
7. `// lemma: shape` / `// lemma: launch Kernel2 grid 2 block 256` lines were added, together with a
   comment stating the 16640-byte dynamic shared memory. Host code was dropped. One comment of mine
   was reworded to avoid an apostrophe. The upstream comment `held in the 'D' tensor` was kept verbatim.

## Spec

`spec.py`: `gemm(A, B, C) = alpha * (A @ B) + beta * C` with alpha = beta = 1.0, written from the
reference GEMM definition. It has no spec gap: fp32 values are read as reals, and the kernel's
per-thread fma accumulation over k is a reordering of the same sum. No numerical check of
kernel against spec was possible: the reader stops at the front end, and the arithmetic sits entirely
inside the opaque CUTLASS components.

## Baseline verdict (re-run after the review fixes: unchanged)

`python benchmarks/production/run.py cutlass-gemm -v --timeout 300`: **refused, 0.1-0.2 s, stage
front-end**: `candidate rejected by the front-end: no backslashes (line continuations)`. The cause is
the `"\n"` in Semaphore's inline PTX strings.

I ran further probes on scratch copies only (never this kernel.cu). Each step removed one construct
and reran:

1. With the asm statements removed: `no character literals` (the upstream comment `'D'`, and before
   it was reworded, an apostrophe in one of my comments).
2. Then: `the name '__host__' is reserved`.
3. With `__host__` removed: `the name '__shfl_sync' is reserved`.
4. With `__shfl_sync` and `__syncthreads_and` removed: `clang: unknown type name 'int64_t'` (the
   include is not allowed, and the prelude has no int64_t).
5. With `int64_t` replaced by `long long`:
   `only function definitions may appear at the top level, found UnsupportedNAMESPACE cutlass`.

That is the structural wall: the reader takes only free functions. The file parses cleanly with
clang (`-x cuda --cuda-device-only -std=c++14` plus Lemma's prelude and declarations for `__host__`,
`__shfl_sync` and `__syncthreads_and`).

## Blockers (whole kernel, including what the opaque library components do in this instantiation)

In the flattened text:

1. **Inline PTX** (`Semaphore::fetch` `asm volatile ("ld.global.acquire.gpu.b32 ...")`,
   `Semaphore::release` `asm volatile ("st.global.release.gpu.b32 ...")`) with string literals.
   This code is dead at split-K 1, but it is present.
2. **Spin-wait**: `Semaphore::wait`: `while( __syncthreads_and(state != status) ) { fetch(); }`
   (block-wide vote). Dead at split-K 1.
3. **Warp shuffle**: `canonical_warp_idx_sync` uses `__shfl_sync(0xffffffff, threadIdx.x / 32, 0)`.
4. **Dynamic shared memory**: `extern __shared__ int SharedStorageBase[]` is reinterpret_cast to
   `union SharedStorage` (the main-loop and epilogue buffers alias the same bytes). The launch line
   has no dynamic-smem size.
5. **C++ front end**: namespaces; classes and structs with constructors, member functions and
   reference-returning accessors; templates (`Coord`, `make_Coord`, `Array`, the swizzle); `union`;
   `enum class`; `using` aliases; `__host__`; `int64_t` / `<cstdint>`; `static_cast` / `const_cast` /
   `reinterpret_cast` through `void*`; brace initialisation of coordinates; class-typed locals passed
   by value and copy-assigned (`iterator_C = iterator_D`); pointer arithmetic on a null pointer
   (`params.semaphore + block_idx`); early `return` under a block-uniform condition; comments with
   character literals.
6. **Addresses and control read from a parameter struct**: `params.mode`, `params.grid_tiled_shape`
   and `params.gemm_k_size` drive branches. The kArray branch reads the operand pointers from memory
   (`static_cast<ElementA * const *>(params.ptr_A)[k]`). The gather/scatter index pointers, when
   non-null, make the iterators' addresses data-dependent.
7. **Opaque CUTLASS library calls**: `MmaPipelined` (whole main loop), `Epilogue` (whole epilogue),
   their tile iterators, `LinearCombination`, `Array::clear`. Lemma cannot read the GEMM's arithmetic
   at all unless these are inlined (several thousand lines of templates) or given contracts.

Inside those components (what a full inlining would expose, SIMT fp32 instantiation):

8. Predicated tile iterators: predicate masks are computed from the problem extents and stored as
   packed bits in `uint32_t` words (bitwise ops), with byte-offset pointer increments precomputed in
   `Params`. The A tile is transposed into shared memory with padding (kPaddingM = 4).
9. A 2-stage software pipeline: global loads go to registers, then to shared memory with
   `__syncthreads()`, with double-buffered shared stages and double-buffered warp fragments. The loop
   runs over `gemm_k_iterations` computed at run time, with iterator `clear_mask` on the last
   iterations.
10. Warp-level SIMT MMA: each lane's position comes from the lane id through `RowMajorInterleaved<2>`
    (division, modulo and interleaving of lane bits). 128-bit vector loads from shared memory
    (`AlignedArray<float, 4>`). A per-thread 8x8 outer-product accumulation with fma, in a reduction
    order of k serial per thread.
11. Epilogue: the accumulator fragments are staged through shared memory (padded by 17 floats, scalar
    stores), re-read by `SharedLoadIterator`, then `alpha * acc + beta * source` is applied and the
    result is written with predicated global stores.

## Faithfulness concerns

- The main loop and the epilogue are opaque declarations. The flattened file contains no GEMM
  arithmetic, only the kernel's orchestration. A proof of this file would require Lemma to model
  `MmaPipelined` / `Epilogue` or the benchmark to inline them.
- `Params` became a local struct filled with hand-computed host values (gemm_k_size = 16,
  grid_tiled_shape = (2, 1, 1), log_tile 0). The iterator Params are opaque constructors over a
  `RowMajor(ld)` layout.
- The 16640-byte shared memory size was computed by hand from the CUTLASS headers. It could not be
  checked with a compiler.
- I chose fp32 SIMT, while the README row lists fp16 tensor-op. alpha = beta = 1 is my choice.

Blockers added after the adversarial review (real, checked against the pinned headers):

12. **Run-time path selection in the epilogue**: `Epilogue::operator()` branches on
    `output_op.is_source_needed()` (beta != 0, a Params value), so whether C is read at all depends
    on a parameter. `LinearCombination::set_k_partition` makes beta effectively 1 for k-partitions > 0.
13. **Byte-offset pointer arithmetic**: the tile iterators' predicate masks depend on Params-derived
    extents and on `clear_mask`. The iterators advance by precomputed byte increments (`inc_strided`,
    `inc_next`, `inc_advance` in the iterator Params) through `char*` / `LongIndex` casts.
14. **Shared-memory 128-bit vector loads**: `AlignedBuffer` / `AlignedArray<float, 4>` with
    `alignas(16)`. `MmaSimtTileIterator` (LaneMmaShape 4x4) reads float4 from shared memory. The
    reader allows float4 reads only from inputs or from earlier-launch buffers.

## Review response

- must_fix 1 (inline the CUTLASS components): accepted as correct. Not carried out in this pass; see
  Status. The entry is marked as not flattenable under the rules.
- must_fix 2 (Params): accepted. Change 5 is now labelled a rule deviation. The body sees
  `Params const &params`.

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked on the CUTLASS headers.

As written: `catastrophic error: cannot open source file "cstdint"`. With the host include replaced by typedefs
in a scratch copy the only remaining error is `ptxas fatal : Unresolved extern function '..cutlass..gemm..
threadblock..MmaPipelined_f32_simt_128x128x8_32x64x8..IteratorA..Params..'`: the mock CUTLASS classes of
"Minimal declarations of CUTLASS library types" (kernel.cu lines 33 onward, `namespace cutlass`) have no
bodies, and the kernel calls them (the main loop, the tile iterators and `LinearCombination` stay calls).
Real bodies mean the real CUTLASS headers.

No change was made to kernel.cu or meta.json: the mechanical fixes (typedefs for the fixed-width integers,
libcu++ headers instead of the host ones, deleting redeclarations of NVRTC built-ins) would not make the text
accepted, and the real CUTLASS / CuTe headers are not on the gate's include path
(`nvrtc_check.py --where` lists the CUDA toolkit runtime headers and CCCL only; CUTLASS and CuTe are separate
header-only packages, neither is installed here).
