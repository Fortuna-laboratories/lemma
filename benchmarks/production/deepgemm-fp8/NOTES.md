# deepgemm-fp8

DeepGEMM SM90 FP8 GEMM with 1D2D scaling (`deep_gemm.fp8_gemm_nt` on Hopper, fp32 scales,
recipe (1, 128, 128)):

    D[m, n] = sum_k (A[m, k] * SFA[m, k / 128]) * (B[n, k] * SFB[n / 128, k / 128])      (bf16 out)

A is M x K fp8 e4m3 quantized per token per 128 channels, B is N x K fp8 e4m3 quantized per
128 x 128 block. The kernel computes each 128-deep k-block with WGMMA on the raw fp8 values, then
"promotes" the fp32 partial products into a register accumulator multiplied by `sfa * sfb`.

## Provenance (deepseek-ai/DeepGEMM @ 09e7d8e7edfb12b84042526bff814844b2c1dbbf, MIT)

- `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh`
  - L26-L35 `dispatch_num_former_iters` -> instantiated helper
  - L37-L448 `sm90_fp8_gemm_1d2d_impl` -> the kernel
- Helpers inlined from the same commit (`deep_gemm/include/deep_gemm/...`):
  - `common/types.cuh` L13-L21 (`GemmType`), L31-L37 (`is_k_grouped_contiguous`)
  - `common/math.cuh` L20-L43 (`ceil_div`, `constexpr_ceil_div`, `align`, `constexpr_align`, `constexpr_gcd`)
  - `common/utils.cuh` L11-L22 (`utils::PatternVisitor`)
  - `common/packing.cuh` L8-L12 (`get_smem_pack_factor`)
  - `common/tma_copy.cuh` L12-L15 (`get_inner_block_atom_size`), L17-L22 (`LoadOps<2>`), L40-L89 (`copy_nd`), L91-L104 (`copy`)
  - `ptx/utils.cuh` L17-L21 (`get_lane_idx`), `ptx/wgmma.cuh` L7-L23 (`warpgroup_arrive/commit_batch/fence_operand/wait`)
  - `ptx/ld_st.cuh` L45-L54 (`SM90_U32x2_STSM_N`), L149-L157 (`ld_shared(const float*)`, `st_shared(const float*, float)`)
  - `comm/barrier.cuh` L25-L30 (`cluster_sync_with_relaxed_arrive`)
  - `mma/sm90.cuh` L14-L31 (`FP8MMA`), L32-L75 (`FP8MMASelector`, resolved), L195-L209 (`make_smem_desc`)
  - `scheduler/gemm.cuh` L8-L12 (`IndexType`), L14-L25 (`get_num_1d_blocks_per_group`, evaluated), L30-L321 (`Scheduler`)
  - `common/exception.cuh` L25-L31 (`DG_TRAP_ONLY_DEVICE_ASSERT`, inlined), `DG_STATIC_ASSERT` (dropped, see below)
- Host side (read only, for the instantiation and launch):
  - `csrc/apis/gemm.hpp` L79-L135 `fp8_fp4_gemm_nt` (SM90 + fp32 SF + gran_n = 128 -> `sm90_fp8_gemm_1d2d`), L847 (`compiled_dims = "nk"` default)
  - `csrc/apis/layout.hpp` L11-L87 `transform_sf_into_required_layout` (SFA -> MN-major TMA-aligned; SFB untouched)
  - `csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp` L29-L135 (template arguments, grid/block/cluster/smem, TMA descriptors)
  - `csrc/jit_kernels/heuristics/common.hpp` `get_best_config`, `csrc/jit_kernels/heuristics/sm90.hpp` (layout candidates, storage/pipeline/launch configs), `heuristics/utils.hpp` `get_swizzle_mode`
- Reference semantics: `tests/generators.py` / `deep_gemm/utils/math.py` (`per_token_cast_to_fp8`, `per_block_cast_to_fp8`; the reference is `x @ y.T`).

## Instantiation and why

`sm90_fp8_gemm_1d2d_impl<cute::UMMA::Major::K, SHAPE_M = 0, SHAPE_N = 32, SHAPE_K = 256, kNumGroups = 1,
BLOCK_M = 64, BLOCK_N = 16, BLOCK_K = 128, kSwizzleAMode = 128, kSwizzleBMode = 128, kSwizzleDMode = 32,
kNumStages = 16, kNumTMAThreads = 128, kNumMathThreads = 128, kNumTMAMulticast = 1, kIsTMAMulticastOnA = false,
kNumSMs = 132, GemmType::Normal, cutlass::bfloat16_t>`

- The kernel has no fp32 data path: A/B are fp8 e4m3 (read as reals), scales fp32, D bf16 (the kernel
  asserts bf16 output). `GemmType::Normal` is the plain `fp8_gemm_nt` path.
- This is exactly what the host would JIT for M = 64, N = 32, K = 256 on an H100 SXM (132 SMs), with the
  default `compiled_dims = "nk"` (so SHAPE_M = 0, SHAPE_N, SHAPE_K compiled in). I re-ran the SM90 heuristic
  (`get_layout_candidates` + `get_layout_info` cost model + `get_pipeline_config`) in a small script: it picks
  block_m 64, block_n 16, block_k 128 (fixed for fp8), cluster 1x1 (multicast is disabled when there is a
  single wave), 16 stages (capped by kNumMaxStages), smem 170248 bytes; swizzle A/B = 128 (128-byte K rows),
  swizzle D = get_swizzle_mode(16 * 2 bytes) = 32; 128 math threads because block_m <= 64.
- SFB from `per_block_cast_to_fp8` is [ceil(N/128), K/128] contiguous, which SM90 leaves untouched, so
  `get_major_type_ab(sfb)` = K-major -> kMajorSFB = Major::K.
- kMustUseUniformedScaleB = (128 % 16 == 0) = true: every BLOCK_N tile lies inside one 128-row SFB block,
  so the `not kMustUseUniformedScaleB` code (second scale row) is dead for this configuration.

## Shapes

a [64, 256] (fp8), sfa [2, 64] (fp32; the MN-major, TMA-aligned layout the host transform produces:
element (m, kb) at kb * 64 + m), b [32, 256] (fp8), sfb [1, 2] (fp32), ret [64, 32] (bf16).
- M = 64: one BLOCK_M tile, so the single math warp group's four warps all store (do_wgmma_store), and
  the heuristic chooses BLOCK_M = 64 (M <= 32 would switch to block_m 16/32, a different and rarer layout).
- N = 32: two BLOCK_N = 16 tiles, so two of the persistent CTAs get a tile (the rest exit the scheduler
  loop immediately). N % 8 == 0 as the kernel traps otherwise; N*2 bytes is a 16-byte multiple for TMA.
- K = 256: two k-blocks of 128 (the pipeline advances through two stages; two scale columns).
Launch: grid 132 (num_sms, persistent), block 256, cluster 1, 170248 bytes dynamic shared memory.
The `// lemma: launch` line cannot express the dynamic shared memory size or the cluster.

## Spec

`spec.py` dequantizes and contracts with `lm.einsum` over (kb, c), reading `sfa[kb, m]` and `sfb[0, kb]`
(with N = 32 < 128 every row is in SFB row n // 128 = 0; written that way, documented in the spec).
Checked numerically against numpy (`A * repeat(sfa) @ (B * repeat(sfb))^T`): max abs error 1.2e-5 at fp32.
Spec gaps: fp8 e4m3 inputs and the bf16 output rounding (`__float22bfloat162_rn`) are read as reals,
which is Lemma's convention; WGMMA's internal fp8 x fp8 -> fp32 accumulation precision (Hopper's
fp8 WGMMA accumulates with reduced precision, the reason for the per-k-block promotion) is not
modelled. Nothing else is missing on the spec side.

## Changes made while flattening (check against upstream)

1. Template arguments of the kernel written as `constexpr` locals with the same names at the top of the
   kernel body (kMajorSFB, SHAPE_M/N/K, kNumGroups, BLOCK_M/N/K, kSwizzle{A,B,D}Mode, kNumStages,
   kNumTMAThreads, kNumMathThreads, kNumTMAMulticast, kIsTMAMulticastOnA, kNumSMs, kGemmType), so every use
   is verbatim; `template<>` header dropped; `cd_dtype_t` dropped (only used in a static assert).
   `__launch_bounds__(kNumTMAThreads + kNumMathThreads, 1)` became `__launch_bounds__(128 + 128, 1)`.
   `CUTLASS_GLOBAL` kept (defined as `__global__`).
2. Runtime scalars `shape_m, shape_n, shape_k` removed from the parameter list and declared at the top of
   the body with their values 64, 32, 256. They are NOT `const`: the kernel assigns them on the next lines
   (`shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;`), so `const` would not compile.
3. Parameters renamed after spec buffers: `tensor_map_a -> a`, `tensor_map_b -> b`, `tensor_map_d -> ret`,
   `tensor_map_sfa -> sfa` (all uses `&tensor_map_x` renamed); `sfb` kept; `grouped_layout` kept (nullptr
   on this path; no spec buffer).
4. `#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900)) or defined(__CLION_IDE__)` resolved to its true
   branch; the `#else` trap branch dropped.
5. All `DG_STATIC_ASSERT` lines dropped (compile-time asserts, all true for this configuration).
   `DG_TRAP_ONLY_DEVICE_ASSERT(shape_n % 8 == 0)` inlined as its macro body
   `do { if (not (shape_n % 8 == 0)) asm("trap;"); } while (0);`.
6. `if constexpr` resolved: `kNumTMAMulticast > 1` (final empty-barrier round) dropped; the three
   `not kMustUseUniformedScaleB` blocks dropped (the `num_former_iters`/`num_full_iters` override, the
   `scale_b_1` load, the `scale_0_1/scale_1_1` assignment; the declarations `scale_b_1`, `scale_0_1`,
   `scale_1_1` stay, uninitialized, as upstream); `empty_barrier_arrive` keeps its `kNumTMAMulticast == 1`
   arm; `kSwizzleDMode > 0` keeps the swizzle arm (padding arm dropped); `kGemmType == GemmType::Batched`
   keeps the 2-D TMA store arm.
   The plain (non-constexpr) conditional `(kNumTMAMulticast > 1) ? comm::cluster_sync_with_relaxed_arrive() : __syncthreads();`
   is kept as written.
7. `using WGMMA = typename mma::sm90::FP8MMASelector<BLOCK_N>::type;` -> `using WGMMA = mma::sm90::FP8MMA;`
   with `FP8MMA` the instantiated `FP8MMA<16, cute::SM90::GMMA::MMA_64x16x32_F32E4M3E4M3_SS_TN>` (its `MMA`
   argument as a member alias so `MMA::fma` stays verbatim; `call_fma_impl`'s pack `d[Idx]...` instantiated as
   `d[0], ..., d[7]`, `cute::make_index_sequence<N_ / 2>` as `<16 / 2>`).
8. Calls whose template argument lists only selected an instantiation lost them:
   `math::align<uint32_t>(...)` -> `math::align(...)`; `sched::Scheduler<...>(...)` -> `sched::Scheduler(...)`;
   every `scheduler.[template ]get_global_idx<...>(...)` -> `scheduler.get_global_idx(...)` (all
   instantiations have the same `GemmType::Normal` body `return block_idx * block_size;`);
   `dispatch_num_former_iters<0, kGap, kEnd>(...)` -> `dispatch_num_former_iters(...)`;
   `ptx::warpgroup_wait<0>()` -> `ptx::warpgroup_wait()` (`"n"(N)` -> `"n"(0)`);
   `ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy` -> `ptx::SM90_U32x2_STSM_N::copy`.
   The three `tma::copy<...>` calls became calls of named instantiations (A: `copy__128_64_128__nv_fp8_e4m3_false`,
   SFA: `copy__64_128_0_float_false`, B: `copy__128_16_128__nv_fp8_e4m3_false`), each calling its
   `copy_nd__..._2` instantiation; `get_smem_pack_factor<T>` and `get_inner_block_atom_size<...>` likewise named
   per instantiation, with `cute::is_same_v<T, cutlass::float_e2m1_t>` written as its value `false`.
   Inside instantiated helpers, template parameters are again `constexpr` locals of the same names.
   `copy_nd`: `if constexpr`-free; the `#if __CUDA_ARCH__ >= 1000` (2-SM) arm dropped, the `>= 900` multicast
   arm kept inside the runtime `else`; `kIs3DTMA = false` arm of `copy`.
9. `dispatch_num_former_iters` instantiated for <0, kGap = 2, kEnd = 0> (kShouldOptimize = false); the
   recursive `if constexpr (kNumFormerIters + kGap <= kEnd)` is false and dropped. Its `func_t` (the closure
   type of the kernel's generic lambda) cannot be named, so it stays `template <typename func_t>`.
   `utils::PatternVisitor<FuncT>` stays a class template for the same reason (deduced from lambdas, CTAD).
10. `Scheduler` instantiated as a non-template struct with its template parameters as `static constexpr`
    members (kNum1DBlocksPerGroup = get_num_1d_blocks_per_group<...>() evaluated: 8, as 8*64 + 17*16 = 784
    beats 16*64 + 9*16 = 1168); `if constexpr` chains resolved to the `GemmType::Normal` arms (constructor,
    `get_swizzled_block_idx` (`kIsMulticastOnA = false` arm), `get_global_idx`, `get_next_block` (final `else`),
    `is_tma_multicast_valid`, `is_computation_valid`); `#if __CUDA_ARCH__ < 1000` kept as true;
    `get_next_k_group` and `get_aligned_effective_m_in_block` dropped (never called for Normal);
    the `DG_STATIC_ASSERT`s and `#pragma clang/ide diagnostic` lines dropped. All data members kept.
11. `make_smem_desc<PointerType>` instantiated with `__nv_fp8_e4m3*` (its only instantiation).
12. CUTLASS macros `CUTLASS_DEVICE`, `CUTLASS_HOST_DEVICE`, `CUTLASS_GLOBAL` kept and `#define`d to their
    `cutlass/detail/helper_macros.hpp` NVCC values.
13. Minimal declarations added (not upstream; each a blocker): CUDA built-ins and header types not in
    Lemma's prelude (`__host__`, `__launch_bounds__`, `__grid_constant__`, `__align__`, `__nv_fp8_e4m3`,
    `float2`, `__nv_bfloat162`, `__float22bfloat162_rn`, `__shfl_sync`, `__syncwarp`,
    `__cvta_generic_to_shared`, `min(unsigned, unsigned)`, `cudaGridDependencySynchronize`); CUTLASS
    (`ClusterTransactionBarrier`, `fence_barrier_init`, `NamedBarrier`, `warpgroup_reg_alloc/dealloc`,
    `bfloat16_t`); CuTe (`TmaDescriptor`, `Int`, `index_sequence`/`make_index_sequence`, `UMMA::Major`,
    `GmmaDescriptor`, `GMMA::ScaleOut`, `MMA_64x16x32_F32E4M3E4M3_SS_TN::fma`, `TMA::CacheHint*`,
    `SM90_TMA_LOAD_2D`, `SM90_TMA_LOAD_MULTICAST_2D`, `SM100_TMA_2SM_LOAD_2D`, `SM90_TMA_STORE_2D`,
    `prefetch_tma_descriptor`, `tma_store_wait/fence/arrive`, `elect_one_sync`, `block_rank_in_cluster`,
    `cluster_arrive_relaxed`, `cluster_wait`). `#include <cstdint>`, `<cstddef>`, `<utility>` (std::forward,
    used by PatternVisitor) and `<cuda_bf16.h>` added.
14. Nothing else: arithmetic, loops (including `#pragma unroll` / `#pragma unroll 8`), indexing, barriers,
    inline asm, shared-memory layout and the persistent scheduling loops are as upstream.

## Baseline verdict

`python benchmarks/production/run.py deepgemm-fp8 -v --timeout 300`: **refused, 0.2 s, stage front-end**:

    candidate rejected by the front-end: no backslashes (line continuations)

(the `\n` inside the inline-PTX string literals, e.g. `asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory")`).

Probing in scratch (not in the benchmark): with the `\n`s removed the next refusal is `no string literals`
(the asm strings). The text screen would then also refuse the `#include <cstdint>/<cstddef>/<utility>` lines,
the function-like `#define`s, every `__`-name outside Lemma's prelude and `asm`. Handing the file directly to
libclang with Lemma's prelude and flags shows the parse needs C++17 (`utils::PatternVisitor(...)` uses class
template argument deduction; Lemma passes `-std=c++14`) and a standard library (`stddef.h` not found); with
both supplied (scratch only) the file parses cleanly, so the declarations are sufficient.

## Blockers (whole kernel)

1. Inline PTX everywhere (`asm` / string literals): `get_lane_idx` (`mov.u32 %laneid`), `wgmma.fence`,
   `wgmma.commit_group`, `wgmma.wait_group`, `warpgroup_fence_operand` (empty asm with "+f"), `ld.shared.f32`,
   `st.shared.f32`, `stmatrix.sync.aligned.x2.m8n8`, the `trap` assert. Lemma would need a semantics for each
   (most are memory moves or fences that could be given meaning; `stmatrix` is a warp-collective transpose store).
2. Tensor cores: `WGMMA::wgmma` -> CuTe `MMA_64x16x32_F32E4M3E4M3_SS_TN::fma` (wgmma.mma_async m64n16k32 e4m3,
   operands addressed through 64-bit shared-memory descriptors `GmmaDescriptor` with bitfields, swizzle-128B
   layout, `scale_d = k` so the first k-step overwrites). Lemma would need the warpgroup-collective MMA's
   fragment layout (which accumulator register of which lane holds which (row, col)) and descriptor decoding.
3. Async copy / TMA: `SM90_TMA_LOAD_2D::copy` through opaque `CUtensorMap` descriptors built on the host
   (box sizes, swizzle, OOB fill), `SM90_TMA_STORE_2D::copy` of D, `prefetch_tma_descriptor`,
   `tma_store_wait/fence/arrive`. The global buffers a, b, sfa, ret are never addressed by the kernel at all:
   Lemma would need to model tensor maps as (buffer, shape, strides, box, swizzle).
4. mbarrier pipeline / spin-waits: `ClusterTransactionBarrier` init/wait(phase)/arrive/arrive_and_expect_tx
   on a 16-stage ring (`stage_idx`, `phase ^= ...`), `fence_barrier_init`, producer/consumer warp
   specialization (one elected TMA thread vs. 128 math threads). Synchronization is by barrier phases, not
   `__syncthreads`.
5. Named barriers `NamedBarrier::sync(128, 0/1)` (subset-of-block barriers), `__syncwarp`, `__shfl_sync`
   (used to broadcast warp/warpgroup index and descriptor words), `cute::elect_one_sync`.
6. Persistent scheduling: `while (scheduler.get_next_block(...))` with data-dependent trip count over
   `current_iter * kNumSMs + blockIdx.x`, early `return false`, `continue` inside loops; a stateful
   struct (`Scheduler`) with member updates; swizzled block order.
7. Dynamic shared memory: `extern __shared__ __align__(1024) uint8_t smem_buffer[]` carved by
   `reinterpret_cast` into typed regions (D, A/B stages, SFA stages, SFB, barriers) via lambdas
   (`PatternVisitor`); byte-address arithmetic for the swizzled D tile (`col ^= row % ...`, XOR).
8. Lambdas and templates: generic lambdas (`[&](auto _)`), lambdas capturing by reference and mutating
   captured state (`advance_pipeline`), class template argument deduction, member functions, unsigned
   `uint32_t` / `uint8_t*` / `uint64_t` types, `static constexpr` locals, `reinterpret_cast`, bitfields.
9. Rounding / narrow types: fp8 e4m3 operands, `__float22bfloat162_rn` packing two bf16 into 32 bits and
   reinterpreting as `uint32_t` for `stmatrix`.
10. Register reconfiguration `warpgroup_reg_alloc/dealloc<N>`, `cudaGridDependencySynchronize` (PDL) - no-ops
    semantically but unknown calls.
11. Launch form: no dynamic-shared-memory or cluster field in `// lemma: launch`; parameters are
    `cute::TmaDescriptor` by value (`__grid_constant__`), not `float*`; `grouped_layout` is an unbound `int*`
    (nullptr); `sfb` is a non-const `float*` input.
12. Front end: C++17 needed (CTAD); system headers needed (`<cstdint>`, `<utility>`); function-like macros.
13. Proof side (after reading): the k-sum is split into 2 k-blocks x 4 WGMMA k-steps of 32 with an
    fp32 promotion `final_accum += (sfa * sfb) * accum` per k-block, i.e. a blocked sum with a scale factored
    out of each block - a rewrite the prover would need (`sum_kb s(kb) * sum_c x*y`).

## NVRTC

Still rejected by `nvrtc_check.py`, status: blocked on the CUTLASS / CuTe headers.

As written: `catastrophic error: cannot open source file "cstdint"`. With the host includes replaced by typedefs
in a scratch copy, the next errors are mechanical (redefinitions of `float2`, `__nv_bfloat162`, `nv_bfloat162`
(already in `<cuda_bf16.h>`), `__shfl_sync` / `__syncwarp` "redefinition of default argument"; unannotated
`constexpr` helpers such as `get_inner_block_atom_size__128_128_1__nv_fp8_e4m3()` "host functions are not allowed
in JIT mode", which `-default-device` would accept). Behind them the mock `namespace cutlass`, `cute` (kernel.cu
lines 69-161: TMA, UMMA, SM90 GMMA) are declarations without bodies; that is the part only the real CuTe /
CUTLASS headers can replace. The ptxas stage was not reached in the scratch run.

No change was made to kernel.cu or meta.json: the mechanical fixes (typedefs for the fixed-width integers,
libcu++ headers instead of the host ones, deleting redeclarations of NVRTC built-ins) would not make the text
accepted, and the real CUTLASS / CuTe headers are not on the gate's include path
(`nvrtc_check.py --where` lists the CUDA toolkit runtime headers and CCCL only; CUTLASS and CuTe are separate
header-only packages, neither is installed here).
