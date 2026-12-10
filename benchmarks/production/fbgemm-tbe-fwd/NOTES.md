# fbgemm-tbe-fwd: FBGEMM table-batched embedding bags forward (split, unweighted, SUM pooling)

## Provenance

Pinned commit: pytorch/FBGEMM @ 8fb890967b91dbdf07ae75d9ddd26cce01fbb1d9 (BSD-3-Clause). All
paths below are under `fbgemm_gpu/`.

| upstream file | lines | used for |
|---|---|---|
| codegen/training/forward/embedding_forward_split_kernel_template.cu | 560-868 | the kernel template (pinned range) |
| same | 65-139 | Jinja macro `load_and_accumulate`, expanded into the kernel |
| same | 282-549 | Jinja macro `embedding_pool_or_store`, expanded into the kernel |
| same | 9-25 | Jinja `set`s naming the kernel (`split_embedding_codegen_forward_unweighted_kernel`) |
| codegen/training/forward/embedding_forward_split_template.cu | 214-345, 805-850 | host dispatch (`DISPATCH_OPTIMAL_LEGACY_FORWARD_KERNEL`, `DISPATCH_KERNEL_FOR_CACHE_CASE`) and the launch: grid, block, no shared memory |
| codegen/genscript/jinja_environment.py | 61-84, 192-289, 444-475 | `items_per_wave32 = 128`, `get_max_vecs_template_configs`, `dispatch_non_vec_blocking_kernel` (which (kMaxVecsPerThread, kSubwarpDivisor) a given max_D gets), `has_experimental_support`, `is_valid_gwd_config` |
| include/fbgemm_gpu/embedding_forward_template_helpers.cuh | 44-48 | `SHFL_SYNC`, `kCacheLocationMissing`, `kForwardMaxThreads = 512` |
| include/fbgemm_gpu/embedding_common.h | 34-43 | `PoolingMode`, `PlacementType` |
| include/fbgemm_gpu/utils/cuda_prelude.cuh | 46-48, 50, 82, 105-118 | `FBGEMM_USE_SUBWARP_SHUFFLE` (defined for CUDA), `DEVICE_INLINE`, `kFullWarpMask`, `shfl_sync` |
| include/fbgemm_gpu/utils/warp_size.h | 34-35 | `kWarpSize = 32` (!USE_ROCM) |
| include/fbgemm_gpu/utils/tensor_accessor.h | 408, 389-391 | `overflow_safe_int_t = int64_t`; `namespace pta = at` without FBGEMM_GPU_MEMCHECK |
| include/fbgemm_gpu/utils/fixed_divisor.cuh | 15-96 | `FixedDivisor` |
| include/fbgemm_gpu/utils/vec4.cuh | 40-104, 123-142, 207-209, 256-270 | `Vec4T`, `Vec4BaseT`, `Vec4T<float>` members used |
| include/fbgemm_gpu/utils/weight_row.cuh | 48-65, 494-531 | `dequantize_load`, `WeightRowAccessor` |
| fbgemm_gpu/split_table_batched_embeddings_ops_training.py | 337, 393, 430 | `weights_uvm` etc. are `torch.empty(0)` when every table is on the device |

Raw copies, and the template rendered by Jinja for this configuration
(`rendered_split_unweighted.cu`, produced by a small script that renders the pinned template
with jinja2 3.1.6 and the upstream helper values), are in the scratchpad
(`upstream/fbgemm-tbe-fwd/`), not in the repo.

The kernel is NOT a plain file: it is a Jinja template rendered at build time into one
`gen_embedding_forward_{dense,split,ssd}_{weighted,unweighted}[_nobag][_vbe]_codegen_cuda.cu`
per configuration. kernel.cu is the rendering for one configuration (below), then instantiated.

## What the kernel computes

TBE forward: T embedding tables stored back to back in one flat buffer (`dev_weights`, table t
at `weights_offsets[t]`, rows of `D_t = D_offsets[t + 1] - D_offsets[t]` features). `offsets`
has T * B + 1 entries, table-major: bag b_t = t * B + b holds
`indices[offsets[b_t] .. offsets[b_t + 1])`. The output is `[B, total_D]`:

    ret[b, D_offsets[t] + d] = sum_{k in bag (t, b)} table_t[indices[k], d]   (SUM pooling)

Structure: a group of kThreadGroupSize = 8 lanes (threadIdx.x) per bag, 64 groups per block
(threadIdx.y), grid-striding over bags. The 8 lanes cooperatively load 8 indices of the bag
(`idx * D_emb`), then loop over them, broadcasting lane j's row offset with `__shfl_sync`
(subwarp width 8, mask from threadIdx.y), each lane reading float4 slice
`(i * 8 + lane) * 4` of the row and accumulating it into a `Vec4T<float>` register; finally
each lane multiplies by `inv_L` (1 for SUM) and stores its float4 at `ret[b][D_start + d]`.
Lanes whose slice lies beyond D do nothing.

## Instantiation

Jinja: dense = False, ssd = False (so "split"), weighted = False, nobag = False, vbe = False,
is_gwd = False, is_index_select = False, is_rocm = False. C++ template:
`split_embedding_codegen_forward_unweighted_kernel<emb_t = float, cache_t = float,
output_t = float, use_lxu_cache = false, index_t = int32_t, kMaxVecsPerThread = 1,
kSubwarpDivisor = 4>`.

- fp32 rows (fp16 and fp8 rows are also dispatched; fp32 preferred).
- `use_lxu_cache = false`: the host passes it when there is no LXU cache
  (`DISPATCH_KERNEL_FOR_CACHE_CASE`); every table is `PlacementType::DEVICE`.
- index_t = int32_t: both int32_t and int64_t are instantiated (bulk_template_instantiations).
- CUDA build: `FBGEMM_USE_SUBWARP_SHUFFLE` is defined (cuda_prelude.cuh 46-48) and
  kWarpSize = 32, so with max_D = 8 <= 32 the dispatcher (dispatch_non_vec_blocking_kernel,
  subwarp configs first) picks kFixedMaxVecsPerThread = 1, kSubwarpDivisor = 4,
  kThreadGroupSize = 8. split has experimental (TBE v2) support, so the legacy dispatcher
  (max 1024) is used; it has the same small-D branches.
- pooling_mode = SUM (0). MEAN uses the same kernel text with pooling_mode = 1; the spec cannot
  express it (see spec gaps).

## Shapes

T = 2 tables, B = 2. Table 0: 4 rows x D = 8; table 1: 4 rows x D = 4 (D multiples of 4 as TBE
requires; mixed D so lanes with slices beyond D exist in both tables, and table offsets /
column offsets are non-trivial). dev_weights fp32 [48]; weights_offsets int64 [0, 32];
D_offsets int32 [0, 8, 12]; weights_placements int32 [0, 0] (DEVICE); indices int32 [14] =
[1, 3, 0, 2, 3, 1, 0, 2, 2, 3, 1, 3, 0, 3]; offsets int32 [5] = [0, 2, 11, 11, 14], i.e. bag
sizes 2, 9 (> 8, so the `l_start` loop runs twice and the second chunk is partial), 0 (an
empty bag), 3. uvm_weights [0], lxu_cache_weights [0, 0], lxu_cache_locations [0] (empty, as
upstream allocates them without UVM/cache; lxu_cache_weights is `torch.zeros(0, 0)`,
split_table_batched_embeddings_ops_training.py lines 4590-4594). Output ret [2, 12].
Launch: total_B = 4; grid = cap_grid_dim_x(ceil(4 / (512 / 8))) = 1; block = dim3(8, 64),
written as `block 512` because the launch grammar takes a 1-D block. No dynamic shared memory.
Only 4 of the 64 lane groups have a bag; upstream would also use one block at this size (more
than one block needs total_B > 64).

## Flattening changes (each checkable against the rendered template and the helper headers)

1. [rule 1] Rendered the Jinja template for the configuration above (all `{% if %}` resolved
   by Jinja itself, the two macros expanded at their call sites). Only the kernel (template
   lines 560-868 after rendering) is kept: the `#include`s, `using Tensor`, and the explicit
   instantiation section (869-1066) are dropped. Whitespace and line breaks of the rendering
   were re-indented (Jinja's `{%-` leaves statements glued on one line); tokens are unchanged.
2. [rule 1] Dropped the `template <...>` header; substituted `emb_t`, `cache_t`, `output_t` ->
   `float`, `index_t` -> `int32_t` (parameter types, `const emb_t* __restrict__ weights`,
   `Vec4T<cache_t> accumulators`, `output_t* output_`, `WeightRowAccessor<emb_t, cache_t>`).
   `kMaxVecsPerThread` -> `1` in `static_cast<int32_t>(kMaxVecsPerThread)`, `kSubwarpDivisor`
   -> `4` in `static_cast<int32_t>(kWarpSize / kSubwarpDivisor)`.
3. [rule 5] Removed the two `static_assert(...)` lines (compile-time asserts on the template
   constants).
4. [rule 1] `#ifdef FBGEMM_USE_SUBWARP_SHUFFLE` resolved to its first branch (defined on CUDA):
   kept `shfl_sync_mask = ((1L << kThreadGroupSize) - 1) << (threadIdx.y % ... )`, dropped
   `= 0xffffffffu`.
5. [rule 1] `if constexpr (std::is_same_v<emb_t, uint8_t>) { D_emb += kINT8QparamsBytes; }`
   dropped (false for float).
6. [rule 1] `if constexpr (! use_lxu_cache) { A } else { ... }` -> `{ A }` (use_lxu_cache =
   false; the block braces are kept so scoping is unchanged; the else branch with its three
   cache-rate expansions is dropped).
7. [rule 1] `if constexpr (!std::is_same_v<output_t, uint8_t>) { A } else { INT8 path }` ->
   `{ A }` (output_t = float; the INT8 quantize-and-store branch is dropped).
8. [rule 3] Renamed the output accessor `output` -> `ret` (the spec's output name), in the
   parameter and in `&output[b][D_start]`. Other parameters keep their names.
9. [rule 3] `int64_t pooling_mode` removed from the parameter list and declared as
   `const int64_t pooling_mode = 0;` (SUM) at the top of the body. `fd_B` (a FixedDivisor
   struct built on the host by `FixedDivisor(B)`), `lxu_cache_conflict_misses` (a pointer, the
   address of a stats element or nullptr) and all tensor accessors stay parameters.
10. [rule 2] Inlined from the same commit, instantiated: `SHFL_SYNC` macro (verbatim, still a
    function-like macro), `kCacheLocationMissing`, `kForwardMaxThreads`; `PoolingMode`,
    `PlacementType` (verbatim); `DEVICE_INLINE`, `kFullWarpMask`, `shfl_sync` (template
    `T` -> `int64_t`, the `#if defined(USE_ROCM)` branch dropped); `kWarpSize` (the
    `!defined(USE_ROCM)` line); `overflow_safe_int_t`; `FixedDivisor` (verbatim, including the
    host-side `CalcSignedMagic`).
11. [rule 2] `Vec4T` / `Vec4BaseT` from vec4.cuh: the primary `Vec4T` (empty), `Vec4BaseT<T>`
    with its constructor and `store<kAligned, OutputT>`, whose `if constexpr` is resolved for
    OutputT = float to its else-branch `static_cast<const Vec4T<T>*>(this)->store(output);`
    (the `kSupportedOutput` static_assert dropped, rule 5); `vmin`/`vmax`/`from` (unused, INT8
    path only) dropped. `Vec4T<float>`: kept the members this instantiation calls (default
    constructor, `Vec4T(const float*)`, `load(const float*)`, `store(float*)`, `add_`, `mul_`)
    verbatim; the Half/BF16/FP8/uint8 overloads, `copy`, `fma_`, `sq_`,
    `element_wise_mul_` are not reachable and are dropped. The `Vec4BaseT` class template is
    kept as a template (it is instantiated only at T = float); `Vec4T<float>` stays an
    explicit specialization.
12. [rule 2] `dequantize_load<dst_t = float, src_t = float>`: template header dropped, the
    `if constexpr (uint8_t ...)` resolved to its else branch `return Vec4T<dst_t>(value);`.
    `WeightRowAccessor<row_t = float, reg_t = float>`: template header dropped (the class is
    named `WeightRowAccessor` without arguments, and the call site
    `WeightRowAccessor<float, float>(...)` becomes `WeightRowAccessor(...)`), the constructor's
    `if constexpr (uint8_t)` dropped, `qparams()` (uint8 only) and `optimizer_state_ptr`
    (unused) dropped; `load` keeps its body with `dequantize_load<reg_t, row_t>` ->
    `dequantize_load` (the instantiated function).
13. [rule 2] Minimal declarations for the external PyTorch ATen accessors (`namespace pta = at`):
    `at::RestrictPtrTraits`, `at::TensorAccessor` (`operator[]` only),
    `at::GenericPackedTensorAccessor` (`size`, `operator[]`), and the `PackedTensorAccessor32/64`
    aliases. Declarations only, no bodies. Includes `<cstdint>`, `<cstdlib>` (std::abs in
    FixedDivisor), `<type_traits>` (std::conditional_t in the declaration) added because the
    upstream ATen includes provided them.
14. [rule 4] `// lemma: shape` lines for every buffer and
    `// lemma: launch split_embedding_codegen_forward_unweighted_kernel grid 1 block 512`.

Nothing else was changed: the loops (`b_t` grid-stride, `l_start`, `j`, `i`), their bounds and
conditions, the shuffle, the conditional index load, the placement branch, `inv_L`, the
`#pragma unroll kMaxVecsPerThreadInt` lines and the float4 store are as rendered.

## Spec (spec.py)

Written from the op's definition: per table t, look every index up in table t
(`dev_weights[W_OFF[t] : ...]` viewed as [4, D_t], `F.embedding`), then sum each bag. Checked
in Python against an independent NumPy reference of TBE (one nn.EmbeddingBag(sum) per table,
outputs concatenated) on random weights and three offset vectors: max error 8e-7.

Spec gaps:
- Data-dependent bag ranges: Lemma's index expressions have no subtraction or comparison, so
  each bag's sum is `sum_{k < offsets[bt+1]} - sum_{k < offsets[bt]}` (equal over the reals),
  as in torch-embeddingbag.
- The table layout metadata (`weights_offsets`, `D_offsets`, `weights_placements`) is the
  module's static configuration, but the kernel reads it from int tensors at run time. Lemma
  cannot bind a kernel buffer to constant values, nor express an output column position
  `D_offsets[t] + d` read from data, so the spec hard-codes the layout and these buffers (and
  the unused `uvm_weights`, `lxu_cache_weights`, `lxu_cache_locations`,
  `lxu_cache_conflict_misses`, `fd_B`) are not spec inputs. A faithful proof needs either
  constant-buffer declarations (`// lemma: const D_offsets 0 8 12`) or a spec that takes them
  as index inputs with data-dependent output positions.
- MEAN pooling needs `1 / L` with L a data-dependent integer count turned into a real.
- fp16 / fp8 rows (the other dispatched precisions) need rounding semantics.

## Verdict

`python benchmarks/production/run.py fbgemm-tbe-fwd -v --timeout 300`: **refused** in 0.1 s (re-run after the review fixes; unchanged) at
stage `front-end`:

    candidate rejected by the front-end: no backslashes (line continuations)

(the verbatim two-line `#define SHFL_SYNC(val, srcLane) \` from
embedding_forward_template_helpers.cuh).

Scratch probes (copies outside the repo, each removing the previous refusal by hand, to see
what comes next; NOT part of the benchmark) refused in turn on: `'` (digit separators in
`0xff'ff'ff'ffu` and apostrophes in upstream comments), the reserved name `__shfl_sync`, the
unknown type `size_t` (and the other `<cstdint>` names, since includes other than
cuda_fp16/bf16 are refused), `float2`, and finally, with accessors turned into pointers, "only
function definitions may appear at the top level, found ... NAMESPACE".

## Blockers (whole kernel)

Front end / language subset:
1. Code generation: the kernel exists only as a Jinja template; the benchmark file is one
   rendering (codegen/not a plain file).
2. Preprocessor: the function-like macro `SHFL_SYNC` with a line continuation; `#pragma unroll
   kMaxVecsPerThreadInt` (a named, not numeric, unroll count); `#include <cstdint>`,
   `<cstdlib>`, `<type_traits>`; `#define DEVICE_INLINE ... __attribute__((always_inline))`.
3. Lexical: digit separators `0xff'ff'ff'ffu` (kFullWarpMask); `'` in upstream comments.
4. Reserved names: `__launch_bounds__`, `__restrict__`, `__attribute__`, `__host__`,
   `__shfl_sync`.
5. Top-level declarations other than functions: `namespace at`/`fbgemm_gpu`, `namespace pta = at`,
   `using` aliases, `enum class` (PoolingMode, PlacementType) and `static_cast` to them,
   `constexpr` globals, classes/structs with constructors, members, private fields, `this`,
   CRTP `static_cast<const Vec4T<T>*>(this)`, class templates and an explicit
   specialization, member function templates (`template store<true>`).
6. Kernel parameters that are not pointers: `at::PackedTensorAccessor32/64` by value
   (`operator[]`, 2-D `ret[b][D_start]`, `offsets.size(0)`), `FixedDivisor fd_B` by value.
   int64 element type (`weights_offsets`), `const int32_t*` raw pointer param.
7. Types: `int64_t`/`uint64_t`/`uint32_t`/`size_t`, `long` (`1L`), `bool`, `auto` deduction,
   `float2`/`make_float2`, `float4` as a struct value (`acc = *((const float4*)p)`,
   `*((float4*)p) = acc`, member `acc.x` updates).

Semantics the reader / prover would need:
8. 2-D thread block: `threadIdx.y`, `blockDim.y` (b_t = blockIdx.x * blockDim.y + threadIdx.y)
   and a grid-stride loop over b_t with stores in it (`b_t += blockDim.y * gridDim.x`) and a
   bound from `offsets.size(0) - 1`.
9. FixedDivisor::DivMod: `(int32_t)((magic_ * (uint64_t)n) >> shift_)` with magic_/shift_
   computed on the host by Hacker's Delight `CalcSignedMagic` (bitwise / 64-bit arithmetic;
   Lemma would need to know that this equals n / B for the struct the launcher passes), and
   results written through `int32_t*` out-parameters (`&t`, `&b`).
10. Warp shuffle: `__shfl_sync(shfl_sync_mask, offset_idx, j, 8)` broadcasting lane j's int64
    row offset inside an 8-lane subgroup; the mask is bitwise
    `((1L << 8) - 1) << (threadIdx.y % 4 * 8)`. Lemma would need lane-exchange semantics
    (the value of another thread of the same subgroup, same iteration).
11. Data-dependent loop bounds: `l_start < L` with `L = offsets[b_t + 1] - indices_start`
    (signed difference of two data values), `j < kThreadGroupSize && l_start + j < L`, and the
    slice loop bound `(i * kThreadGroupSize + threadIdxX) * VEC_WIDTH < D` with D read from
    `D_offsets`. The accumulator is carried through these data-bounded loops.
12. Data-dependent addresses: `indices[indices_start + l]` (guarded by `l < L ? ... : 0`, so
    the load is in bounds only under a data-dependent guard), `&weights[offset_idx_j]` with
    the offset from shuffled index data times D, `weights_offsets[t]`, output position
    `&ret[b][D_start]` with D_start from data. Unique-writer and in-bounds checks need the
    values of `D_offsets`/`offsets`.
13. Data-dependent pointer selection: `weights = &dev_weights[...]` or `&uvm_weights[...]` by
    `weights_placements[t] == DEVICE` (a pointer local assigned in a branch on data).
14. Thread-private array of structs `Vec4T<float> accumulators[1]` updated through member
    functions (`add_`, `mul_`) inside data-bounded loops, then stored as a float4 through a
    computed pointer (float4 stores are not in the subset; float4 reads are, only from a
    `const float*` parameter).
15. `inv_L = (mean_pooling && L != 0) ? 1.0 / L : 1.0` (int-to-float division on the MEAN
    path; with pooling_mode const 0 this is the constant 1.0, and the prover must then see
    `x * 1.0 = x`).
16. Spec side: constant metadata buffers and data-dependent output columns (see spec gaps).
17. Launch grammar has no 2-D block. Upstream launches `block = dim3(8, 64)`
    (kThreadGroupSize x kForwardMaxThreads / kThreadGroupSize). The `// lemma: launch` grammar
    takes only a 1-D block, so the line `block 512` states only the thread count. Under a 1-D
    reading every thread has threadIdx.y = 0 and blockDim.y = 1, so every thread would loop
    b_t = 0..3 with threadIdx.x = 0..511 inside 8-lane shuffles: a different program. A proof
    of that 1-D reading would NOT be a proof of upstream. The line cannot be corrected until
    the grammar (and the reader) support `block X Y` with threadIdx.y / blockDim.y.
18. 64-bit warp shuffle: `offset_idx` is `overflow_safe_int_t` = int64_t, so
    `__shfl_sync(mask, offset_idx, j, 8)` exchanges a 64-bit integer (two 32-bit shuffles in
    hardware). Lane-exchange semantics must cover a 64-bit integer payload.
19. `fd_B` is a struct argument built on the host (`FixedDivisor(B)`; its constructor and
    `CalcSignedMagic` are host-only, not `__device__`), so rule 3 cannot turn it into a
    const device local. The verifier would need a way to bind a struct-valued kernel argument
    built from B (or to accept magic_/shift_ as given values).
20. Missing preconditions on index inputs: `&weights[idx * D]` is in bounds only if
    0 <= indices[k] < E_t, and the offsets reads need offsets monotone with
    offsets[T * B] = numel(indices). Lemma has no way to state such preconditions on
    index-tensor inputs, so in-bounds and unique-writer checks cannot be discharged.
21. Unused parameters absent from the spec: `const int32_t* lxu_cache_conflict_misses` (host
    value nullptr or a stats element), `lxu_cache_locations`, `lxu_cache_weights`,
    `uvm_weights` (never read with all tables on the device). The verifier must accept kernel
    parameters that are not spec inputs and are never read in the chosen instantiation.
22. More front-end items: `UINT64_C` / `UINT32_C` macros from `<cstdint>`, `explicit`
    constructors, member default initializers (`int32_t d_ = 1;`,
    `float2 qparams_ = make_float2(...)`), `[[maybe_unused]]` attributes on parameters and locals.

## Review fixes (adversarial review, applied)

- `lxu_cache_weights` shape `0 4` -> `0 0`: checked at the pinned commit,
  split_table_batched_embeddings_ops_training.py lines 4590-4594 register
  `torch.zeros(0, 0)` when there is no cache. Applied in kernel.cu, meta.json, Shapes.
- 2-D launch: accepted; added blocker 17 (the launch line cannot express dim3(8, 64)).
- kernel.cu header line ranges corrected to embedding_pool_or_store 282-549 and
  load_and_accumulate 65-139 (checked `{%- macro ... %}` / `{%- endmacro %}` lines at the
  pinned commit), matching the provenance table.
- Missed blockers 18-22 added; all checked against the kernel text.

## NVRTC

`nvrtc_check.py` rejected the file as written (`cannot open source file "cstdint"`); it is now accepted (c++14,
sm_90). No statement of the kernel, `WeightRowAccessor`, `Vec4T` or `FixedDivisor` was edited.

- Host includes removed: `typedef`s for `int8_t`, `int32_t`, `int64_t`, `uint8_t`, `uint32_t`, `uint64_t`;
  `UINT32_C` / `UINT64_C` (stdint.h macros used in `CalcSignedMagic`) defined as `c##U` / `c##ULL`;
  `<type_traits>` and `<cstdlib>` replaced by `<cuda/std/type_traits>`, `<cuda/std/cstdlib>` and
  `namespace std { using namespace ::cuda::std; }` (`std::abs` in `CalcSignedMagic`).
- Change 13's bodiless "minimal declarations" of the ATen accessors (they fail in ptxas) are replaced by the real
  classes from PyTorch @ 7c9dacc9: `torch/headeronly/core/TensorAccessor.h` (`DefaultPtrTraits`,
  `RestrictPtrTraits`, `detail::TensorAccessorBase`, `detail::TensorAccessor` with the N == 1 specialization,
  `detail::GenericPackedTensorAccessorBase`, `detail::GenericPackedTensorAccessor` with the N == 1
  specialization) and the `at::` aliases of `ATen/core/TensorAccessor.h` (`TensorAccessor`,
  `GenericPackedTensorAccessor`, `PackedTensorAccessor32` / `64`). The kernel reads them only through
  `size()` and `operator[]`, so the members that exist for the host are left out, since NVRTC rejects any
  function marked `__host__` ("A function explicitly marked as a __host__ function is not allowed in JIT mode"):
  `TensorAccessorBase::sizes()` / `strides()` (return `c10::IntArrayRef`, forward-declared here only to name the
  template argument), the `C10_HOST` constructors, `bounds_check_` and `transpose` of the packed accessors.
  `at::detail::IndexBoundsCheck` is declared, not defined (only `bounds_check_` uses it). `HIDDEN_NAMESPACE_BEGIN`
  is written as plain nested namespaces, `C10_HOST_DEVICE` / `C10_DEVICE` as `__host__ __device__` / `__device__`,
  `C10_LIFETIMEBOUND` as nothing. The accessors are passed to the kernel by value, as before.
- `FixedDivisor`'s constructor and `CalcSignedMagic()` are unannotated host functions in upstream fixed_divisor.cuh
  (only `Div` / `Mod` / `DivMod` / `D` run in the kernel); NVRTC rejects those. They are now
  `__host__ __device__`, bodies unchanged. Flag for review: an execution-space annotation on two host-only
  members, not a statement change.
