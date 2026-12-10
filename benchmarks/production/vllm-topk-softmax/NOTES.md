# vllm-topk-softmax

## Provenance

- Kernel: vLLM `csrc/moe/topk_softmax_kernels.cu` @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 361-729
  (`vllm::moe::topkGating<VPT, NUM_EXPERTS, WARPS_PER_CTA, BYTES_PER_LDG, WARP_SIZE_PARAM, IndType, InputType,
  SF, FULL_WARP_SELECT, PADDED>`).
- Host side (same file): `topk_softmax` (lines 1075-1117) -> `dispatch_topk_launch<float, SCORING_SOFTMAX>`
  (lines 1007-1073, IndType from topk_indices dtype: int32 by default, `fused_topk` in
  vllm/model_executor/layers/fused_moe/router/fused_topk_router.py) -> `topkGatingKernelLauncher<int, float,
  SCORING_SOFTMAX>` (lines 873-1001: `WARPS_PER_TB = 4`, `BYTES_PER_LDG_POWER_OF_2 = 16`,
  `case 8: LAUNCH_TOPK(8, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2)`) -> `topkGatingLauncherHelper<8, 4, 32, 16, int,
  float, SCORING_SOFTMAX, false>` (lines 746-793) with `detail::TopkConstants` (lines 731-744).
- Helpers inlined: `AlignedArray` (same file, lines 47-57), `VLLM_SHFL_XOR_SYNC_WIDTH` (csrc/core/cuda_compat.h,
  CUDA branch: `__shfl_xor_sync(uint32_t(-1), var, lane_mask, width)`).
- Reference semantics: `torch_topk` in tests/kernels/moe/test_fused_topk.py at the same commit
  (softmax -> torch.topk -> optional renormalization by the sum of the selected weights).
- License: Apache-2.0 (file header: adapted from TensorRT-LLM, Apache-2.0).
- Raw upstream copies: scratch only (`upstream/vllm-topk-softmax/`), never in the repo.

## Instantiation

fp32 gating logits (`InputType = float`, dispatched for ScalarType::Float), int32 `topk_ids` (`IndType = int`,
the default `indices_type`), softmax scoring, 8 experts with top-2 and `renormalize = true` (Mixtral 8x7B's
router). Launcher constants: `BYTES_PER_LDG = MIN(16, sizeof(float) * 8) = 16`, `ELTS_PER_LDG = 4`,
`VECs_PER_THREAD = MAX(1, 8 / (4 * 32)) = 1`, `VPT = 4`, `THREADS_PER_ROW = 2`, `ROWS_PER_WARP = 16`,
`ROWS_PER_CTA = 64`. `THREADS_PER_ROW != 32`, so the launcher keeps `FULL_WARP_SELECT = false` (the redux.sync
path is not instantiated for 8 experts), `PADDED = false` (row stride == num_experts == 8, an exact case).
Runtime arguments the launcher passes: `finished = nullptr`, `start_expert = 0`, `end_expert = num_experts = 8`,
`bias = nullptr` (no e_score_correction_bias), `routed_scaling_factor = 1.0` (hard-coded by topk_softmax),
`is_padding = nullptr`, `num_cols = 8`, `row_stride = 8`, `num_rows = 65`, `k = 2`, `renormalize = true`.
Device code chosen for sm_80 (A100; `__CUDA_ARCH__ = 800`): the `__CUDA_ARCH__ >= 900` PDL block
(`cudaGridDependencySynchronize(); cudaTriggerProgrammaticLaunchCompletion();`) is not compiled. (On sm_90
those two calls would be present and would be two more blockers.) `VLLM_TOPK_HAS_WARP_REDUX` is 1 on sm_80 but
only guards `FullWarpTopk`/`selectTopkFullWarp` and the `if constexpr (FULL_WARP_SELECT)` block, both dead here.

## Shapes

input (gating_output) [65, 8]; ret0 (topk_weights) [65, 2] float; ret1 (topk_ids) [65, 2] int32; ret2
(token_expert_indices) [65, 2] int32. 65 tokens is the smallest count that gives more than one block (ROWS_PER_CTA = 64): upstream grid =
`num_blocks = ((65 + 15) / 16 + 3) / 4 = 2`, block `dim3(32, 4)`, no dynamic shared memory. In block 1 only warp 0
lanes 0-1 own a row (row 64); all other threads take the `thread_row >= num_rows` early exit. Every warp of block 0
is full (16 rows, 2 lanes per row), so both lane roles (thread_group_idx 0 = writer, 1 = helper) and the
butterfly over 2 lanes are exercised; k = 2 exercises the "clear the winner" step between iterations.
The launch grammar states only a 1-D block, so the launch line says `block 128` (= 32 * 4) and the kernel keeps
`threadIdx.y` (blocker 2), as in benchmarks/production/torch-softmax.

## Changes made while flattening (check against upstream)

1. Template instantiated: `VPT = 4`, `NUM_EXPERTS = 8`, `WARPS_PER_CTA = 4`, `BYTES_PER_LDG = 16`,
   `WARP_SIZE_PARAM = 32`, `IndType = int`, `InputType = float`, `SF = SCORING_SOFTMAX`,
   `FULL_WARP_SELECT = false`, `PADDED = false`. `template <...>` header dropped; namespaces `vllm::moe` dropped.
   - `__launch_bounds__(WARPS_PER_CTA* WARP_SIZE_PARAM)` -> `__launch_bounds__(4 * 32)`.
   - `static constexpr` locals kept with template parameters substituted: `ELTS_PER_LDG = 16 / sizeof(float)`,
     `ELTS_PER_ROW = 8`, `THREADS_PER_ROW = ELTS_PER_ROW / 4`, `LDG_PER_THREAD = 4 / ELTS_PER_LDG`,
     `ELTS_PER_WARP = 32 * 4`, `ROWS_PER_CTA = 4 * ROWS_PER_WARP`; `float row_chunk[VPT]` / `row_chunk_for_choice[VPT]`
     -> `[4]`; every `ii < VPT` -> `ii < 4`.
   - All `static_assert`s dropped (rule 5; all hold for this instantiation).
   - `if constexpr (PADDED)` load branch, `bf16` and `__half` branches dropped; the `std::is_same_v<InputType, float>`
     branch kept as a `{ ... }` block (its `using VecType` is scoped to it as upstream).
   - `if constexpr (SF == SCORING_SOFTMAX)` kept as a `{ ... }` block; the `SCORING_SIGMOID` branch dropped.
   - The plain (non-constexpr) ternaries on the template constant kept with the constant substituted:
     `const int ncols = false ? num_cols : 8;`,
     `input + (false ? thread_row * row_stride : thread_row * ELTS_PER_ROW)`.
   - `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` PDL block dropped (sm_80); `#if VLLM_TOPK_HAS_WARP_REDUX`
     block with `if constexpr (FULL_WARP_SELECT)` dropped (dead for FULL_WARP_SELECT = false).
   - `static_cast<IndType>(-1)` -> `static_cast<int>(-1)`.
2. `AlignedArray<float, 4>` (default `Alignment = sizeof(T) * N`) instantiated as
   `struct alignas(sizeof(float) * 4) AlignedArray_float_4 { float data[4]; };`, and
   `using VecType = AlignedArray<float, ELTS_PER_LDG>;` -> `using VecType = AlignedArray_float_4;`.
3. Macro `VLLM_SHFL_XOR_SYNC_WIDTH(var, mask, THREADS_PER_ROW)` expanded verbatim (CUDA branch of
   cuda_compat.h) to `__shfl_xor_sync(uint32_t(-1), var, mask, THREADS_PER_ROW)` at its five uses.
4. Parameters alpha-renamed to the spec's names: `output` -> `ret0` (topk_weights), `indices` -> `ret1`
   (topk_ids), `source_rows` -> `ret2` (token_expert_indices), `input` kept (the spec argument is named `input`).
   The spec returns the tuple (topk_weights, topk_ids, token_expert_indices), so the three buffers the kernel
   writes are the spec outputs ret0 / ret1 / ret2. Types unchanged (`float*`, `int*`, `int*`).
5. Runtime parameters removed from the list and declared as const locals of the same name and type at the top of
   the body: `const bool* finished = nullptr;`, `const int num_rows = 65;`, `const int k = 2;`,
   `const int start_expert = 0;`, `const int end_expert = 8;`, `const bool renormalize = true;`,
   `const float* bias = nullptr;`, `const double routed_scaling_factor = 1.0;`,
   `const bool* is_padding = nullptr;`, `const int num_cols = 8;`, `const int64_t row_stride = 8;`.
   (Three of these are null pointers, which rule 3 does not name explicitly: they are the values the launcher
   passes. Every use, including the dead `bias != nullptr` branch, the `finished ? ... : true` and the
   `is_padding != nullptr && ...` tests, stays verbatim.)
6. Includes: all upstream includes (torch, cuda_runtime, cuda_compat.h, cub_helpers.h, torch_utils.h, cuda_bf16/fp16,
   type_traits) dropped; `#include <cfloat>` (FLT_MAX, used in the kept bias branch) and `#include <cstdint>`
   (int64_t, uint32_t) added, which upstream gets through its include chain.
7. `// lemma: shape` lines and `// lemma: launch topkGating grid 2 block 128` added; a comment records the upstream
   `dim3(32, 4)` block. Host code (launchers, dispatch) dropped.
No other change: comments (including the quotes in them), `#pragma unroll`, `reinterpret_cast` vector load into
`row_chunk`, `max`, `expf`, `isnan`/`isinf` clamp, butterfly loops, argmax with tie-break on lower expert,
the `-10000.f` clearing, the in-place renormalization `ret[idx] = ret[idx] * scale` are as upstream.

## Spec

`spec.py` follows `torch_topk` from vLLM's test: `scores = softmax(gating_output)`, `topk(scores, 2)`, divided by
their sum, and returns all three outputs the op writes: `(topk_weights, topk_ids, token_expert_indices)` ->
`ret0`, `ret1`, `ret2`. Lemma has no top-k / sort / argmax primitive and no max reduction on the surface, so they
are written with the core calculus (`lemma.tensor.build` with `core.Max`, `core.Sum`, `core.Select`, `step`):
- values: `first = max_e p[e]`; `second = max over pairs e > f of min(p[e], p[f])` (the second-largest element
  counted with multiplicity, which is torch.topk's second value, ties included), `min(a, b) = -max(-a, -b)`;
- positions (ret1, as reals): the rank of each expert under (value descending, index ascending),
  `rank[e] = sum_f step(p[f] - p[e]) + sum_{f<e} (1 - step(p[f] - p[e]) - step(p[e] - p[f]))`, then
  `id_0 = sum_e e * (1 - step(rank[e]))`, `id_1 = sum_e e * (step(rank[e]) - step(rank[e] - 1))`; rank is
  integer-valued (a sum of 0/1 steps), so the indicators are exact. Ties go to the lower expert index: torch.topk
  leaves the order of ties unspecified, and this is the convention the kernel implements (strict `>` over
  ascending columns in a thread, `other_expert < expert` across lanes, and the cleared winner set to -10000 <
  every softmax value), the same as a stable sort. In this instantiation the kernel's `-1` (is_pad_row) and
  `ncols` (expert outside [start_expert, end_expert)) branches are dead (is_padding = nullptr, start_expert = 0,
  end_expert = 8), so ids are exactly these positions;
- token_expert_indices (ret2, as reals): `k * 65 + n`, written as `sum[j: n + k * 65] 1`.
Checked on the CPU (scratch script, `upstream/vllm-topk-softmax/check/chk.py`) on random logits and on integer
logits in {0,1,2} (many ties): weights equal numpy stable-argsort top-2 renormalized to 1.1e-7; ids and
token_expert_indices equal exactly.
A numpy emulation of the flattened kernel (warp-synchronous, 2 blocks x dim3(32,4); scratch only) agrees with the
spec to 6e-8 and its indices / token_expert_indices with stable argsort / `k_idx * 65 + row`, ties included.
The reader does not get past the front end, so no interpreter check of a lifted candidate was possible.

### Spec gaps
1. No general top-k / sort / argmax primitive. For k = 2 the values are stated with Max and a pairwise min, and
   the positions with a rank built from `step` (both from the definitions); this does not scale to large k
   (k-subsets for values) without such a primitive.
2. No typed integer output buffer: topk_ids and token_expert_indices are int32 in the kernel and are stated as
   real-valued spec outputs (ret1, ret2) whose values are the integers. The index values themselves are
   expressible; what is missing is an int-typed output (and, for the claim, reading an `int*` store as the real
   it denotes).
3. The NaN/Inf -> 0 clamp (`isnan || isinf`) and `selected_sum > 0.f ? selected_sum : 1.f` have no meaning over
   the reals (softmax values are finite and positive), so the spec has neither; IEEE-specific behaviour is out of scope.
4. The `-10000.f` sentinel relies on softmax values being in [0, 1]; over reals it is a range fact the prover
   would need (softmax output >= 0).

## Baseline verdict

`python benchmarks/production/run.py vllm-topk-softmax -v --timeout 300`: **refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: no string literals` (the double quotes in upstream comments, e.g.
`agree on "who" had the max value`; the screen runs on the raw text, comments included).

Further failures found with scratch-only probes (copies outside the repo, each step cumulative, never this
kernel.cu): comments stripped -> `the only preprocessor directive is an object-like #define NAME value` (includes);
includes and `#pragma unroll` removed -> `the name '__launch_bounds__' is reserved`; removed ->
`the name '__shfl_xor_sync' is reserved`; stubbed -> `use of undeclared identifier 'max'`; -> fmaxf, isnan/isinf and
FLT_MAX removed -> `only function definitions may appear at the top level, found CXXRecordDecl AlignedArray_float_4`;
vector load rewritten as float4 -> `unsupported type const bool *`; null pointers folded -> `unsupported type for
renormalize` (bool), `unsupported type const long` (int64_t), `unsupported declaration of ELTS_PER_LDG` (static
constexpr), `a float4 is declared as four floats read from a kernel's const float* parameter` (through a local
pointer), `unsupported statement BinaryOperator` (comma in `for (int ldg = 0, col = start_col; ...; ++ldg, col +=
...)`), `parameter topk_indices has type int*` (int output buffers), `a condition on the thread compares one index
with a constant` (`thread_row >= num_rows` with thread_row = blockIdx.x*64 + threadIdx.y*16 + threadIdx.x/2),
`a conditional expression chooses between two floats` (int ternaries `false ? num_cols : 8`),
`a loop runs while its counter is below a bound: k < n` (`for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)`),
`a branch on a float value is written as a conditional expression` (the argmax `if (val_for_choice >
max_val_for_choice) { ...; expert = col + ii; }`), then (selection replaced by max, meaning lost)
`a condition on the thread compares one index with a constant` (`thread_group_idx == 0` through the emulated 2-D
lane) and `reading input: index may reach 1020, past the end of a buffer of 520` (bounds not derived from the
composite early exit). Probing stopped there.

## Blockers (whole kernel)

1. Front-end screen: double quotes / apostrophes in upstream comments; `#include`; `#pragma unroll`;
   `__launch_bounds__(4 * 32)`.
2. 2-D thread block: `threadIdx.y` in `warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP` with upstream
   block `dim3(32, 4)`; the launch grammar has only a 1-D block.
3. Warp shuffles: `__shfl_xor_sync(uint32_t(-1), v, mask, THREADS_PER_ROW)` (width-2 sub-warp butterflies) for the
   row max, the row sum, and (float, float, int) for the argmax; needs a model of xor-shuffle within a width group,
   and the butterfly loop `for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)` (decreasing, halving counter).
4. Data-dependent selection (argmax with tie-break): `if (val_for_choice > max_val_for_choice) { max_val_for_choice
   = ...; max_val = val; expert = col + ii; }` and `if (other_max_for_choice > max_val_for_choice ||
   (other_max_for_choice == max_val_for_choice && other_expert < expert)) {...}`: a float comparison selecting an
   int index and a second float; plus the spec-side gap (no topk/argmax in Lemma).
5. Data-dependent addresses / branches: `row_chunk_for_choice[ldg_group_for_expert * ELTS_PER_LDG +
   offset_for_expert] = -10000.f` with the index computed from the selected `expert`, guarded by
   `thread_group_idx == thread_to_clear_in_group` (owner lane derived from data); the `-10000.f` sentinel needs
   the fact that softmax values are >= 0.
6. Loop-carried state across `k_idx` iterations: `row_chunk_for_choice` (a thread array mutated in a data-dependent
   slot) and `selected_sum` (accumulated only on lane 0, under `if (renormalize)`), for a loop `for (int k_idx = 0;
   k_idx < k; ++k_idx)` that stores; and the `if (k_idx + 1 < k)` step.
7. In-place read-modify-write of the output: `ret[idx] = ret[idx] * scale` after the k loop, reading what the same
   thread stored earlier in the same launch (same phase, no barrier).
8. Rounding / IEEE: `isnan(row_chunk[ii]) || isinf(row_chunk[ii])` clamp to 0; `selected_sum > 0.f ? selected_sum
   : 1.f` (float ternary that is not max/min/relu/step); `static_cast<float>(routed_scaling_factor)` from `double`;
   `scale /= denom` then `* scale` (the prover must see `x * (1 / s)` as the spec's `x / s`), `1.f / row_sum`.
9. Types (also `uint32_t(-1)`, a functional cast with unsigned wrap-around to 0xffffffff, as the full shuffle
   mask; and `sizeof(float)` evaluated in `static constexpr int ELTS_PER_LDG = 16 / sizeof(float)` and in
   `alignas(sizeof(float) * 4)`): `bool` locals and `const bool*`/`const float*` null pointers (`finished ? !finished[thread_row] : true`,
   `bias != nullptr`, `is_padding != nullptr && is_padding[thread_row]`), `double`, `int64_t row_stride`,
   `static constexpr int` locals, `using VecType = ...`, `struct alignas(16)` with member array,
   `reinterpret_cast<VecType*>(&row_chunk)` / `reinterpret_cast<const VecType*>(thread_read_ptr)` (16-byte struct
   load through a local pointer into a register array), pointer locals (`thread_row_ptr`, `thread_read_ptr`),
   `max(float, float)` (CUDA overload), `isnan`, `isinf`, `FLT_MAX`.
10. Integer outputs `int* ret1`, `int* ret2` (int-typed spec outputs; the reader refuses `int*` buffers, and the
    claim would have to read an int store as the real-valued spec output) and integer
    ternaries (`is_pad_row ? static_cast<int>(-1) : (should_process_row ? (expert - start_expert) : ncols)`,
    `false ? num_cols : 8`); `bool` logic `expert >= start_expert && expert < end_expert`.
11. Thread conditions on composite positions: early exit `if (thread_row >= num_rows) return;` with thread_row =
    `blockIdx.x * 64 + threadIdx.y * 16 + threadIdx.x / 2` (not a single digit against a constant), and the
    bounds of `input` loads must follow from it; `thread_group_idx == 0` (`threadIdx.x % 2`) writer lane.
12. Comma-separated for (`for (int ldg = 0, col = start_col; ...; ++ldg, col += COLS_PER_GROUP_LDG)`) and nested
    `#pragma unroll` loops over register-array slots (`ldg * ELTS_PER_LDG + ii`).
13. Prover/claim (once read): softmax via per-thread max + xor-butterfly over 2 lanes must match the spec's
    `max[v2:8]`/`sum[v2:8]` (split as `lane * 4 + slot`), and the selected top-2 values must be proved equal to the
    spec's `max` / pairwise-min `max` formulation (needs a lemma relating iterated argmax-and-clear to order
    statistics), with renormalization `max_val * (1 / (v1 + v2))` against `t7 / t8`.
14. Prover/claim for ret1: the iterated argmax-and-clear (with the lower-index tie-break across lanes) must be
    proved equal to the spec's rank-based positions `sum_e e * [rank[e] == c]`; for ret2, `k_idx * num_rows +
    thread_row` stored per (row, k_idx) against `sum[j: n + k * 65] 1`.

## Review response

- must_fix 1 (spec must state every output the kernel writes): accepted. Checked against the pinned upstream:
  the live path (lines 690-696) stores `output[idx]`, `indices[idx] = is_pad_row ? -1 : (should_process_row ?
  expert - start_expert : ncols)` and `source_rows[idx] = k_idx * num_rows + thread_row`; argmax ties go to the
  lower expert (lines 653, 673); the cleared winner gets `-10000.f` (line 712). The spec now returns all three
  outputs; kernel parameters renamed to ret0/ret1/ret2 (rule 3) with matching `// lemma: shape` lines.
- must_fix 2 (docstring / spec gaps): accepted; spec gaps 1-2 and the spec.py docstring rewritten.
- Missed blockers (`uint32_t(-1)` cast, `sizeof`): real; added under blocker 9.
- Baseline after the fix: unchanged, refused at the front end (`no string literals`), 0.2 s.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/vllm-topk-softmax/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with one error:
`kernel.cu(24): catastrophic error: cannot open source file "cfloat"`. Scaffolding changes, nothing else:

- `#include <cfloat>` and `<cstdint>` removed (host headers). Added `typedef long long int64_t;` and
  `typedef unsigned int uint32_t;` (the kernel's `row_stride` local and the `uint32_t(-1)` shuffle masks).
- `FLT_MAX` (used once, `-FLT_MAX` for a masked column) is defined as `#define FLT_MAX
  3.40282346638528859811704183484516925e+38F`, the `<float.h>` value. NVRTC defines no `FLT_MAX`, and
  `<cuda/std/cfloat>` defines nothing under NVRTC (checked in the header), so a macro is the scaffolding that
  replaces the host header. Checked in a scratch kernel: `-FLT_MAX` compiles to the bit pattern `0xFF7FFFFF`.

`max` and `__shfl_xor_sync` (with `uint32_t(-1)` as mask) are NVRTC's own and accepted as written.
