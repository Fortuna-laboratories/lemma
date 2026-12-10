# d10_vllm_moe_align_block_size: vLLM moe_align_block_size (two-kernel path)

## Provenance

- Kernel: vLLM `csrc/moe/moe_align_sum_kernels.cu` @ `8fd55d77fceec38d4d3367dbfca98f33733f88fc`
  (pinned range L119-L402):
  - L118-131 `get_local_expert_id<scalar_t>`
  - L133-230 `_moe_align_block_size<scalar_t>`
  - L337-365 `_count_and_sort_expert_tokens<scalar_t>`
  - L367-381 `moe_align_block_size_kernel<scalar_t>` (`__global__`)
  - L383-394 `count_and_sort_expert_tokens_kernel<scalar_t>` (`__global__`)
  - L17 `CEILDIV` macro; `WARP_SIZE` from `csrc/core/cuda_compat.h` (non-ROCm branch: `#define WARP_SIZE 32`).
  - L232-336 `_moe_align_block_size_small_batch_expert` is inside the pinned range but its `__global__`
    wrapper (L538-551) is only launched when `numel < 1024 && num_experts <= 64`; it is not part of the
    chosen configuration and is not ported.
- Host launcher: `moe_align_block_size(...)`, same file L670-791 (dispatch, grid/block/shared memory).
- Python caller: `vllm/model_executor/layers/fused_moe/moe_align_block_size.py` (buffer sizes:
  `max_num_tokens_padded = numel + num_experts * (block_size - 1)`, reduced to `numel * block_size`
  when `numel < num_experts`; `max_num_m_blocks = cdiv(max_num_tokens_padded, block_size)`).
- Reference used for the spec: `tests/kernels/moe/test_moe_align_block_size.py::torch_moe_align_block_size`
  (golden, stable sort) and the docstring of the Python caller.
- License: Apache-2.0.

## Instantiation and shapes

- Path: the non-small-batch path, i.e. the two launches
  `moe_align_block_size_kernel<int32_t><<<2, 1024, 384>>>` then
  `count_and_sort_expert_tokens_kernel<int32_t><<<dim3(1, 1), 256, 0>>>`. This is the path the pinned
  range's two `__global__` kernels form. It is taken when `numel >= 1024` or `num_experts > 64`; the
  cheapest way to reach it is `num_experts = 65` with few tokens.
- `scalar_t = int32_t` (the topk_ids dtype vLLM's routers produce; dispatched by
  `VLLM_STABLE_DISPATCH_INTEGRAL_AND_UNSIGNED_TYPES`).
- No expert_map (`ignore_invalid_experts = False` -> host gets `None`, `has_expert_map = false`, an empty
  int32 tensor is passed as `expert_map`), no scatter_idx (`scatter_ptr = nullptr`), `pad_sorted_ids = False`.
- Shapes: topk_ids [4, 2] (4 tokens, top-2; numel = 8), num_experts = 65, block_size = 16.
  Derived: padded_num_experts = 96, experts_per_warp = 32, num_warps = 3, dynamic smem = 384 B,
  max_num_tokens_padded = min(8 + 65*15, 8*16) = 128, max_num_m_blocks = 8, sort grid = (1, ceil(8/256) = 1).
  Every warp role of the align kernel is populated (warps 0-2 zero the 96 counters; thread 65 == num_experts
  writes the total), both blocks (count/align vs. fill) run.
- Spec outputs: `ret0` = sorted_token_ids [128], `ret1` = expert_ids [8], `ret2` = num_tokens_post_pad [1].
  `cumsum_buffer` [66] is private memory (host-allocated `num_experts + 1` int32 scratch).

## Flattening changes (check against upstream)

1. Templates instantiated with `scalar_t = int32_t`: `template <typename scalar_t>` headers dropped from
   `get_local_expert_id`, `_moe_align_block_size`, `_count_and_sort_expert_tokens` and the two kernels;
   `const scalar_t*` -> `const int32_t*` (3 helper signatures + 2 kernels). Helper bodies otherwise
   verbatim (checked with diff against upstream; only the template lines and `scalar_t` differ). Helpers
   are kept as `__device__` functions called by the kernels, as upstream.
2. Macros copied from the same commit: `#define CEILDIV(x, y) (((x) + (y) - 1) / (y))` (L17) and
   `#define WARP_SIZE 32` (cuda_compat.h, non-ROCm branch, resolved).
3. Minimal declaration of `cub::BlockScan<T, BLOCK_DIM_X>` (TempStorage, constructor, `ExclusiveSum(T, T&)`)
   so clang can parse; the CUB call itself stays as written (blocker).
4. `#include <cstdint>`, `#include <cstddef>` added for `int32_t` / `size_t` (upstream gets them through
   cub / cuda_runtime / torch headers, which were removed with the host code).
5. `moe_align_block_size_kernel`: parameters alpha-renamed `sorted_token_ids -> ret0`,
   `expert_ids -> ret1`, `total_tokens_post_pad -> ret2`, `cumsum -> cumsum_buffer` (the host binds the
   `cumsum_buffer` tensor to it; the second kernel's parameter already has that name). Scalar parameters
   removed from the list and declared as const locals with the same names and values:
   `num_experts = 65, padded_num_experts = 96, experts_per_warp = 32, block_size = 16, numel = 8 (size_t),
   max_num_tokens_padded = 128, topk_num = 2, has_expert_map = false`. Body (the call) verbatim.
6. `count_and_sort_expert_tokens_kernel`: `sorted_token_ids -> ret0`; scalar parameters as const locals
   `numel = 8, num_experts = 65, max_num_tokens_padded = 128, topk_num = 2, has_expert_map = false`;
   the pointer parameter `scatter_idx`, which the host passes as `nullptr` in this configuration, is a
   const local `int32_t* const scatter_idx = nullptr;` (a judgement call: rule 3 names scalars; a null
   pointer cannot be bound to a buffer). `expert_map` stays a parameter (the host passes an empty tensor;
   it is only read under `has_expert_map`).
7. Launch lines: `grid 2 block 1024` for the align kernel; upstream also passes 384 B of dynamic shared
   memory for `extern __shared__ int32_t shared_counts[]`, which the launch grammar cannot state.
   `grid 1 block 256` for the sort kernel; upstream uses `dim3(1, actual_blocks = 1)` (blockIdx.y /
   gridDim.y are read by the kernel), written as 1 since the grammar is 1-D.
8. Shape lines for topk_ids, ret0, ret1, ret2, cumsum_buffer. No shape line for `expert_map` (size 0).
9. Removed: host code, `STD_TORCH_CHECK`s, the batched kernel, small-batch kernel, LoRA kernels, moe_sum.
   No arithmetic, loop, index, synchronization or memory-space change.
10. Namespace removed: upstream defines the helpers and both kernels inside
   `namespace vllm { namespace moe { ... } }` (L19-20 open, L665-666 close; the host refers to them as
   `vllm::moe::moe_align_block_size_kernel<scalar_t>` and `vllm::moe::count_and_sort_expert_tokens_kernel<scalar_t>`).
   kernel.cu defines them at file scope with no namespace. This is a scoping-only change (no name inside
   the bodies is qualified with `vllm::` or `moe::`, so every use resolves identically); it is not one of
   the listed flattening rules, it is recorded here so a reviewer can re-wrap the file if strictness
   requires it. Lemma's reader refuses namespaces (`UnsupportedNAMESPACE`, seen with `cub`), so keeping
   them would only add that refusal in front of the others (see blocker 17).

## Spec

Written from the golden reference: counts per expert, padded to a multiple of block_size, exclusive
prefix sum, expert_ids per block (-1 past the total), sorted_token_ids in the golden's stable order with
`numel` in padding slots. All integer operations are encoded exactly on integer-valued reals with
`step` (see spec.py docstring); the index-to-real conversion of a loop variable `i` is `sum[n:i](1.0)`.
Checked numerically (scratch script) against a numpy port of `torch_moe_align_block_size` on 200 random
topk_ids (half with only 5 distinct experts, so segments hold several routes): 0 mismatches. A Python
simulation of the two CUDA kernels with a random atomic order matches expert_ids and num_tokens_post_pad
always, and sorted_token_ids as a multiset / per segment always, but differs from the stable order in
112/200 cases.

### Spec gaps

- **Nondeterministic output order.** `_count_and_sort_expert_tokens` places route i at
  `atomicAdd(&cumsum_buffer[expert], 1)`; the order of routes inside an expert segment depends on the
  hardware ordering of atomics. vLLM's test compares per-expert sorted contents, not positions. Lemma
  cannot state "equal up to a permutation inside each segment" (no multiset / permutation-invariant
  postcondition). The spec states the golden's stable order, so the kernel is NOT equal to the spec as
  written in general; a sound verifier must refuse it unless Lemma gains a relational/permutation
  postcondition (or the atomics are modelled as an arbitrary interleaving and the claim weakened).
- **Integer outputs / integer arithmetic.** Lemma tensors are reals; int32 outputs (`sorted_token_ids`,
  `expert_ids` with -1, `num_tokens_post_pad`) are stated as reals. CEILDIV, comparisons and integer
  equality of computed values are not primitives; they are encoded with `step` sums that are exact only
  because every value is an integer bounded at these shapes (the ceil encoding uses ceil(N/BS) terms).
- No index-from-real: positions computed from data (prefix sums) cannot be used as indices in the spec,
  so the scatter `sorted[pos[i]] = i` is written as a sum over i of `i * [pos[i] == p]` (quadratic).
- topk_ids is an index tensor bounded by 65, so the kernel's `expert_id >= num_experts || expert_id < 0`
  -> -1 branch (invalid experts) is unreachable from the spec's inputs; upstream allows any int32.

## Baseline verdict

`python benchmarks/production/run.py d10_vllm_moe_align_block_size -v --timeout 300`:
**refused, stage front-end, 0.1-0.2 s.**
First failure: `candidate rejected by the front-end: the only preprocessor directive is an object-like
`#define NAME value`` (the function-like `CEILDIV` macro and the `#include` lines).

Diagnostic probes in scratch only (NOT the benchmark file; each strips one more construct to see the next
refusal): `#include`/function-like macro -> `the name '__restrict__' is reserved` (also `__forceinline__`)
-> `unknown type name 'size_t'` -> `use of undeclared identifier 'atomicAdd'` -> a declaration of
atomicAdd is refused (`only function definitions may appear at the top level, found FunctionDecl
atomicAdd`; typedefs likewise) -> with atomics replaced by plain `+=`: `UnsupportedNAMESPACE cub`.

Re-run after the adversarial review (NOTES-only changes; kernel.cu, spec.py, meta.json unchanged):
**refused, stage front-end, 0.2 s**, same first failure.

## Review follow-up

Both must-fix items were checked against the pinned upstream file and accepted: the namespace removal is
now recorded (flattening change 10), and `expert_map` is listed as a blocker (14). The reviewer's missed
blockers were also accepted (15, 16, 17). The namespace was not re-added to kernel.cu: it is pure scoping
and the reader refuses namespaces anyway; the change is documented so it can be reversed.

## Blockers (whole kernel read)

1. Preprocessor: function-like macro `CEILDIV(x, y)` and `#include <cstdint>/<cstddef>` (front-end screen).
2. Qualifiers `__restrict__`, `__forceinline__` refused as reserved names.
3. Types `size_t`, `int32_t`, `bool`, unsigned/size_t loop counters mixed with int (e.g.
   `for (size_t it = threadIdx.x; it < max_num_tokens_padded; ...)`), `static_cast<int32_t>`.
4. `extern __shared__ int32_t shared_counts[]` dynamic shared memory, size set by the launch (384 B);
   the launch grammar has no dynamic smem field.
5. Atomics: `atomicAdd(&shared_counts[...], mask)` (shared-memory histogram, kernel 1) and
   `int32_t rank_post_pad = atomicAdd(&cumsum_buffer[...], 1)` (global, the returned old value is used
   as a scatter address, kernel 2). Needs a semantics for atomic RMW, including returned values and an
   order-insensitive claim.
6. `cub::BlockScan<int32_t, 1024>(temp_storage).ExclusiveSum(expert_count, cumsum_val)`: block-wide
   exclusive scan through CUB (external library; namespace/class not parsed). Needs a CUB BlockScan model
   (exclusive prefix sum over threadIdx.x).
7. Data-dependent loop bounds and addresses: `for (int i = cumsum[...threadIdx.x]; i < cumsum[...+1];
   i += block_size) expert_ids[... + i / block_size] = threadIdx.x;`, `fill_start_idx = cumsum[num_experts]
   / block_size + threadIdx.x` as a loop start, `shared_counts[expert_id / experts_per_warp * ... ]`
   indexed by data, `sorted_token_ids[... + rank_post_pad] = i` (scatter to a data-dependent address).
8. Per-thread early `return` inside a device function (`if (blockIdx.x % 2) { ...; return; }`) followed by
   `__syncthreads()` in the other block, and `__syncthreads()` inside a called `__device__` function.
9. Two launches write the same output: block 1 of kernel 1 fills all of `sorted_token_ids` with numel,
   kernel 2 overwrites the occupied slots (output not written "once, whole, by one store"); kernel 2 also
   reads-modifies-writes `cumsum_buffer` in place.
10. Integer outputs (int32 stores of `numel`, `-1`, `threadIdx.x`, `cumsum_val`, `i`), integer
    division/modulo of data values (`expert_id / experts_per_warp`, CEILDIV of a count).
11. 2-D grid: kernel 2 reads `blockIdx.y` and `gridDim.y`; the grammar is 1-D (written grid 1).
12. Null-pointer tests on runtime pointers: `token_mask == nullptr ? 1 : token_mask[i / topk_num]`,
    `if (scatter_idx != nullptr)`, nullptr passed as an argument; `if (int x = f(...); x != -1)`
    (C++17 if-with-initializer); default argument `int32_t* scatter_idx = nullptr`.
14. `expert_map` kernel parameter (both kernels, and every helper): an `int32_t* __restrict__` pointer that
    the host binds to an empty (size 0) int32 tensor in this configuration. It is neither a spec input nor
    a spec output nor private memory with a shape line, so it cannot be named after a spec buffer and the
    launch form cannot bind it. It is only dereferenced under `has_expert_map` (false here). Lemma needs a
    way to bind an unused / zero-size pointer argument (or prove it is never dereferenced).
15. `__shared__ typename BlockScan::TempStorage temp_storage;`: a block-scope static `__shared__` variable of
    a struct type, declared through a `using BlockScan = cub::BlockScan<int32_t, 1024>;` alias inside a
    `__device__` function (a separate construct from the `extern __shared__` array of blocker 4).
16. The `cub::BlockScan` stub in kernel.cu (flattening change 3) declares `TempStorage` as
    `T storage[BLOCK_DIM_X]`: that layout is invented, not CUB's. A future CUB model must key on the
    `BlockScan(temp_storage).ExclusiveSum(...)` call, never on the stub's shared-memory layout. The stub's
    member declarations without bodies also hit the reader's "only function definitions may appear at the
    top level" rule (the same refusal as an `atomicAdd` declaration).
17. Namespaces: upstream's `namespace vllm { namespace moe { ... } }` (removed, change 10) and `cub::`
    are refused by the reader (`UnsupportedNAMESPACE`).
18. Spec side: see Spec gaps (nondeterministic order within segments is a correctness-claim gap,
    not just a reader gap).

## NVRTC

`python benchmarks/production/nvrtc_check.py --all` says ok for this port (dialect `c++17`, `"std": "c++17"` in
`meta.json`). Before this change NVRTC rejected the text with
`kernel.cu(31): catastrophic error: cannot open source file "cstdint"`. This supersedes changes 3 and 4 above and
the stub noted in blocker 16. Scaffolding changes, nothing else:

- `#include <cstdint>` and `<cstddef>` removed (host headers). Added `typedef int int32_t;` (`size_t` is NVRTC's own).
- The stub `namespace cub { template <typename T, int BLOCK_DIM_X> class BlockScan { ... }; }`, whose constructor
  and `ExclusiveSum` had no bodies and whose `TempStorage` layout was invented, deleted and replaced by the real
  `#include <cub/block/block_scan.cuh>`, the header upstream includes. `cub::BlockScan<int32_t, 1024>` and its
  `TempStorage` are CUB's own.
- `meta.json`: `"std": "c++17"`. Upstream uses a C++17 if-with-initializer in `_moe_align_block_size`:
  `if (int expert_id = get_local_expert_id(...); expert_id != -1) {` (under c++14 NVRTC says `expected a ")"`).
  Not edited.
