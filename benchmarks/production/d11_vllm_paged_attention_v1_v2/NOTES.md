# d11_vllm_paged_attention_v1_v2

## Provenance

All files are from vllm-project/vllm @ 258f8de91f99b40a4dfb234e55a09e9493c6ece8 (Apache-2.0). The paged
attention kernels were deleted upstream on 2026-07-02; this is the last commit that has them.

- Kernel: `csrc/libtorch_stable/attention/attention_kernels.cuh`
  - lines 34-36: `MAX`, `MIN`, `DIVIDE_ROUND_UP` macros
  - lines 40-74: `vllm::block_sum<NUM_WARPS>`
  - lines 78-488: `vllm::paged_attention_kernel<...>` (the pinned range L78-L489)
  - lines 490-519: `vllm::paged_attention_v1_kernel<...>`, the `__global__` wrapper the v1 launcher launches
- Helpers inlined from the same commit:
  - `csrc/libtorch_stable/attention/attention_utils.cuh` lines 29-55: `qk_dot_`, `Qk_dot`
  - `csrc/attention/attention_generic.cuh` lines 34-47: `mul`, `sum`, `dot<T>` declarations / generic `dot`
  - `csrc/attention/dtype_float32.cuh`: `mul<float, float>` (90-93), `mul(float4, float4)` (111-119),
    `fma(float, float, float)` (132), `sum(float)` (183-186), `sum(float4)` (193-196),
    `from_float(float&, float)` (231), `from_float(float4&, float4)` (235), `zero(float&)` (249)
  - `csrc/cuda_compat.h` (non-ROCm branches): `WARP_SIZE` (37), `VLLM_SHFL_XOR_SYNC` (47-48),
    `VLLM_SHFL_SYNC` (58)
- Host launcher: `csrc/libtorch_stable/attention/paged_attention_v1.cu` (`paged_attention_v1_launcher`,
  `LAUNCH_PAGED_ATTENTION_V1`, `CALL_V1_LAUNCHER*`), and the dispatch `DISPATCH_BY_KV_CACHE_DTYPE` in
  `csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh` (lines 546-590).
- `vllm/v1/attention/ops/paged_attn.py` (checked for the v1/v2 choice; it no longer makes one).
- Reference semantics: `tests/kernels/attention/test_attention.py` (`ref_single_query_cached_kv_attention`,
  `ref_masked_attention`).
- Raw copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/d11_vllm_paged_attention_v1_v2/` (scratch, not in the repo).

## What it computes

Decode attention against a paged KV cache: one query token per sequence. For sequence s with
`seq_len = seq_lens[s]`, token t < seq_len lives in physical block `block_tables[s, t / block_size]` at
offset `t % block_size`; keys are stored `[num_blocks, num_kv_heads, head_size / x, block_size, x]` (x = 16
bytes / sizeof(cache_t)), values `[num_blocks, num_kv_heads, head_size, block_size]`. With
`g = h / (num_heads / num_kv_heads)`:
`out[s, h, :] = sum_t p_t v[t, g, :]`, `p_t = exp(l_t - max l) / (sum_t' exp(l_t' - max l) + 1e-6)`,
`l_t = scale * q[s, h, :] . k[t, g, :]` (no ALiBi here).

Kernel structure (grid (num_heads, num_seqs, 1), 128 threads = 4 warps per block): each warp walks the
sequence's cache blocks (`block_idx = warp_idx, warp_idx + 4, ...`), each 4-thread group of a warp takes one
token of the block, and the 4 threads of a group compute a partial q.k over 8 of the 32 dims each and finish it
with a 2-step xor-shuffle butterfly. Logits go to dynamic shared memory; the max is reduced by shuffles across
the warp, `red_smem` across warps, and shuffles again; exp and the sum (`block_sum`: shuffles + shared memory +
`__shfl_sync` broadcast), normalisation by `__fdividef(1, exp_sum + 1e-6)`. Then each warp accumulates
p.V for its blocks with float4 reads of the value cache (2 lanes per row of 8 tokens, 16 rows per pass, 2
passes), zeroing value entries past seq_len in the last block, reduces across the 2 lanes by shuffle, across
warps by a tree through shared memory reused from the logits, and warp 0 writes the output.

## Instantiation

- v1 (`paged_attention_v1_kernel`, `PARTITION_SIZE = 0`). Both v1 and v2 are exposed ops
  (`ops.paged_attention_v1` / `ops.paged_attention_v2`; `tests/kernels/attention/test_attention.py` runs
  both). At this commit `vllm/v1/attention/ops/paged_attn.py` no longer holds the v1/v2 choice heuristic, so
  the choice here is v1, the variant whose whole computation is the pinned device function with one launch.
  v2 (the same device function with `PARTITION_SIZE = 512` plus `paged_attention_v2_reduce_kernel`) is not
  ported: at shapes small enough for a proof (`max_seq_len < 512`) it has one partition, and it adds a
  partition-merge kernel. A separate v2 port would be a second benchmark entry.
- `scalar_t = cache_t = float`, `KV_DTYPE = Fp8KVCacheDataType::kAuto`: `DISPATCH_BY_KV_CACHE_DTYPE` dispatches
  `FN(float, float, kAuto)` for an fp32 query with `kv_cache_dtype = "auto"`. fp32 preferred per the rules.
- `HEAD_SIZE = 32` (smallest case of the launcher switch), `BLOCK_SIZE = 8` (smallest case of
  `CALL_V1_LAUNCHER_BLOCK_SIZE`), `NUM_THREADS = 128` (launcher default), `IS_BLOCK_SPARSE = false`
  (`blocksparse_vert_stride = 0` default, not > 1).
- Derived: `THREAD_GROUP_SIZE = 4`, `NUM_THREAD_GROUPS = 32`, `NUM_TOKENS_PER_THREAD_GROUP = 1`,
  `NUM_WARPS = 4`, `VEC_SIZE = 1` (K_vec = Q_vec = float), `NUM_VECS_PER_THREAD = 8`, `x = 4`,
  `V_VEC_SIZE = 4` (V_vec = L_vec = Float_L_vec = float4), `NUM_V_VECS_PER_ROW = 2`, `NUM_ROWS_PER_ITER = 16`,
  `NUM_ROWS_PER_THREAD = 2`.
- Runtime scalars: `alibi_slopes = None` (nullptr), `scale = 1 / sqrt(32)` (as vLLM's tests and models use),
  `tp_rank = 0`, `blocksparse_local_blocks = 0`, `blocksparse_vert_stride = 0`, `blocksparse_block_size = 64`,
  `blocksparse_head_sliding_step = 0` (the defaults of `vllm._custom_ops.paged_attention_v1`).

## Shapes

`q [2, 2, 32]` (num_seqs 2, num_heads 2, head_size 32), `num_kv_heads = 1` (GQA, 2 query heads per KV head),
`key_cache [7, 1, 8, 8, 4]`, `value_cache [7, 1, 32, 8]`, `block_tables [2, 5]` = `[[3, 0, 6, 5, 1],
[4, 2, 0, 0, 0]]`, `seq_lens [2]` = `[37, 13]`, output `ret [2, 2, 32]`.
Sequence 0 has 5 cache blocks, so warp 0 takes two blocks (blocks 0 and 4: the `block_idx += NUM_WARPS` loop
iterates twice) and warps 1-3 one each; sequence 1 has 2 blocks, so warps 2 and 3 do no key/value work. Both
sequences end in a partial block (37 = 4 * 8 + 5, 13 = 8 + 5), exercising the masked logits and the
value-zeroing branch. Physical blocks are scattered and out of order. Two heads share one KV head
(`kv_head_idx = head_idx / num_queries_per_kv`).
Strides from the launcher: `q_stride = query.stride(0) = 64`, `kv_block_stride = key_cache.stride(0) = 256`,
`kv_head_stride = key_cache.stride(1) = 256` (value_cache has the same strides),
`max_num_blocks_per_seq = 5`.
Upstream launch: grid `dim3(2, 2, 1)`, block `dim3(128)`, dynamic shared memory
`max(DIVIDE_ROUND_UP(37, 8) * 8 * 4, (4 / 2) * 32 * 4) = max(160, 256) = 256` bytes.
The launch line is `grid 4 block 128` (the grammar has 1-D grids and no dynamic-shared-memory field); the 3-D
geometry and the 256 bytes are recorded in kernel.cu comments only.

## Changes made while flattening (check against upstream)

1. Templates instantiated (rule 1). `template <...>` headers dropped from `block_sum`,
   `paged_attention_kernel`, `paged_attention_v1_kernel`, `qk_dot_`, `Qk_dot`, `dot<T>`, and the `template <>`
   lines of the dtype_float32 specialisations. In the bodies of `paged_attention_kernel`: `scalar_t` and
   `cache_t` -> `float`, `HEAD_SIZE` -> `32`, `BLOCK_SIZE` -> `8`, `NUM_THREADS` -> `128`, `PARTITION_SIZE` ->
   `0` (so `constexpr bool USE_PARTITIONING = 0 > 0;`, `partition_idx * 0`, `0 / 8` stay as written
   expressions); in `block_sum` `NUM_WARPS` -> `4`; in `qk_dot_` `THREAD_GROUP_SIZE` -> `4`, `N` -> `8`,
   `Vec` -> `float`. Comments keep the template names (e.g. "divides NUM_THREADS").
   `using K_vec = typename Vec<scalar_t, VEC_SIZE>::Type;` -> `using K_vec = float;` (same for `Q_vec`,
   `Quant_vec`); `V_vec`, `L_vec`, `V_quant_vec` -> `float4`; `Float_L_vec = typename FloatVec<L_vec>::Type`
   -> `float4`; in `qk_dot_` `using A_vec = typename FloatVec<Vec>::Type;` -> `using A_vec = float;`.
   `constexpr` value computations (`VEC_SIZE`, `x`, `V_VEC_SIZE`, ...) are kept as written, only with
   `sizeof(float)`.
2. `if constexpr (IS_BLOCK_SPARSE)` (three places) resolved to false: the blocks are dropped (the declarations
   `int bs_block_offset; int q_bs_block_id;` before the first one are kept, as upstream). `if constexpr
   (KV_DTYPE == Fp8KVCacheDataType::kAuto)` (key load and value load) resolved to true: the `else` branches
   (fp8 `scaled_convert`) dropped and the then-statement kept, without the `if constexpr` and its braces
   (`k_vecs[j] = *reinterpret_cast<const K_vec*>(k_ptr + offset1 * 8 * x + offset2);`,
   `v_vec = *reinterpret_cast<const V_vec*>(v_ptr + offset);`).
3. `assert(NUM_THREADS % THREAD_GROUP_SIZE == 0);` removed (rule 5).
4. Instantiated helper names where the call site had explicit template arguments:
   `mul<A_vec, Vec, Vec>(q[0], k[0])` -> `mul_float_float_float(q[0], k[0])` (body of `mul<float, float>`);
   `mul<T, T, T>(a, b)` in `dot<float4>` -> `mul_float4_float4_float4(a, b)` (body of `mul(float4, float4)`);
   `Qk_dot<scalar_t, THREAD_GROUP_SIZE>::dot(...)` -> `Qk_dot_float_4::dot(...)` (struct kept, with its one
   static member); `qk_dot_<THREAD_GROUP_SIZE>(q, k)` -> `qk_dot_(q, k)`; `block_sum<NUM_WARPS>(...)` ->
   `block_sum(...)`; `paged_attention_kernel<scalar_t, ..., IS_BLOCK_SPARSE>(...)` ->
   `paged_attention_kernel(...)`. `sum`, `fma`, `from_float`, `zero`, `dot` are called as written (overload
   resolution picks the same functions). The generic `template <typename T> float dot(T a, T b)` is written
   as its one instance `inline __device__ float dot(float4 a, float4 b)`. Helper overloads not used by this
   instantiation (float2, Float4_, Float8_ versions, `add`, `to_float`, the `Vec`/`FloatVec` trait structs) are
   not copied.
5. `namespace vllm` kept (so `vllm::fma` stays verbatim); everything after the macros is inside it, as upstream.
   Macros copied verbatim from cuda_compat.h and attention_kernels.cuh, including the backslash line
   continuation of `VLLM_SHFL_XOR_SYNC`.
6. `paged_attention_v1_kernel` parameters (rule 3): `out` -> `ret`, `k_cache` -> `key_cache`, `v_cache` ->
   `value_cache` (renamed also in its one call); `q`, `block_tables`, `seq_lens` unchanged. Removed from the
   parameter list and declared as const locals at the top of its body with the values the launcher passes:
   `num_kv_heads = 1`, `scale = 0.176776695f`, `max_num_blocks_per_seq = 5`, `q_stride = 64`,
   `kv_block_stride = 256`, `kv_head_stride = 256`, `tp_rank = 0`, `blocksparse_local_blocks = 0`,
   `blocksparse_vert_stride = 0`, `blocksparse_block_size = 64`, `blocksparse_head_sliding_step = 0`.
   **Beyond rule 3 (pointers, kept as close as possible):** `alibi_slopes` is a local
   `const float* __restrict__ alibi_slopes = nullptr;` (what the launcher passes when `alibi_slopes` is None);
   `k_scale` and `v_scale` (pointers to 1-element float tensors that the kAuto instantiation never reads) are
   locals `= nullptr` instead of real buffers: the spec has no such buffers. `paged_attention_kernel` keeps its
   full upstream signature.
7. Minimal declarations added for clang (not upstream code): `typedef unsigned int uint32_t;`,
   `typedef long long int64_t;`, `#define FLT_MAX __FLT_MAX__` (what `<float.h>` defines), and prototypes of
   `__shfl_xor_sync`, `__shfl_sync`, `__expf`, `__fdividef`.
8. Host code (launchers, dispatch macros, `#include`s, `#undef`s) removed (rule 5). Comments kept, including
   upstream's `"warp"` comment.

Nothing in the arithmetic, loops, bounds, indexing, synchronisation, memory spaces, vector widths, types or
reduction order was changed; every `#pragma unroll` and intrinsic is as written.

## Spec

`spec.py` is written from vLLM's reference `ref_single_query_cached_kv_attention` (gather keys and values
through the block table, softmax of `scale * q . k`, weighted sum of values), with one deliberate departure:
the denominator is `sum of exps + 1e-6`, because vLLM's op divides by `exp_sum + 1e-6f`
(`__fdividef(1.f, exp_sum + 1e-6f)`); over the reals `torch.softmax` differs from the kernel, so the spec
states the op as vLLM computes it. The data-dependent length is written with reductions whose size is read
from `seq_lens` (`core.Sum` / `core.Max` with an `IRead` size, as `lemma.nn.functional.sum_upto` /
`max_upto` do); the key/value gathers are `build` with `IRead` of `block_tables`. Checked numerically
(scratch script, random inputs, these shapes) against a numpy transcription of vLLM's reference plus the 1e-6:
max abs difference 2e-7.

Spec gaps:
- The spec admits `seq_lens[s] = 0` (bound `< 41`), for which the kernel's `-FLT_MAX` max and empty sums give a
  different answer than the spec's `max` (which starts at token 0); vLLM never calls with empty sequences.
  Lemma has no way to state the precondition `1 <= seq_lens[s] <= max_num_blocks_per_seq * block_size`.
- The kernel's `-FLT_MAX` initial max and the masked-logit zeros rely on float semantics (finite maximum,
  `__expf` of a very negative number); the spec is over reals and has no FLT_MAX.
- `__expf` / `__fdividef` are approximate intrinsics; the spec uses exact exp / division (reals; the usual
  reading of rounding as out of scope).
- Block-table entries must be `< num_blocks`; the index bound `< 7` states that, but nothing states that
  entries past `ceil(seq_len / 8)` are unused (they are not read by the kernel; the spec reads them for
  token positions it then does not sum, which is harmless).

## Verdict

Baseline (`python benchmarks/production/run.py d11_vllm_paged_attention_v1_v2 -v --timeout 300`):
**refused, 0.2 s, stage front-end**:

    candidate rejected by the front-end: no backslashes (line continuations)

(The backslash is upstream's line continuation in `VLLM_SHFL_XOR_SYNC`, cuda_compat.h lines 47-48.)

Probing past it on scratch copies only (kernel.cu here unchanged): with comments stripped and the file's own
macros expanded by `cpp`, `#pragma unroll` removed and `__restrict__` removed, the next refusals are
"the name '__shfl_xor_sync' is reserved" (also `__shfl_sync`, `__expf`, `__fdividef`), then "only function
definitions may appear at the top level, found TypedefDecl uint32_t" (and FunctionDecl prototypes), then, with
shuffles replaced by WRONG identity stand-ins just to look further, "mul_float4_float4_float4: unsupported
type `float4`".

## Blockers (whole kernel, not only the first failure)

Front-end screen (`lemma/clang.py screen`):
1. Backslash line continuation in a macro (`VLLM_SHFL_XOR_SYNC`).
2. A string literal `"` inside an upstream comment (`each "warp"`): the screen does not strip comments first.
3. Function-like macros (`MAX`, `MIN`, `DIVIDE_ROUND_UP`, `VLLM_SHFL_XOR_SYNC`, `VLLM_SHFL_SYNC`) and
   `#pragma unroll` (only object-like `#define NAME value` is allowed); `#define FLT_MAX __FLT_MAX__`.
4. Reserved names: `__restrict__`, `__shfl_xor_sync`, `__shfl_sync`, `__expf`, `__fdividef`, `__FLT_MAX__`.

Reader (lifter):
5. Top-level declarations other than function definitions: typedefs, prototypes, `namespace vllm`,
   `struct Qk_dot_float_4` with a static member function, `using` aliases inside functions.
6. Warp shuffles: `__shfl_xor_sync` butterflies (q.k across the 4-thread group; max across the warp and across
   warps; exp-sum in `block_sum`; p.V across the 2 lanes of a row) and the `__shfl_sync(..., 0)` broadcasts.
   Lemma has no warp-level data exchange.
7. Block reductions through shared memory in several phases with lane-guarded reads (`lane < NUM_WARPS ?
   red_smem[lane] : -FLT_MAX`), a tree reduction over warps `for (int i = NUM_WARPS; i > 1; i /= 2)` with
   `__syncthreads()` inside a non-tile loop and in a `__device__` helper (`block_sum`), and shared memory
   (`shared_mem`) reused for a different tensor (logits, then `out_smem`).
8. Data-dependent loop bounds and addresses: `seq_len = seq_lens[seq_idx]` sets `num_seq_blocks`,
   `end_block_idx`, `num_tokens` (bounds of the block loops and of the exp/normalise loops), the masks
   `token_idx >= seq_len`, `block_idx == num_seq_blocks - 1`, `token_idx + j < seq_len`; physical block
   numbers `block_table[block_idx]` give the key/value addresses (gather through an index buffer with an int64
   cast).
9. Dynamic shared memory: `extern __shared__ char shared_mem[]` reinterpreted as `float*`; 256 bytes from the
   launch, not expressible on the launch line.
10. float4 as a value type: `L_vec logits_vec` read from shared memory via `reinterpret_cast<Float_L_vec*>`,
    `V_vec v_vec` read from the value cache, passed by value to `dot`/`mul`, returned, written element-wise
    through `reinterpret_cast<float*>(&v_vec)` (pointer to a local).
11. References: `from_float(float4& dst, ...)`, `from_float(*(out_ptr + row_idx), accs[i])` (store through a
    reference parameter), `zero(float& dst)`, array-reference parameters `const float (&q)[8]`.
12. Pointer arithmetic on locals and parameters (`q_ptr`, `k_ptr`, `v_ptr`, `block_table`, `out_ptr`, `dst`,
    `src`), `reinterpret_cast` loads, `static_cast<int64_t>`, `int64_t` (an integer width other than int),
    `nullptr` pointer locals and `alibi_slopes == nullptr ? ... : alibi_slopes[head_idx]`, `bool` locals,
    uninitialised `int` locals, `char` arrays.
13. A 2-D `__shared__` array of Q_vec (`q_vecs[4][8]`) passed by row to a helper as an array reference.
14. 3-D grid: `blockIdx.y` (sequence), `blockIdx.z`, `gridDim.x` (num_heads), `gridDim.z`; the launch grammar
    is 1-D.
15. Float conditionals the reader does not accept: `mask ? 0.f : qk`, `mask ? qk_max : fmaxf(qk_max, qk)`,
    `(alibi_slope != 0) ? alibi_slope * (token_idx - seq_len + 1) : 0` (int/float mix, comparison of a float
    with 0), `token_idx + j < seq_len ? v_vec_ptr[j] : zero_value`.
16. Approximate intrinsics `__expf`, `__fdividef` (would need to be read as exp and division over reals).
17. `-FLT_MAX` as the identity of the max, and the masked logits set to 0 then excluded only by the loop
    bound `num_tokens` (the proof must show the masked positions never enter the sums).
18. Early `return` under a constant-false condition `if (USE_PARTITIONING && ...)` and a `__device__` function
    called from the `__global__` with 24 arguments including `nullptr` (fine in principle; listed for
    completeness).
19. Prover side, once lifted: the spec's max over a data-dependent number of tokens versus a max computed in
    three stages (per thread group over its warp's blocks, shuffle across the warp, across warps), the exp-sum
    split by `thread_idx` stride 128, the p.V sum split over warps (block_idx mod 4), lanes (token halves of a
    block) and the 4 tokens of a float4, combined by a tree. Each is a regrouping of a sum or max with a
    data-dependent length (`seq_lens[s]`).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/d11_vllm_paged_attention_v1_v2/kernel.cu`: **ok**
with `--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(129): error: more than one instance of overloaded function "__shfl_xor_sync" matches the argument list`
(and the same at the other shuffle calls), then `identifier "__FLT_MAX__" is undefined`. Scaffolding changes,
nothing else:

- The port's "Minimal declarations" for CUDA builtins deleted: `__shfl_xor_sync(unsigned int, float, int)` and
  `__shfl_sync(unsigned int, float, int)` (without NVRTC's `width` parameter, so every call matched both the port's
  declaration and NVRTC's own), `__expf` and `__fdividef` are NVRTC's own. The kernel's `VLLM_SHFL_XOR_SYNC` and
  `VLLM_SHFL_SYNC` macros now call NVRTC's `__shfl_xor_sync(unsigned, float, int, int width = warpSize)`.
- `#define FLT_MAX __FLT_MAX__` changed to the `<float.h>` literal
  `#define FLT_MAX 3.40282346638528859811704183484516925e+38F`: NVRTC does not predefine `__FLT_MAX__`.
- The `typedef unsigned int uint32_t;` and `typedef long long int64_t;` stay (NVRTC has no host headers).
