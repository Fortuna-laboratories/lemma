# flashinfer-decode

## Provenance

All files from flashinfer-ai/flashinfer @ f1d6774a7565e5fe4645d80833353ae399ef643a (Apache-2.0).

- Kernel: `include/flashinfer/attention/decode.cuh` lines 218-381, `SingleDecodeWithKVCacheKernel`, and its
  helpers in the same file: `compute_qk` (lines 44-118), `update_local_state` (120-146), `sync_state`
  (148-193). Line 38 (`namespace cg = cooperative_groups;`).
- Host launcher: `decode.cuh` lines 640-760 (`get_heuristic_num_threads`, `SingleDecodeWithKVCacheDispatched`),
  called from `csrc/single_decode.cu` (`single_decode_with_kv_cache`, lines 32-104), JIT config
  `csrc/single_decode_customize_config.jinja` (the generated `Params` struct and `DISPATCH_context`),
  `flashinfer/jit/attention/modules.py` (`gen_single_decode_module`, lines 523-564: additional params and
  variant name), `flashinfer/jit/attention/utils.py` (`generate_additional_params`), `flashinfer/decode.py`
  (`single_decode_with_kv_cache`, lines 1150-1330; `run_single_decode`, lines 409-440).
- Dispatch macros: `include/flashinfer/utils.cuh` (`DISPATCH_GQA_GROUP_SIZE` lines 142-167,
  `DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM` lines 333-340, `ceil_div` lines 344-347).
- Helpers inlined: `math.cuh` (lines 33-43 `log2e_f`, `log2e`, `inf`; 53-57 `ptx_exp2`; 209-213 `ptx_rcp`;
  221-227 `shfl_xor_sync(float, int)`), `cp_async.cuh` (lines 26-36 enums, 44-48 `commit_group`, 54-59
  `wait_group`, 98-136 `pred_load_128b`, 175-185 `pred_load`), `vec_dtypes.cuh` (36-40
  `FLASHINFER_INLINE`, 158-170 `vec_cast<float, half>`, 173-185 `vec_cast<half, float>`, 748-777
  `cast_from_impl`, `cast_load_impl`, `cast_store_impl`, 1699-1767 `vec_t<half, vec_size>`, 2295-2364
  `vec_t<float, vec_size>`), `attention/state.cuh` (24-64 `state_t`), `attention/variant_helper.cuh`
  (`REGISTER_*` macros 28-77, `AttentionVariantBase` 79-97), `attention/variants.cuh` (30-91
  `DefaultAttention`).
- Raw copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/flashinfer-decode/` (scratch, not in the repo).

## What it computes

Decode attention for one request: one query token per query head against a KV cache, grouped-query
attention. With `g = h / group_size`:
`o[h, :] = softmax(q[h, :] . k[:, g, :] * sm_scale) @ v[:, g, :]`. The kernel computes the softmax in base 2
(logits times `sm_scale * log2e`, `ex2.approx`), with an online (running max / running sum) softmax per
thread over its slice of keys, then merges the `bdz` partial states through shared memory
(`sync_state`) and divides by the sum at the end (`OutputTransform`, `rcp.approx`).

Block (8, 4, 4): `tx` (bdx = 8 lanes) holds 8 of the 64 head dims (dot products finished with a 3-step
xor-butterfly shuffle across the 8 lanes), `ty` (bdy = 4) is the query head inside the GQA group (all 4
share the same K/V rows in shared memory), `tz` (bdz = 4) splits the keys of each 16-key tile. K and V
tiles stream into dynamic shared memory with `cp.async` over 2 pipeline stages. Grid (1, 2): one block per
KV head (no KV partition since seq_len <= 256).

## Instantiation

- `DTypeQ = DTypeKV = DTypeO = half`. The decode JIT (`flashinfer/jit/utils.py` `dtype_map`) has no fp32
  type: fp16/bf16 q, fp16/bf16/fp8 KV. fp16 is the native type; read as reals by Lemma.
- `HEAD_DIM = 64` (smallest head dim the JIT dispatches; `vec_size = max(16 / 2, 64 / 32) = 8`,
  `bdx = 8`).
- `POS_ENCODING_MODE = kNone` (Python default `pos_encoding_mode="NONE"`).
- `AttentionVariant = DefaultAttention<false, false, false, false>` (what `gen_single_decode_module`
  names for `window_left = -1` (default), `logits_soft_cap = 0` (default), no ALiBi).
- `num_stages_smem = 2` (compute capability >= 8; FLASHINFER_CP_ASYNC_ENABLED, so the `cp.async` PTX
  paths of `cp_async.cuh`, not the plain-copy `#else` paths).
- GQA group size 4 (`DISPATCH_GQA_GROUP_SIZE`, the Llama-style GQA case): `bdy = 4`,
  `num_threads = max(get_heuristic_num_threads(4, 2) = 128, 8 * 4) = 128`, `bdz = 4`,
  `tile_size_per_bdx = 1` (GROUP_SIZE != 1). Group size 1 would need `bdz = 16`, `tile_size_per_bdx = 8`,
  i.e. 128 keys per tile; group size 4 gives 16 keys per iteration, the smallest real tile.
- `sm_scale = 1 / sqrt(64) = 0.125` (Python default), `return_lse = False` (default, `lse = nullptr`),
  NHD layout (default), `rope_scale = 1`, `rope_theta = 1e4` (defaults; unused in kNone).

## Shapes

q [8, 64] (num_qo_heads = 8), k, v [38, 2, 64] (kv_len 38, num_kv_heads 2, NHD), output [8, 64].
num_kv_heads = 2 -> two blocks. kv_len = 38 -> ceil(38 / 16) = 3 iterations of the 16-key main loop, so both
smem stages are used and stage 0 is reused (the prefetch of tile 2 inside iteration 0 really loads, rows 32-37
only; the prefetches of tiles 3 and 4, rows 48-79, are predicated off). Every lane role is populated (8 dim
lanes, 4 heads, 4 key slices). 38 <= 256: the single-chunk launch, `kv_chunk_size = seq_len = 38`.
kv_len is deliberately NOT a multiple of the 16-key tile (nor of the 4-key slice), so the bounds logic that
upstream runs on real inputs is live: in the last tile (keys 32-47) slice tz=0 (keys 32-35) is fully valid,
tz=1 (36-39) is half masked (36, 37 valid; 38, 39 masked), tz=2 and tz=3 (40-47) are fully masked. So the
`(iter_base + tz * 4 + j < iter_bound && mask) ? s[j] : -math::inf` select fires, K rows 38-47 of the tile
are not copied (kNoFill: the stage-0 slots keep the stale rows of tile 0, which `compute_qk` reads and the
`-inf` select discards), and V rows 38-47 are zero-filled (kFillZero, src-size 0) and multiplied by
`exp2(-inf - m) = 0`. (Shapes changed from kv_len 48 after review; 48 left all of this dead.)
Not reached at any kv_len with more than one iteration: the `m_scaled` clamp (`st.m == -inf`) and the
`sync_state` merge with a `-inf` state need a key slice with no valid key at all, i.e. kv_len <= 12, which
has a single iteration and never reuses a stage. 38 keeps the pipeline; those paths stay dead here.
Upstream launch: grid dim3(1, 2), block dim3(8, 4, 4), dynamic shared memory
`max(2*2*4*1*4*64*2, 4*4*64*4) + 2*4*4*4 = 8320` bytes.

## Changes made while flattening (check against upstream)

1. Templates instantiated as above. `template <...>` headers dropped; every template parameter replaced by
   its value in place (`bdx` -> 8, `bdy` -> 4, `bdz` -> 4, `vec_size` -> 8, `tile_size` -> 4 (=
   `bdy * tile_size_per_bdx`), `tile_size_per_bdx` -> 1, `num_stages_smem` -> 2), keeping the arithmetic as
   written (`8 / 2`, `4 * 1 * 4`, `2 * 4 * 1 * 4 * head_dim * sizeof(half)`, ...). `DTypeQ/DTypeKV/DTypeO`
   -> `half`; the three `using DTypeX = typename Params::DTypeX;` lines dropped.
2. `if constexpr (pos_encoding_mode == PosEncodingMode::kRoPELlama)` resolved to the else branch in the
   kernel (q load) and in `compute_qk` (k load); the RoPE branches (freq computation, `vec_apply_llama_rope`)
   dropped. `vec_t<float, vec_size> freq;` stays declared and passed, as upstream.
   `if constexpr (variant.use_softmax)` (two in `compute_qk`, one in `sync_state`) resolved to true, the
   conditions removed and the bodies kept; the `else` branch of `sync_state` dropped.
   `if constexpr (bdz > 1)` in `sync_state` resolved to true (condition removed, body kept).
   In `DefaultAttention` the `use_custom_mask`, `use_sliding_window`, `use_logits_soft_cap`, `use_alibi`
   branches resolved to false (constructor keeps `sm_scale_log2 = params.sm_scale * math::log2e;`,
   `LogitsTransform` is `return logits;`, `LogitsMask` is `bool mask = true; return mask;`).
   `get_v_scale`: `has_v_scale_v<Params>` is false for the generated Params -> `return 1.0f;`.
   `cast_load_impl` / `cast_store_impl`: `std::is_same_v<half, float>` false -> else branches.
   `vec_cast<.., ..>::cast<8>`: `vec_size == 1` false -> the loop branch.
   `pred_load<128, ...>`: `num_bits == 128` -> one `pred_load_128b`; `pred_load_128b`: the
   `FLASHINFER_CP_ASYNC_ENABLED` branch and the `fill_mode` / `prefetch_mode` branches for each instance.
   `wait_group<n>` / `commit_group`: `#ifdef FLASHINFER_CP_ASYNC_ENABLED` resolved (taken).
3. Instantiated names: `vec_t<float, 8>` -> `vec_t_float_8`, `vec_t<half, 8>` -> `vec_t_half_8`,
   `state_t<8>` -> `state_t_8`, `vec_cast<float, half>` -> `vec_cast_float_half` (call
   `vec_cast<..>::cast<vec_size>(...)` -> `vec_cast_float_half::cast(...)`), `vec_cast<half, float>` ->
   `vec_cast_half_float`, `DefaultAttention<false, false, false, false>` ->
   `DefaultAttention_false_false_false_false`, `wait_group<2 * num_stages_smem - 1>` -> `wait_group_3`,
   `wait_group<0>` -> `wait_group_0` (asm operand `"n"(n)` -> `"n"(3)` / `"n"(0)`),
   `pred_load<vec_bits, kPrefetch, kNoFill>` -> `pred_load_128_kPrefetch_kNoFill`, `... kFillZero` ->
   `pred_load_128_kPrefetch_kFillZero`, `pred_load_128b<...>` -> `pred_load_128b_kPrefetch_kNoFill` /
   `pred_load_128b_kPrefetch_kFillZero`, `compute_qk<...>`, `update_local_state<...>`, `sync_state<...>`
   called without template arguments. Member templates `cast_from<T>`, `cast_load<T>`, `cast_store<T>`
   instantiated for the one T each is called with. Forward declarations of `vec_t_half_8`, `vec_t_float_8`
   and the four `cast_*_impl` functions added (clang needs them once the class bodies are no longer
   templates).
4. Members of the vector / state structs that the kernel never calls are omitted (`fill`, `memcpy`,
   `load/store_global_*` of `vec_t_half_8`; `memcpy`, `load/store_global_*` of `vec_t_float_8`;
   `get_lse`, `normalize`, `merge(const state_t&)` of `state_t`; `QueryTransform`, `KeyTransform`,
   `update_m_d`, base `LogitsTransform/LogitsMask` of the variant base). `static_assert`s dropped.
   `math` keeps only `log2e_f`, `log2e`, `inf`, `ptx_exp2(float)`, `ptx_rcp`, `shfl_xor_sync(float, int)`.
5. Namespaces: `flashinfer` and the anonymous namespace dropped (no call site names them); `math`,
   `cp_async` kept so that `math::...`, `cp_async::...` call sites stay verbatim. Doxygen comment blocks
   (`/*! ... */`, which contain backslash commands) dropped; ordinary comments kept.
6. **Kernel parameters (beyond rule 3; kept as close as possible).** Upstream takes one
   `const __grid_constant__ Params params` struct. The kernel now takes the buffers as
   `(const half* q, const half* k, const half* v, half* ret)`; the lines `const DTypeQ* q = params.q;`,
   `const DTypeKV* k = params.k;`, `const DTypeKV* v = params.v;` are dropped (the parameters have those
   names), and `DTypeO* o = params.o;` is dropped with its one use renamed `o` -> `ret` (the spec output).
   Because the variant, `compute_qk` and the scalar reads still take `params`, a local `Params params;` is
   declared at the top of the kernel and its scalar fields are set to what the host sets for these shapes
   (single_decode.cu setter lines + `ADDITIONAL_PARAMS_SETTER` + `params.kv_chunk_size = seq_len` from
   `SingleDecodeWithKVCacheDispatched`): `lse = nullptr`, `maybe_alibi_slopes = nullptr`, `kv_len = 38`,
   `num_qo_heads = 8`, `num_kv_heads = 2`, `q_stride_n = 8 * 64`, `q_stride_h = 64`, `kv_stride_n = 2 * 64`,
   `kv_stride_h = 64`, `window_left = -1`, `logits_soft_cap = 0.0`, `sm_scale = 0.125`,
   `rope_rcp_scale = 1.0`, `rope_rcp_theta = 0.0001`, `kv_chunk_size = 0` then `= 38`. The pointer fields
   `q, k, v, o` are left unset (never read now). The lines `const uint32_t q_stride_n = params.q_stride_n;`
   etc. stay verbatim. The `Params` struct is the jinja template rendered with this config
   (`double` scalars as generated). `__grid_constant__` gone with the parameter.
7. `float* lse = params.lse;` and the block `if (lse != nullptr) { lse[...] = st_local.get_lse(); }`
   removed: `lse` is nullptr for `return_lse=False` (rule 5).
8. Minimal declarations (not upstream; each a blocker): `__host__` macro, `size_t`, `uint8_t`, `uint32_t`,
   `int32_t` typedefs, structs `float2`, `int4`, `half2`, `make_float4`, `__half22float2`,
   `__float22half2_rn`, `__cvta_generic_to_shared`, CUDA `max(float, float)`, `min(unsigned, unsigned)`,
   `cooperative_groups::{thread_block, grid_group, this_thread_block, this_grid}`,
   `cuda::std::numeric_limits<float>::{infinity, max}` (constexpr bodies, as libcu++), `std::max`
   (constexpr body, as libstdc++; used in the constant `smem_kv_region`). `#include <cuda_fp16.h>` kept
   (Lemma allows it). The file parses with clang 18 (`-x cuda --cuda-device-only -std=c++14/17`) with
   Lemma's prelude and no errors.
9. `// lemma: launch SingleDecodeWithKVCacheKernel grid dim3(1,2) block dim3(8,4,4) smem 8320` added: this is
   upstream's launch exactly (SingleDecodeWithKVCacheDispatched, seq_len <= 256 branch: nblks dim3(1,
   num_kv_heads), nthrs dim3(bdx, bdy, bdz), smem_size 8320 B, under the 48 KB default so the host's
   cudaFuncSetAttribute(MaxDynamicSharedMemorySize) is a no-op here). Lemma's launch grammar today is
   `grid G block B` (1-D) with no dynamic-smem field, so the line does not match it. It is written in the
   form a 3-D + smem extension would take, NOT as a 1-D stand-in: an earlier version used `grid 2 block 128`,
   which is a different launch (threadIdx.x 0..127, threadIdx.y = threadIdx.z = blockIdx.y = 0, so
   `q + qo_head_idx * q_stride_h + tx * 8` would read past q) and was removed after review.
No other change: `#pragma unroll` / `#pragma unroll 2`, inline PTX (`ex2.approx`, `rcp.approx`,
`shfl.sync.bfly`, `cp.async.*`), `cg` barriers, shared-memory layout and pointer casts
(`(half*)smem`, `reinterpret_cast<float*>(smem)`, `(float*)(smem + smem_kv_region)`), `-math::inf`
masking, `max` clamps, index arithmetic and loop bounds (`ceil_div(kv_chunk_size, 1 * 4 * 4)`) are as upstream.

## Spec

`spec.py`: `q.unflatten(0, (2, 4))`, `einsum("g r d, t g d -> g r t") * 64 ** -0.5`, `softmax(-1)`,
`einsum("g r t, t g d -> g r d", p, v)`, `flatten(0, 1)`, from the operation's definition (natural-base
softmax). No spec gap for the math itself: fp16 inputs/outputs and the fp32 accumulation are reals to
Lemma. What the claim side must bridge: the kernel uses base 2 (`exp2(x * sm_scale * log2e - m)` with
`log2e = 1.44269504f`), the spec `exp(x * 0.125 - max)`; the online softmax plus a 4-way merge of partial
states; `rcp.approx(d)` for `1 / d`; masking by `-inf` for keys beyond the chunk (keys 38-47 of the last tile
at these shapes).

Numerical check: the reader stops at the front end, so the interpreter could not be used. A float64
numpy emulation of the flattened kernel (scratch: smem stages, predicated loads, per-thread online
softmax, butterfly sums, `sync_state` merge, `OutputTransform`) agrees with the spec formula to 2.8e-16
at kv_len 38 (also 2.2e-16 at 33, 3.3e-16 at 40 and 48) on random inputs (scratch file `/tmp/claude-0/s/887521186631/scratchpad/emulate.py`).

## Baseline verdict

`python benchmarks/production/run.py flashinfer-decode -v --timeout 300`: **refused, 0.2 s, stage
front-end**: `candidate rejected by the front-end: no preprocessor (but for #include <cuda_fp16.h> or
<cuda_bf16.h>)`.

Why that message: `lemma verify` routes a candidate to the clang reader only if it has a line matching the 1-D
`// lemma: launch K grid G block B` grammar (`kernels.has_launches`). The real 3-D + smem launch line does not
match, so the file falls to the older single-function reader (`cuda.py`), whose screen refuses any `#` other than the include
(here `#define __host__`, `#define FLASHINFER_INLINE`, `#pragma unroll`). So the first failure is, in substance, "no launch line
the reader understands": a 3-D launch grammar with dynamic smem is the first thing to add.
Scratch probe (copy outside the repo with the line replaced by the old 1-D `grid 2 block 128`): the clang reader
refuses with `no backslashes (line continuations)` (the `"\n"` in the inline-PTX strings of
`cp_async.cuh`), as before the review.

Further failures, found with scratch-only probes (copies outside the repo, never this kernel.cu): with
the `\n` removed -> `no string literals` (the asm strings); with every `asm` statement deleted and the
`#define`s expanded -> `the name '__SIZE_TYPE__' is reserved`, then `the name '__attribute__' is reserved`,
then `the name '__half22float2' is reserved` (likewise `__float22half2_rn`, `__cvta_generic_to_shared`,
`__builtin_huge_valf`, libstdc++ `_Tp`/`__a`); with those renamed -> `only function definitions may appear
at the top level, found TypedefDecl size_t`. Probing stopped there: everything below needs the reader to
accept non-function top-level declarations first.

## Blockers (whole kernel)

1. Inline PTX (string literals with `\n`): `ex2.approx.ftz.f32` (`math::ptx_exp2`, in `compute_qk` and
   `state_t::merge`), `rcp.approx.ftz.f32` (`math::ptx_rcp`, `OutputTransform`), `shfl.sync.bfly.b32`
   (`math::shfl_xor_sync`), `cp.async.cg.shared.global.L2::128B` with and without predicate register /
   src-size operand, `cp.async.commit_group`, `cp.async.wait_group N`. Needs: a trusted reading of each as
   the real op (2^x, 1/x, lane exchange, predicated / zero-filling 16-byte copy, async-group fences).
2. Warp shuffle reduction: `for (offset = 8 / 2; offset > 0; offset /= 2) s[j] += math::shfl_xor_sync(s[j],
   offset);` - an xor butterfly over 8-lane groups of a warp (full-warp mask) completing the dot product.
   Needs lane-exchange semantics and the claim that the butterfly gives each lane the sum of its 8-lane group.
3. Asynchronous copy pipeline: `cp.async` into shared memory with `commit_group` / `wait_group<3>` /
   `wait_group<0>` and `block.sync()`; correctness depends on group accounting (at most 3 pending groups
   = the tile being consumed has landed) across a 2-stage ring buffer (`stage_idx = (stage_idx + 1) % 2`),
   K prefetched 2 tiles ahead while V of the current tile is in flight. Needs a model of async copies
   and group waits.
0. Launch description (first failure): 3-D geometry grid dim3(1, 2) x block dim3(8, 4, 4) and 8320 bytes of
   dynamic shared memory. The grammar has neither, and without a matching launch line the file is sent to
   the legacy reader. Needs `grid`/`block` with up to three dimensions and an `smem` field (lifter, Tier 2).
4. Dynamic shared memory: `extern __shared__ uint8_t smem[]` (8320 bytes) carved by pointer casts into
   `half* k_smem`, `half* v_smem` and `float* smem_md`, and reused by `sync_state` as `float*` storage for
   the 16 partial `o` vectors (type punning of the same bytes as half then float), plus `smem_md` at
   byte offset `smem_kv_region`. Launch grammar needs a dynamic-smem field (see 0).
5. Multi-dimensional launch: `blockIdx.y`, `threadIdx.y`, `threadIdx.z` with grid dim3(1, 2) and block
   dim3(8, 4, 4); the reader must give each its own range (see 0).
6. Cooperative groups: `cg::this_thread_block()`, `block.sync()` (as `__syncthreads`), `cg::this_grid()`
   (unused value).
7. Structs and member functions: `vec_t_float_8` (`float4 data[2]` accessed as `float*` via
   `operator[]` / `ptr()` / `reinterpret_cast`), `vec_t_half_8` (`int4 data[1]` as `half*`), `state_t_8`
   with constructor, `init`, `merge`, `Params` (local struct with field writes/reads, `double` fields,
   member functions `get_qo_len/get_kv_len`), the variant struct with inheritance, a constructor,
   `static constexpr bool use_softmax`, member functions; struct values passed by value
   (`variant` into `compute_qk` / `sync_state`) and by (const) reference (`state_t_8&`, `vec_t_float_8&`).
8. Vector-type reinterpretation for loads and conversions: `((int4*)ptr)[i]` 16-byte loads/stores of 8
   halves, `((float2*)dst)[i] = __half22float2(((half2*)src)[i])`, `__float22half2_rn` (half2 <-> float2
   conversion intrinsics), `((float4*)ptr)[i]` loads/stores of shared memory, `make_float4`. Only
   `float4` reads from const float* parameters are known today.
9. Top-level non-function declarations: typedefs, namespaces (`math`, `cp_async`, `cg` alias,
   `cooperative_groups`, `cuda::std`, `std`), enum classes, class templates (`numeric_limits`), function
   template (`std::max`), `constexpr` globals (`math::log2e`, `math::inf`), `#define` macros
   (`FLASHINFER_INLINE`, `__host__`), `__attribute__((aligned))`, reserved names.
10. Pointer arithmetic on locals and parameters: `half* k_smem = (half*)smem`, `smem + (stage_idx * 4 +
    tz) * 4 * 1 * head_dim` passed to helpers, `ret + (...)` passed to `cast_store`, `q + ...` to `cast_load`.
11. Data-dependent / runtime bounds and predicates: the main loop bound
    `ceil_div(kv_chunk_size, 16)` with `kv_chunk_size = min(kv_chunk_size, seq_len - chunk_start)` (a
    runtime value read from the `params` struct, constant at these shapes), load predicates
    `producer_kv_idx_base + ... < chunk_end`, the logit mask
    `(iter_base + tz * 4 + j < iter_bound && mask) ? s[j] : -math::inf`, `uint32_t` locals updated in the
    loop (`producer_kv_idx_base`, `consumer_kv_idx_base`, `stage_idx`, `kv_chunk_size` reassigned).
12. Integer/bool types: `uint32_t`/`size_t` arithmetic, `bool` locals, `(int)predicate`,
    `static_cast<uint32_t>(__cvta_generic_to_shared(...))`, `uint8_t` shared array, `sizeof`.
13. Float specials and comparisons: `-math::inf` (IEEE -infinity), `cuda::std::numeric_limits<float>::max()`,
    `max(st.m, s[j])`, `max(m_prev - m, -math::inf)`, `(m != -math::inf) ? ptx_rcp(d) : 0.f` (float
    inequality test selecting a value), `double` arithmetic in `params.sm_scale * math::log2e`.
14. Per-thread arrays and locals: `float s[4]` written in `compute_qk` and read in `update_local_state`
    via a pointer parameter; `#pragma unroll 2` main loop that is neither a constant-bound tile loop nor
    a carried-float loop of the known kinds (it carries a struct `state_t_8` and integer state, has
    four barriers in its body, and its bound is a runtime value).
15. Shared-memory state merge (`sync_state`): lane `tx == 0` writes `m`, `d` to `smem_md`, all lanes write
    `o`, barrier, every thread re-inits and merges the 4 `tz` states with `exp2` rescaling (an online
    softmax combine across threads). Claim side must relate that to one softmax over 38 keys.
16. Prover / claim: base-2 softmax (`exp2(x * sm_scale * log2e)` vs the spec `exp(x * 0.125)`, with
    `log2e` a float constant, so `exp2(log2e * y) = exp(y)` holds only up to the rounding of `log2e`),
    online softmax across 3 tiles and 4 key slices, split dot product (8 lanes x 8 dims, butterfly),
    `rcp(d)` for `1 / d`, GQA index mapping (`qo_head_idx = blockIdx.y * 4 + threadIdx.y`, keys shared by
    the 4 heads of a group) and the NHD strides (`row * 128 + head * 64 + tx * 8`).
17. Out-of-range global addresses under predicated-off `cp.async`: the K/V prefetches form
    `k + (producer_kv_idx_base + (tz * 4 + ty) * 1 + j) * kv_stride_n + ...` for rows up to 79 of a 38-row
    buffer (rows 38-47 in iteration 0, 48-63 in iteration 1, 64-79 in iteration 2). kNoFill issues no copy
    (`@p cp.async`), but kFillZero issues `cp.async` with src-size 0 at that address. The reader must model a
    predicated-off or zero-size copy as no read of global memory (not refuse it as out of bounds, and not
    treat it as a read) and the kFillZero one as writing 16 zero bytes to shared memory.
18. Reads of stale shared memory whose values are discarded: in the last tile `compute_qk` reads K slots of
    rows 38-47 that kNoFill left holding tile-0 rows (and, at other shapes, slots never written at all), and
    the result is dropped only by the `-inf` select; `update_local_state` reads zero-filled V rows that are
    multiplied by `exp2(-inf - m) = 0`. The reader must not require those smem values to be defined (or must
    track that they are selected away), and the prover must use `exp2(-inf) = 0` and `0 * v = 0`.

## Review response

- Launch line: accepted. The 1-D placeholder was a different launch; replaced by upstream's real geometry and
  smem size (change 9), recorded as blocker 0. Consequence noted under Baseline verdict (legacy-reader route).
- Shapes: accepted with kv_len 38 instead of the suggested 40 or 33: still 3 iterations reusing stage 0, no
  larger, and the last tile has a fully valid, a partially masked and two fully masked key slices, so the mask
  fires both within a slice and for whole slices. The reviewer's further claim that a non-multiple of 16
  makes the `m_scaled` clamp and the merge-with-`-inf` paths live is not right: those need a slice with no
  valid key in any tile (kv_len <= 12, one iteration); see Shapes.
- Blockers: added 17 (OOB addresses under predicated cp.async, src-size 0) and 18 (stale/zero-filled smem
  read and discarded). Upstream checked at f1d6774a (decode.cuh lines 218-381, the mask at compute_qk line
  ~98, cp_async.cuh pred_load_128b).
- Optional `const Params params = {...}` aggregate init: not applied (the sequential writes mirror the host
  setter lines one for one, which is easier to check against single_decode.cu).


## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/flashinfer-decode/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(43): error: identifier "__SIZE_TYPE__" is undefined` (the port's own `typedef __SIZE_TYPE__ size_t;`).
Scaffolding changes, nothing else:

- The port's "Minimal declarations (NOT upstream code)" block deleted. NVRTC (and `<cuda_fp16.h>`, which stays
  included) provides what it redeclared: the `__host__` macro, `size_t`, `float2`, `int4`, `half2` (the port had
  defined its own `struct half2 { half x, y; }` over the real one), `make_float4`, `__half22float2`,
  `__float22half2_rn`, `__cvta_generic_to_shared`, `max(float, float)`, `min(unsigned, unsigned)`. Added
  `typedef unsigned char uint8_t;`, `typedef unsigned int uint32_t;`, `typedef int int32_t;` (NVRTC has no host
  headers).
- The stub `namespace cooperative_groups { class thread_block { sync }; class grid_group { sync }; this_thread_block;
  this_grid }`, declarations with no bodies, replaced by the real `#include <cooperative_groups.h>` (`cg::this_thread_block()`,
  `cg::this_grid()`, `block.sync()`, `grid.sync()` are the real ones).
- The stub `namespace cuda { namespace std { class numeric_limits<float> { infinity(), max() } } }` (hand-written
  bodies `__builtin_huge_valf()` and `3.40282347e+38F`) replaced by the real `#include <cuda/std/limits>`
  (`cuda::std::numeric_limits<float>::infinity()` and `max()`, used in `math::inf` and in the `m_scaled` line).
- The stub `namespace std { template <typename _Tp> constexpr const _Tp& max(...) }` (a hand-written libstdc++ `max`)
  replaced by `#include <cuda/std/__algorithm/max.h>` with `namespace std { using namespace ::cuda::std; }`, so
  `std::max` in a constant expression is libcudacxx's (CCCL 12.9 has no public `<cuda/std/algorithm>`).
