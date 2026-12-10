# vllm-reshape-and-cache

## Provenance

- Kernel: vLLM `csrc/cache_kernels.cu` @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 265-333
  (`vllm::reshape_and_cache_kernel<scalar_t, cache_t, kv_dt>`).
- Host launcher: same file, lines 850-892 (`CALL_RESHAPE_AND_CACHE`, `reshape_and_cache(...)`):
  grid = num_tokens, block = min(num_heads * head_size / x, 512), no dynamic shared memory, with
  x = key_cache.size(4), block_size = key_cache.size(3), key_stride = key.stride(0),
  value_stride = value.stride(0). Dispatch: `DISPATCH_BY_KV_CACHE_DTYPE` in
  `csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh` lines 302-340 (kAuto + Float ->
  `FN(float, float, kAuto)`).
- Helpers inlined (same commit): `CopyWithScaleOp` (cache_kernels.cu lines 250-262),
  `vec_n_t` (`csrc/quantization/vectorization.cuh` lines 13-16), `DefaultVecOp` and both
  `vectorize_with_alignment` overloads (`csrc/quantization/vectorization_utils.cuh` lines 6-115),
  `enum class Fp8KVCacheDataType` (`csrc/core/vec_dtypes/dtype_fp8.cuh` lines 16-20).
- Reference semantics: `tests/kernels/attention/test_cache.py` `test_reshape_and_cache` (reference loop,
  lines 150-159); `vllm/_custom_ops.py` `reshape_and_cache` (interleaved_v defaults to False).
- License: Apache-2.0.

## Instantiation

`reshape_and_cache_kernel<float, float, Fp8KVCacheDataType::kAuto>`: fp32 key/value with
kv_cache_dtype "auto" (a real dispatch arm). x = 16 / sizeof(float) = 4 (vLLM's key-cache packing,
as the tests' kv_cache_factory builds it), VEC_SIZE = (sizeof(float) == 2) ? 8 : 4 = 4.
interleaved_v = false (the Python default). Contiguous key/value, so key_stride = value_stride =
num_heads * head_size = 16. k_scale / v_scale are 1-element tensors upstream; under kAuto they are
never dereferenced (the ternary picks `0.f`) and CopyWithScaleOp is a plain copy. The README's
"rounding / saturation" blocker belongs to the fp8 arms (`fp8::scaled_convert`), not this one.

## Shapes

key, value [2, 2, 8] (num_tokens = 2, num_heads = 2, head_size = 8); key_cache [2, 2, 2, 2, 4]
(num_blocks = 2, num_heads, head_size / x = 2, block_size = 2, x = 4); value_cache [2, 2, 8, 2];
slot_mapping int64 [2] = [3, 0] in the trace (token 0 -> block 1 offset 1, token 1 -> block 0 offset 0),
4 slots; k_scale, v_scale [1].
Launch: grid 2 (two tokens, two blocks), block = min(2 * 8 / 4, 512) = 4: each lane is one
(head, h_block) pair, so both heads and both x-chunks of a head occur. Every key chunk is 16-byte
aligned at both ends and len = x = 4 is a multiple of VEC_SIZE, so the helper takes its aligned
fast path (one vec_n_t load/store per lane); the prefix/tail paths are kept (decided at run time).
block_size = 2 and two blocks make both block_idx and block_offset nontrivial.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `scalar_t` -> `float`, `cache_t` -> `float`, `kv_dt` ->
   `Fp8KVCacheDataType::kAuto` (written out in place, so the two ternaries read
   `(Fp8KVCacheDataType::kAuto == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale`, kept as ternaries);
   `sizeof(scalar_t)` -> `sizeof(float)`; `template <...>` headers dropped; `namespace vllm { }` dropped.
   `constexpr int VEC_SIZE = (sizeof(float) == 2) ? 8 : 4;` kept.
2. `CopyWithScaleOp<float, float, kAuto>` instantiated as struct `CopyWithScaleOp_float_float_kAuto`;
   its `if constexpr (kv_dt == kAuto)` resolved to `dst = static_cast<float>(src);`, the
   `fp8::scaled_convert` else-branch dropped. In the kernel `CopyWithScaleOp<cache_t, scalar_t, kv_dt>`
   -> `CopyWithScaleOp_float_float_kAuto`.
3. `vec_n_t<float, 4>` instantiated as `struct __align__(4 * sizeof(float)) vec_n_t_float_4 { float val[4]; }`
   (as in vllm-rmsnorm); `vec_n_t<InT, VEC_SIZE>` / `vec_n_t<OutT, VEC_SIZE>` -> `vec_n_t_float_4`.
4. `DefaultVecOp<4, float, float, CopyWithScaleOp<...>>` instantiated as struct
   `DefaultVecOp_4_float_float_CopyWithScaleOp`, body verbatim (`VEC_SIZE` -> 4).
5. `vectorize_with_alignment<4, float, float, VecOp, ScaOp>` (7 arguments) instantiated with
   VecOp = DefaultVecOp_..., ScaOp = `CopyWithScaleOp_float_float_kAuto&` (the kernel passes the lvalue
   `k_op`, so `ScaOp&&` collapses to `&`); `VEC_SIZE` -> 4, `sizeof(InT)`/`sizeof(OutT)` -> `sizeof(float)`.
   Its `static_assert` dropped (compile-time check, rule 5). Body otherwise verbatim, all three paths.
6. The 5-argument overload instantiated likewise: `using Vec = DefaultVecOp<VEC_SIZE, InT, OutT,
   std::decay_t<ScaOp>>` -> `using Vec = DefaultVecOp_4_float_float_CopyWithScaleOp;`,
   `std::forward<ScaOp>(scalar_op)` -> `scalar_op` (forward of an lvalue-reference type is the
   identity; resolved as part of instantiation since `<utility>` is not available to the reader),
   and the explicit `<VEC_SIZE>` dropped at its call. In the kernel,
   `vectorize_with_alignment<VEC_SIZE>(key_src, key_dst, x, 0, 1, k_op)` -> `vectorize_with_alignment(...)`
   (same arguments).
7. `#include <cstdint>` kept as the only include (upstream gets `int64_t`/`uintptr_t` through its
   include chain); all other includes dropped.
8. Kernel renamed `reshape_and_cache_kernel` -> `reshape_and_cache` (the spec function). Pointer
   parameters keep their upstream names (`key`, `value`, `key_cache`, `value_cache`, `slot_mapping`,
   `k_scale`, `v_scale`); the spec outputs ret0 / ret1 are declared `// lemma: update` of
   key_cache / value_cache (the kernel writes the caches in place).
9. Scalar parameters removed and declared as const locals at the top of the body with the values the
   launcher passes at these shapes: `key_stride = 16`, `value_stride = 16`, `num_heads = 2`,
   `head_size = 8`, `block_size = 2`, `x = 4` (int), `interleaved_v = false` (bool). The
   `if (interleaved_v)` branch is kept (runtime condition).
10. `// lemma: shape`, `// lemma: update` and `// lemma: launch reshape_and_cache grid 2 block 4` lines
    added; host code dropped. Comments are upstream's, plus `// ---` provenance lines.
No other change: `if (slot_idx < 0) return;`, int64_t index arithmetic, `__restrict__`, the
`uintptr_t` alignment tests, `min`, `auto*`, `using` aliases, `reinterpret_cast` to vector structs,
`#pragma unroll`, struct calls through `operator()`, stores through `float& dst` are as upstream.
The non-ASCII `≤` in an upstream comment of vectorize_with_alignment is kept verbatim.

## Spec

`spec.py` follows the test reference loop: key_cache[block, :, :, offset, :] = key[i].reshape(heads,
head_size / x, x) and value_cache[block, :, :, offset] = value[i] for block, offset = divmod(slot_mapping[i],
block_size). Lemma has no scatter / index_put, so it is written with `core.Select`: the cache is first
read by slot (`t0[s, h, j, xx]` = token i's element where `s == slot_mapping[i]`, else the old cache at
`[s // 2, h, j, s % 2, xx]`; the bare `s == slot_mapping[i]` lets the tracer bound slot_mapping below 4),
then laid back out as `ret0[b, h, j, o, xx] = t0[b * 2 + o, h, j, xx]`; likewise for value. Later tokens
win, as in the reference loop. Checked in scratch on 4 slot assignments with random data: the spec run
by Lemma matches the numpy reference loop to 1.2e-7 (fp32), and a numpy emulation of the flattened kernel
matches it exactly.

Spec gaps:
- Padded tokens (`slot_mapping[i] == -1`, skipped by the kernel's `if (slot_idx < 0) return;`) cannot be
  traced: Lemma index tensors hold natural numbers. The trace has no padded token.
- The op's precondition that slots are distinct (vLLM allocates them so; with duplicates the kernel
  races) cannot be stated; the spec picks "last token wins".
- No scatter / index_put / `put_row` for several rows at data-dependent positions split over two axes
  (block, offset); spelled with core.Select by hand.
- k_scale / v_scale: arguments of the op, unused under kAuto, so the traced spec has no such inputs
  (an unused argument is dropped), while the kernel keeps them as parameters.

## Baseline verdict

`python benchmarks/production/run.py vllm-reshape-and-cache -v --timeout 300`: **refused, 0.2 s, stage
front-end**: `candidate rejected by the front-end: non-ASCII character` (the upstream comment
`// 0 ≤ prefix < 16`). (An earlier run failed with `no string literals` on a double-quoted word in my own
header comment; reworded.)

Further failures found with scratch-only probes (copies outside the repo, never this kernel.cu):
`≤` replaced -> `the only preprocessor directive is an object-like #define NAME value` (the include);
include replaced by typedefs -> `the name '__align__' is reserved`; `__align__` removed -> `the name
'__restrict__' is reserved`; removed -> `only function definitions may appear at the top level, found
TypedefDecl int64_t`. Probing the upstream text stopped there (enum and structs come next).
A hand-desugared scratch probe of only the kernel's address arithmetic (int slot_mapping, scalar copy
loops, no structs/helpers; NOT a port) gets to: `store to key_cache: the index is the row, an element of
an index input such as position[0], times the 32 elements of a row, plus the place in the row`, i.e. the
data-dependent scatter itself is outside the `// lemma: update` form.

## Blockers (whole kernel)

1. Lexing: non-ASCII character in a comment (`≤`); `#include <cstdint>`.
2. Reserved CUDA words not known: `__restrict__`, `__align__`; `min` (int), `sizeof`, `constexpr` locals.
3. Top-level non-function declarations: `enum class Fp8KVCacheDataType` (and its use in a constant
   ternary `kAuto == kAuto ? 0.f : *k_scale`), structs `vec_n_t_float_4`, `CopyWithScaleOp_...`,
   `DefaultVecOp_...` with `__device__ operator()` members; brace-initialized struct locals
   (`k_op{k_scale_val}`, `Vec{scalar_op}`); calls through `operator()`; `using` aliases and `auto*` locals.
4. Reference parameters: stores through `float& dst` (`dst = static_cast<float>(src)` writes
   `out[i]`, `dst.val[i]` and `value_dst[i * v_dim_stride]`), an rvalue-reference struct parameter, a
   helper calling an overload of itself.
5. Pointer-address control flow: `reinterpret_cast<uintptr_t>(in)`, `addr & (WIDTH - 1)`, the
   `can_vec` fast path with early `return`, prefix/scalar/tail paths, `in += prefix_elems; out += ...;
   len -= ...`. Needs: buffers 16-byte aligned plus offsets (all multiples of 4 floats here) to select the
   fast path, i.e. bitwise `&` on addresses.
6. Vector struct load/store: `reinterpret_cast<const vec_n_t_float_4*>(in)`, `vin_t src = v_in[i]`, an
   uninitialized `vout_t tmp` filled by member stores, `v_out[i] = tmp` (16-byte store into the cache);
   `#pragma unroll` loops over `val[4]`. Only `float4` loads from const inputs are known; stores of a
   vector struct are not.
7. Loops with runtime bounds in the helper: `for (int i = tid; i < num_vec; i += stride)` with `tid = 0`,
   `stride = 1` arguments and `num_vec = len / 4` a local.
8. `const int64_t*` index buffer (`slot_mapping`) and int64_t locals/arithmetic (`token_idx`,
   `slot_idx`, `block_idx`, `v_head_base`, `tgt_value_start` assigned in both arms of `if (interleaved_v)`).
9. Data-dependent control flow: `if (slot_idx < 0) return;` on a value read from an input (signed
   comparison; the reader's integers are naturals). Needs a model of padding (-1) slots on both sides.
10. Data-dependent addresses (scatter): `block_idx = slot_idx / block_size`, `block_offset = slot_idx %
    block_size`, stores at `key_cache + block_idx * 32 + head_idx * 16 + h_block * 8 + block_offset * 4 + i`
    and `value_cache + block_idx * 32 + head_idx * 16 + h_block * 8 + block_offset + i * 2`, from two
    blocks (one per token). `// lemma: update` covers one row at `position[0]` along axis 0; this needs a
    multi-row scatter update whose row index is split over two non-adjacent axes (block, offset), with
    the stored-element map shown one-to-one, which requires the distinct-slots precondition (claim/semantics,
    soundness-critical: duplicate slots are a write race).
11. Pointer parameters not bound to a spec buffer: `k_scale`, `v_scale` (unused under kAuto; `*k_scale`
    is in the dead arm of a constant ternary). Spec front-end drops unused arguments.
12. Pointer locals derived from parameters (`key_src`, `key_dst`, `value_src`, `value_dst`) with int64_t
    offsets, passed to and offset inside the helper.
13. Claim side: two in-place outputs (`ret0` over key_cache, `ret1` over value_cache) in one launch; the
    spec's slot-indexed intermediates t0/t1 (`[s // 2, ..., s % 2, ...]` and `b * 2 + o`) must be matched
    to the kernel's per-lane chunk stores (x = 4 elements per lane, value elements strided by block_size).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/vllm-reshape-and-cache/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with one error:
`kernel.cu(22): catastrophic error: cannot open source file "cstdint"` (the port's own `#include`, not an
upstream line of this file).

Scaffolding change, nothing else: `#include <cstdint>` removed and replaced by `typedef long long int64_t;` and
`typedef unsigned long long uintptr_t;` at the same place, with a comment saying so. `int64_t` is used by the
kernel's index locals and the `slot_mapping` parameter; `uintptr_t` by the alignment check in `vectorize_with_alignment`
(`reinterpret_cast<uintptr_t>(in)`); both are left as upstream wrote them (upstream gets them from the vLLM / torch
headers). No statement of a function body was touched; `__align__`, `__restrict__` and `enum class` are
accepted as written.
