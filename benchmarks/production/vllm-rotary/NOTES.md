# vllm-rotary

vLLM `rotary_embedding` (`torch.ops._C.rotary_embedding`), NeoX-style RoPE applied **in place** to
query and key, with cos/sin rows gathered from `cos_sin_cache` at `positions[token]`:
for each token t, head h, j < rot_dim/2, with c = cache[pos[t], j], s = cache[pos[t], rot_dim/2 + j]:
`x' = x*c - y*s`, `y' = y*c + x*s`, where x = q[t, h, j], y = q[t, h, rot_dim/2 + j].

## Provenance (vllm-project/vllm @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, Apache-2.0)

- `csrc/pos_encoding_kernels.cu`
  - L8-L33 `apply_token_rotary_embedding` -> inlined (as a device function)
  - L35-L74 `apply_rotary_embedding` -> inlined (as a device function)
  - L76-L99 `rotary_embedding_kernel` -> the kernel
  - L103-L203 `rotary_embedding` (host launcher: grid = num_tokens, block = min(num_heads * rot_dim / 2, 512),
    no dynamic shared memory; strides; `VLLM_STABLE_DISPATCH_FLOATING_TYPES` over query and cache dtype)
  - L205-L373 `rotary_embedding_out` / `rotary_embedding_out_kernel`: a different (out-of-place) op, not ported.
- `csrc/core/cuda_compat.h` L40-L44: `VLLM_LDG(arg)` = `__ldg(arg)` (non-ROCm).
- `csrc/dispatch_utils.h` L39-L46: dispatch over Float, Half, BFloat16.
- `vllm/_custom_ops.py` L170-L195: `rotary_embedding(..., rope_dim_offset=0, inverse=False)`.
- Reference semantics: `vllm/model_executor/layers/rotary_embedding/base.py` `RotaryEmbedding.forward_static`
  and `common.py` `ApplyRotaryEmb.forward_static` (index_select, chunk, x1*cos - x2*sin, x2*cos + x1*sin, cat).

## Instantiation and why

`rotary_embedding_kernel<float, float, true>`.
- fp32 query and fp32 cache: both dispatched by `VLLM_STABLE_DISPATCH_FLOATING_TYPES`; fp32 preferred by the rules.
- IS_NEOX = true: the NeoX layout (rotate halves) used by Llama-family models; GPT-J (`IS_NEOX = false`) is the
  other dispatched instantiation and differs only in `x_index`/`y_index`.
- rope_dim_offset = 0, inverse = false: the defaults of `vllm._custom_ops.rotary_embedding` (the call every
  `RotaryEmbedding.forward_cuda` makes).
- key present (`key != nullptr`), flat layout `[num_tokens, heads * head_size]`, so
  `head_stride = head_size` (the launcher's `query_ndim == positions_ndim + 2 ? ... : head_size`).

## Shapes

positions int64 [2], query [2, 16], key [2, 8], cos_sin_cache [4, 8]; num_tokens = 2 (two blocks),
num_heads = 2, num_kv_heads = 1 (GQA, `num_heads % num_kv_heads == 0`), head_size = rot_dim = 8 (full rotary,
`rot_dim + rope_dim_offset <= head_size`), max_position = 4.
Launch as the host launcher computes: grid = num_tokens = 2, block = min(2 * 8 / 2, 512) = 8, no shared memory.
Strides: query_stride = query.stride(0) = 16, key_stride = 8, head_stride = head_size = 8.
With block 8: the query loop (nq = 8) gives each lane one (head, rot_offset) pair; the key loop (nk = 4) runs
only on lanes 0-3, so both "all lanes" and "some lanes idle" roles occur. Partial rotary (rot_dim < head_size)
is not exercised: the kernel leaves the tail untouched, which this instantiation shows no differently.

## Changes made while flattening (check against upstream)

1. Templates instantiated: `scalar_t` -> `float`, `cache_t` -> `float`, `IS_NEOX` -> `true`; `template<>` headers
   dropped; explicit template argument lists at the two helper calls dropped
   (`apply_token_rotary_embedding<scalar_t, cache_t, IS_NEOX>(...)` -> `apply_token_rotary_embedding(...)`,
   same for `apply_rotary_embedding`). `static_cast<scalar_t>` -> `static_cast<float>`,
   `static_cast<float>` kept.
2. In `apply_token_rotary_embedding`, `if (IS_NEOX) { A } else { B }` (a plain `if` on the template constant)
   resolved to `A`; the GPT-J branch `B` (x_index = 2*rot_offset ...) dropped as dead for IS_NEOX = true.
   Declarations `int x_index, y_index; float cos_f, sin_f;` kept and the assignments kept as assignments.
3. `VLLM_LDG(p)` macro expanded to `__ldg(p)` (cuda_compat.h, non-ROCm branch).
4. `namespace vllm { }` dropped (the kernel and helpers are at top level).
5. Kernel renamed `rotary_embedding_kernel` -> `rotary_embedding` (the spec function). Pointer parameters
   `positions`, `query`, `key`, `cos_sin_cache` keep their upstream names, which are the spec's input names.
6. Scalar parameters removed from the kernel's parameter list and declared as const locals at the top of the body
   with the values the launcher passes at these shapes:
   `const int rot_dim = 8; const int64_t query_stride = 16; const int64_t key_stride = 8;
   const int64_t head_stride = 8; const int num_heads = 2; const int num_kv_heads = 1; const int head_size = 8;
   const int64_t rope_dim_offset = 0; const bool inverse = false;` (types as upstream).
   The helpers keep their full parameter lists; the kernel passes these locals as upstream passes its parameters.
7. Added `// lemma: shape` lines for the four buffers, `// lemma: update ret0 query`, `// lemma: update ret1 key`
   (the spec returns the rotated query and key; the kernel writes them into query's and key's own memory), and
   `// lemma: launch rotary_embedding grid 2 block 8`. Host code dropped.
No other change: `__restrict__`, `inline`, `__ldg`, `int64_t` positions and strides, the `key != nullptr` test,
the `if (inverse)` negation, both block-stride loops, the in-place stores through `arr`, and all arithmetic are
as upstream.

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/vllm-rotary/kernel.cu`:
**ok** with `--std=c++14` (no `"std"` key needed in `meta.json`). Before this change NVRTC rejected
the text with 12 errors, all the same one: `error: identifier "int64_t" is undefined`, first at
`kernel.cu(47)` (`const int64_t query_stride, const int64_t key_stride,` in the parameter list of
`apply_rotary_embedding`), then at the other `int64_t` parameters, at `const int64_t token_head`
in both loops, at `const int64_t* __restrict__ positions`, at the four `const int64_t` locals of
the kernel and at `int64_t pos = positions[token_idx];`. Those lines are upstream's (or the port's
const locals with upstream's types) and are left as they are.

Scaffolding changes, nothing else:

1. Added `typedef long long int64_t;` at the top of the file, after the `// lemma:` lines.
   Upstream gets `int64_t` from host headers (`torch_utils.h` includes the torch headers and
   `<deque>`, `<mutex>`, `<string>`, `<vector>`), which NVRTC does not have. `long long` is 64 bits
   on every NVRTC target. Including `<cuda/std/cstdint>` with `using ::cuda::std::int64_t;` instead
   gives the same PTX, line for line (checked in a scratch copy); the typedef is used because it
   needs no header.

Nothing else needed changing. The port had no host include and no port-written declaration of
something NVRTC has: `__ldg`, `threadIdx`, `blockIdx`, `blockDim` and `nullptr` are NVRTC's own.
No statement of a function body was touched; a diff of the text against upstream L8-L99 with the
templates instantiated shows only the changes listed above (the dropped GPT-J branch, the kernel's
name, the scalar parameters as const locals) and this typedef.

The PTX NVRTC makes of the text has the expected shape. The entry is
`_Z16rotary_embeddingPKxPfS1_PKf` (`x` is `long long`; the launcher finds it through
`name_expressions`, so the spelling of the 64-bit type does not matter to it). There is one
`ld.global.nc.u64` (`positions[token_idx]`, a 64-bit load), and for each of the two block-stride
loops two `ld.global.nc.f32` (the `__ldg` of cos and sin), two `ld.global.f32` (`arr[x_index]`,
`arr[y_index]`), `mul.f32`, `mul.f32`, `sub.f32` and a `st.global.f32` for the x half, and
`mul.f32`, `fma.rn.f32` and a `st.global.f32` for the y half. Both helpers are inlined; `inverse`
is false, so no negation is left.

`python benchmarks/production/run.py vllm-rotary`: `refused, front-end, nvrtc:ok`, the same
verdict and message as the baseline (`the name '__restrict__' is reserved`). For the reader this
adds one thing to blocker 3 below: `int64_t` now reaches the text as a top-level `typedef`
(`typedef long long int64_t;`). The scratch probe 2 of the baseline list (drop `__restrict__`,
`__ldg(p)` -> `*(p)`) no longer ends in `unknown type name 'int64_t'`; on a scratch copy of the
new text it ends in `only function definitions may appear at the top level, found TypedefDecl
int64_t`. The reader has to take the typedef before it reaches the later blockers.

The scaffolding comment in `kernel.cu` has no apostrophe and no double quote: the front end's text
screen refuses them anywhere in the file, comments included (`no character literals`, checked on a
scratch copy with an apostrophe in the comment).

## Spec

`spec.py` follows `RotaryEmbedding.forward_static`: `F.embedding(cos_sin_cache, positions)` for `index_select`,
slices for `chunk`, `unflatten` for `view(num_tokens, -1, head_size)`, `o1 = x1*c - x2*s`, `o2 = x2*c + x1*s`,
`cat((o1, o2), -1)`, and returns `(query, key)` as ret0, ret1. Positions are `lm.tensor([3, 1])` (an index
tensor).

Spec gaps:
- Lemma has no `torch.cat`. The spec writes it with a small helper (`cat_halves`) that builds the element
  directly as `core.Select(half == 0, o1, o2)` over a [.., 2, rot_dim/2] tensor, then flattens; this uses
  `lemma.tensor.build` and `lemma.core.Select` rather than a public `lemma.nn.functional` call.
- In-place semantics: Lemma's spec is functional; the kernel's in-place update of query/key is expressed as
  returning new tensors plus `// lemma: update` lines, but Lemma's update form only covers one row replaced at a
  data position (`F.put_row`), not a whole tensor rewritten from its own old value.
- Positions are int64 upstream; Lemma's index tensors carry no dtype width (fine for the spec; the kernel side
  is a blocker, below).

Numerical check: the lifter never reached a candidate, so Lemma's interpreter could not be used on the kernel.
A numpy emulation of the flattened kernel (block-stride loops over 2 blocks x 8 lanes, in-place updates; scratch,
not in the repo) agrees with the traced spec's eager output on 5 random inputs (max abs diff ~3e-7, float32).

## Baseline verdict (before the reader work below; kept for history)

`python benchmarks/production/run.py vllm-rotary -v --timeout 300`:
**refused, 0.2 s, stage front-end**:
`candidate rejected by the front-end: the name '__restrict__' is reserved`.

Further failures found with scratch-only probes (modified copies outside the repo, never this kernel.cu), in order:
1. drop `__restrict__` -> `the name '__ldg' is reserved`
2. `__ldg(p)` -> `*(p)` -> `clang: unknown type name 'int64_t'`
3. `int64_t` -> `int` -> `apply_token_rotary_embedding: unsupported unary operator * on const float*`
   (after `__ldg(p)` became `*(p)`; with `p[x_index]` it goes on)
4. -> `apply_rotary_embedding: unsupported type std::nullptr_t` (`key != nullptr`)
5. drop the test -> `rotary_embedding: unsupported type for inverse` (bool local / parameter)
6. drop `inverse` -> `rotary_embedding: a condition on the thread compares one index with a constant`
   (the key loop `i < nk` with nk = 4 < block 8 splits the lanes inside a device-function call; `split()` refuses
   when `self.calls` is non-empty)
7. helpers inlined by hand -> `rotary_embedding: the launch that stores a row of query reads nothing from it`
   (the update form forbids reading the updated buffer: in-place read-modify-write)
8. made out of place (const query/key, separate ret0/ret1) ->
   `store to ret0: the index q2 * 16 + q5 + q6 * 8 skips or repeats elements` (each output is written by two
   stores, x half and y half, so neither store alone covers the output one-to-one).

## Blockers (whole kernel)

1. `__restrict__` on every pointer parameter: reserved name. Needs: accept and ignore (no-alias hint).
2. `__ldg(cos_ptr + x_index)` (via `VLLM_LDG`): reserved name. Needs: read `__ldg(p)` as `*p`; and `*p` itself
   (unary `*` on a pointer) is not read, only `p[i]`.
3. `int64_t`: `const int64_t* positions` (an int64 index buffer), `int64_t pos = positions[token_idx]`,
   `int64_t` strides/offsets and `token_head`. Not in the prelude; index buffers are `const int*` or narrower.
4. Data-dependent address: `cos_sin_cache + pos * rot_dim` with `pos` loaded from `positions` (a gather by an
   index read from memory, i.e. `F.embedding`). Needs a pointer offset by a loaded index, bounded by the index
   buffer's bound (max_position), for the in-bounds proof.
5. `bool` values: `const bool inverse` parameter of the helpers and the kernel, and `if (inverse) { sin_f = -sin_f; }`
   (a branch on a uniform runtime flag, constant false here).
6. `key != nullptr`: comparison of a pointer with `nullptr` (`std::nullptr_t`). Needs: a non-null buffer
   parameter compares unequal to nullptr (constant-true branch).
7. Device functions with pointer arguments offset by thread-dependent amounts (`query + token_head` passed as `arr`)
   and storing through them (`arr[x_index] = ...` writes the caller's buffer).
8. Block-stride loops whose bound is below the block size (`for (i = threadIdx.x; i < nk; i += blockDim.x)`,
   nk = 4 < 8) inside a called device function: the lane split is refused inside calls.
9. In-place read-modify-write: each thread reads `arr[x_index]`, `arr[y_index]` and writes both back in the same
   launch. Lemma's `// lemma: update` covers only a row stored at a data position by a launch that does not read
   the buffer. Needs: an in-place update form where an output is "the input's memory after the launch", with each
   element read and written only by the same thread (no cross-thread hazards).
10. Two stores define one output: `arr[x_index]` (first half of each head) and `arr[y_index]` (second half),
    each from the same thread. Lemma requires one store per output covering it one-to-one. Needs: several stores
    whose index sets partition the output (x half = rot_offset, y half = embed_dim + rot_offset).
11. Index arithmetic: `token_idx * query_stride + head_idx * head_stride + rope_dim_offset` with
    `head_idx = i / embed_dim`, `rot_offset = i % embed_dim` from a block-stride counter; probably readable once
    the above are, not reached.
12. Claim level: the spec's `select(half == 0, o1, o2)` (the cat) must be matched to the two stores; and
    `x_f * cos_f - y_f * sin_f` vs the spec's `x1*c - x2*s` (the same terms).
Not present in this kernel: warp shuffles, shared memory, atomics, inline PTX, reductions.

## Verdict (after the reader work for this kernel)

`python benchmarks/production/run.py vllm-rotary`: **proved, about 1.4 s, nvrtc:ok**. `kernel.cu` is
unchanged by this work (the `typedef long long int64_t;` above is the port's only scaffolding); `spec.py` is
unchanged. `lemma verify` reads the kernel as: each thread of block t rotates its own (x, y) pair in each head of
query and key, `x' = x * cos - y * sin`, `y' = y * cos + x * sin`, with cos and sin read from row `positions[t]`
of `cos_sin_cache`; the spec's gather, slices and cat are matched to it by Bend.

How each blocker above is read now, and why that is sound (the tests are `tests/test_production_vllm_rotary.py`,
`tests/test_vllm_rotary_reader.py` and `tests/false_negatives/test_position_spellings.py`):

1. `__restrict__` (blockers 1, 7). On the kernel's parameters as before. On the pointer parameters of a
   `__device__` function the word is blanked and each call is checked: every pointer argument is into a
   buffer of the kernel, and no buffer is reached by two pointer parameters when one is `__restrict__` and one
   is not `const` (only a non-const parameter can write). Here `arr` is the only pointer into query or key, and
   `cos_ptr` and `sin_ptr`, both `const`, share the read-only cache. A mutant that passes the written query as
   the cos pointer too is refused for that reason. `__restrict__` on a local or a value is still refused.
2. `__ldg` (blocker 2): already read (a load of memory the launch does not write).
3. `int64_t` (blocker 3): `long long` is an index element type of 8 bytes, `Plan.elements["positions"] == "int64"`;
   loads of it are read as ints and bounded by the spec's index bound (4 rows), so a position that could reach past
   the cache is refused (`a cache row too wide` mutant). The launcher allocates float and int buffers only and
   raises `NotImplementedError` for another element type, so this kernel is proved but not yet run on a GPU by it.
4. Gather by a loaded index (blocker 4): `cos_sin_cache + pos * rot_dim`, read at `positions[t]` times the row.
5. `bool` (5): constant here, folded.
6. `key != nullptr` (6): a kernel buffer is never null, so the test is decided; two pointers compared with each
   other, or a null pointer read through, are refused.
7-8. Lane loop in a called function (8): the thread's position is split into block and lane before the call
   (`inline`), where the split is still a change of variables for the whole thread. `int x_index, y_index;` then
   `x_index = ...;` is a first value, not a read.
9-10. In place, two stores (9, 10): the stores of a call are put right at the end of the phase (`regroup`): the
    variables they take apart are read as digits and the two stores a constant apart are one store with a lane,
    which must still write every element once. The output is the input's memory rewritten (`owned`, `rewrite`) only
    if the one store covers the whole buffer and every load of it in the phase, before the store, is of an
    element the same execution stores: nobody reads what another writes. The mutants that read the next element,
    the first element for every thread, or an element after the store are refused.
11-12. Index arithmetic and the claim (11, 12): the prover shows the spec's `(y % 8) // 4` and `(y % 8) % 4` equal
    to the thread's `(y / 4) % 2` and `y % 4` (facts `rq_ab_a`, `rm_ab_a` of division, stated in the claim only
    where the programs divide), terms of an index added in another order, and select conditions that compare
    equal indices.

### Mutation testing

`python benchmarks/production/mutate.py vllm-rotary`: 98 mutants, 6 rejected by NVRTC, 7 compile to the PTX of
the kernel, 85 ran, 83 killed (74 refused by the front-end, 9 not proved by Bend), 2 survived. Both survivors
change the key loop's head offset `token_idx * key_stride + head_idx * head_stride`, to `- head_idx * head_stride`
and to `head_idx / head_stride`. In the key loop `i < nk = 4` and `embed_dim = 4`, so `head_idx = i / 4` is 0 for
every lane (one kv head): the offset is the same number with every mutant, so they are the same program on this
instantiation, though NVRTC compiles them to other PTX. They are declared equivalent in `mutants.json`. The same
two mutations of the query loop (two heads) are killed.

### Own doubts

- The spec and kernel were checked against each other by Bend; nothing here ran on a GPU (no GPU, and the launcher
  does not yet allocate an int64 buffer).
- The restrict check refuses by buffer name, so a helper that gets two disjoint ranges of one written buffer
  through two restrict pointers is refused, though it would be fine in C++.

### Review follow-up (`[close:vllm-rotary-fix1]`)

The independent review found no false positive, and three classes the reader read only in the spelling this
kernel writes. Each is now read as the class, with variants no benchmark kernel writes
(`tests/test_vllm_rotary_fix1.py`, texts in its tables, all compiled under NVRTC):

1. Docs: the text `lemma rules` prints (`kernels.__doc__`) and the docstrings of `lemma/clang.py` and
   `lemma/kernels.py` now say what the reader does: the in-place update has two forms (a row at a data position,
   which reads nothing from the buffer, and a whole-buffer rewrite whose loads are of elements the same execution
   stores), a buffer's integer type may be any of `signed char` .. `unsigned long long`, helper and kernel
   `__restrict__` and `nullptr` are read, and the comment above `INTEGERS` is true for `long long`.
2. `__restrict__` on a pointer parameter, whatever the pointee: the text stage no longer keys on the spelling
   (`int64_t`, `float`, `int`) or on the return type of the helper; it blanks the word after the `*` of a
   parameter of any `__global__` or `__device__` head and clang says what the parameter is. Accepted: a pointer to
   a type the reader reads (any floating type, any integer type below, a struct); refused with the type named
   (`unsupported type ...; the parameter is __restrict__`): `char*`, `bool*`; and with "'__restrict__' is
   reserved" anywhere else (a local, a value, a reference, a pointer to a pointer, a macro that hides the word).
   The call check is by buffer, so it holds for every pointee.
3. Index buffers of any C integer type: `long`, `unsigned long`, `unsigned int`, `unsigned long long` join `int`, the
   narrow types and `long long`. `long` and `unsigned long` carry the `sizeof(long) == 8` assumption on the plan.
   An unsigned value is read as the natural numbers up to INT_MAX; a difference that may go below zero, the
   minus of one, and a negative integer converted to one are refused, as is a value cut to a narrower type.
   Refused, with the type named: plain `char`, `bool`, and an `int64_t` that comes from `<cuda/std/cstdint>` (the
   reader does not read the header; the port writes `typedef long long int64_t;`).

Test gaps left (not required by the review, not read):

- In-place update and `regroup` apply to stores made inside a call only: the same stores written inline in the
  kernel's own stride loop (`a[r] = ...; a[r + 2] = ...` with the head offset taken apart in the loop) are refused,
  though they compute the same thing as the call.
- Partial in-place updates (`rot_dim < head_size`: a tail that no thread stores) are refused: the rewrite needs one
  store over the whole buffer.
- The restrict check is by buffer name: two restrict pointers into disjoint ranges of one written buffer are
  refused, though it is fine in C++.
