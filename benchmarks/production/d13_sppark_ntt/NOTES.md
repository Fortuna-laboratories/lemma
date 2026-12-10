# d13_sppark_ntt: sppark Cooley-Tukey NTT, narrow fields (`_CT_NTT`, ct_mixed_radix_narrow.cu)

## Provenance

All files at supranational/sppark @ `08033103c14ff3c742e710b9463dde42acc0f058` (Apache-2.0).
Raw copies: `/tmp/claude-0/s/887521186631/scratchpad/upstream/d13_sppark_ntt/`.

- Kernel: `ntt/kernels/ct_mixed_radix_narrow.cu` lines 5-187 (`_CT_NTT`). Host launcher in the same
  file, lines 189-239 (`CT_launcher::step`).
- `ntt/kernels.cu` lines 288-294: `ct_mixed_radix_narrow.cu` is included only under
  `FEATURE_BABY_BEAR || FEATURE_GOLDILOCKS` (the 256-bit fields use `ct_mixed_radix_wide.cu`).
  This matches `ntt/parameters.cuh`: `plus_one_twiddles`, which the kernel takes, exists only for
  those two fields.
- `ntt/ntt.cuh`: `noop()` (lines 15-22; for `__NVCC__` it is an empty macro), `NTT::CT_NTT`
  (100-128: for `lg_domain_size <= 10`, a single `step(lg_domain_size)`), `NTT_internal` (161-210:
  order RN -> CT, no bit reversal; forward/standard -> no LDE_powers), `NTT::Base` (213-240).
- `ntt/parameters.cuh`: `MAX_LG_DOMAIN_SIZE` (11-18), `index_t` (21-25), `LG_WINDOW_SIZE`,
  `WINDOW_SIZE`, `WINDOW_NUM` (27-49), `bit_rev` (75-83), `get_intermediate_roots` (123-143),
  `generate_inner_twiddles` (162-168: `inner_twiddles[i] = roots[10]^bitrev9(i)`),
  `generate_plus_one_twiddles`, `NTTParameters` (table sizes).
- `ff/mont32_t.cuh` lines 12-17 (`inline` / `asm` macros), 19-425 (`mont32_t`).
- `ff/baby_bear.hpp` lines 17, 19 (`bb31_base`), 21-68 (`bb31_t`), 668 (`#undef inline`),
  686 (`typedef bb31_t fr_t`).
- `ntt/parameters/baby_bear.h`: `domain_size_inverse[7] = fr_t(0x02000000u)`; roots of unity
  (used only for the numerical check).

## Instantiation and shapes

- Field: `FEATURE_BABY_BEAR`, `fr_t = bb31_t = mont32_t<31, 0x78000001, 0x77ffffff, 0x45dddde3,
  0x0ffffffe>` (p = 15 * 2^27 + 1, one 32-bit word in Montgomery form). Chosen over Goldilocks
  because it is the smaller struct (one limb, no 64-bit carry chains); both dispatch this file.
  `MAX_LG_DOMAIN_SIZE = 27` (Baby Bear default), so `index_t = unsigned int`, `LG_WINDOW_SIZE = 6`,
  `WINDOW_SIZE = 64`, `WINDOW_NUM = 5`. nvcc >= 11 device build (`__NVCC__`, `__CUDACC__`,
  `__GNUC__` defined, not `__HIPCC__`).
- Call: `NTT::Base(gpu, inout, lg_domain_size = 7, InputOutputOrder::RN, Direction::forward,
  Type::standard)` -> `CT_NTT` -> `CT_launcher::step(7)`:
  stage 0, iterations 7, radix 7, num_threads 64, block_size 64, num_blocks 1,
  `Z_COUNT = 256/8/4 = 8`, `num_blocks < Z_COUNT` -> `_CT_NTT<1>` (z_count 1, coalesced false)
  `<<<1, 64, sizeof(fr_t) << 6 = 256 bytes>>>`.
- Why lg_domain_size = 7: the smallest size whose single launch populates both butterfly phases:
  stages s = 1..5 exchange through `shfl_bfly` (`__shfl_xor_sync`) within a warp and stage s = 6
  exchanges through the dynamic shared memory between the two warps of the 64-thread block. For
  any lg_domain_size <= 10 upstream uses exactly one block, so one block is the real structure.
  The multi-launch configurations (lg >= 11: stage != 0, partial/plus-one twiddles, z_count = 8,
  coalesced loads for lg >= 12) need >= 2048 elements and two or more launches; not chosen.
- Buffers: `x` = d_inout [128] (in place), `inner_twiddles` [512], `partial_twiddles` [5, 64],
  `plus_one_twiddles` [12, 1024] (the last two are only read on paths that do not run here).

## Spec

From the definition of the NTT over F_p: with a = coefficients, omega a primitive 128-th root of
unity, `ret[k] = sum_j a[j] omega^(jk)`, input in bit-reversed order (`a[j] = x[bitrev7(j)]`), output
natural order. sppark never passes omega; it passes `inner_twiddles[i] = root10^bitrev9(i)`, so
omega = inner_twiddles[32] and `omega^m = +/- inner_twiddles[bitrev6(m % 64)]` (minus when
m >= 64, since omega^64 = -1), m = (j * k) % 128. The spec reads omega^m from the table exactly so.
Bit reversal is written with `//` and `%` index arithmetic (expressible in Lemma).

Checks (scratch `/tmp/claude-0/s/887521186631/scratchpad/d13/`):
- `sim.py`: a modular (F_p) simulation of the flattened kernel (per-thread registers, the 5
  shuffle stages and the shared-memory stage, the bit-rotated stores), with the real Baby Bear
  `forward_roots_of_unity[10]` table, equals both the textbook DFT `sum_j a[j] omega^(jk) mod p`
  and the table form used in the spec, on random inputs: `dft match True`, `table match True`.
- `check_spec.py`: the traced Lemma spec evaluated over reals equals a plain-Python evaluation of
  the same table formula (max abs error 1e-5 at float32), so the index encoding is right.
- `parse.py`: the flattened kernel.cu parses with libclang (Lemma's clang arguments, plus a
  scratch-only shim declaring `__host__`, `__launch_bounds__`, `__brev`, `__brevll`,
  `__shfl_xor_sync`, `min`, `uint32_t`, `size_t`) once the PTX predicate names `%brw`, `%sel_a`,
  `%p` are escaped as `%%` in that scratch copy; clang rejects them unescaped ("invalid % escape in
  inline assembly string") where nvcc accepts them. kernel.cu keeps them as upstream wrote them.

Spec gaps:
- Lemma's values are reals; the kernel computes in F_p. Over the reals the spec (a linear map
  with table entries as coefficients) and the kernel (a radix-2 butterfly network whose twiddle
  products `inner[a] * inner[b] * ...` equal single table entries only in F_p) are different
  polynomials. Lemma would need a finite-field (Z/pZ) value type, or the twiddle-table invariant
  plus omega^128 = 1, omega^64 = -1 as hypotheses.
- Montgomery representation: stored words are `a * 2^32 mod p`; `mul` is the Montgomery product.
  The F_p semantics of the uint32 ops (mul.lo/mul.hi/mad carry chains, conditional subtraction of
  MOD) is not expressible.
- In place: d_inout is both the input and the output (all 128 elements permuted and transformed).

## Flattening changes (check against upstream)

1. Template instantiation `_CT_NTT<1, false, bb31_t>`: dropped the `template<...>` header;
   `z_count` became `const int z_count = 1;` at the top of the body (uses verbatim); `coalesced =
   false` resolved: `if (coalesced) {...} else {...}` at lines 37-50 and 173-186 replaced by the
   `else` block (kept in braces), the `coalesced_load` / `transpose` / `coalesced_store` branches
   dropped; `if (z_count > 1) {...}` (lines 65-80) dropped (false for z_count = 1).
2. `#if (__CUDACC_VER_MAJOR__-0) >= 11 || defined(__clang__)` (lines 14, 18) resolved true: the
   three `__builtin_assume` lines kept, the directives removed.
3. Parameters renamed: `d_inout` -> `x`, `d_partial_twiddles` -> `partial_twiddles`,
   `d_plus_one_twiddles` -> `plus_one_twiddles`, `d_inner_twiddles` -> `inner_twiddles` (every use
   renamed accordingly). `WINDOW_SIZE` kept as the macro in the parameter type.
4. Scalar parameters removed and declared as const locals, same names, values passed by
   CT_launcher: `const unsigned int lg_domain_size = 7; const unsigned int stage = 0; const
   unsigned int iterations = 7; const bool is_intt = false; const fr_t d_domain_size_inverse =
   fr_t(0x02000000u);` (`domain_size_inverse[7]`, ntt/parameters/baby_bear.h). The runtime-dead
   branches `if (stage != 0) {...}` and `if (is_intt && ...) {...}` are KEPT verbatim (rule 5 would
   allow dropping them; kept to stay close to upstream).
5. Inlined macros, verbatim, resolved for this configuration: `noop()` (empty, `__NVCC__`),
   `MAX_LG_DOMAIN_SIZE 27`, `index_t`, `LG_WINDOW_SIZE`, `WINDOW_SIZE`, `WINDOW_NUM`, and the
   `inline` / `asm` macros of mont32_t.cuh (`__GNUC__` branch: `asm __asm__ __volatile__`) with
   their `#undef`s at the same places as upstream (inside the class, and baby_bear.hpp line 668).
6. `mont32_t` instantiated as a non-template class named `mont32_t` whose template parameters are
   `static const` members (`N = 31, MOD = 0x78000001, M0 = 0x77ffffff, RR = 0x45dddde3,
   ONE = 0x0ffffffe`), so member bodies are verbatim (the `if (N == 32)` tests are kept as written).
   Only the members this kernel uses are copied: `val`, default and `uint32_t` constructors,
   `operator+=`, `operator+`, `operator-=`, `operator-`, `csel`, `final_sub`, `mul`, `operator*`,
   `operator*=`, `shfl_bfly`. Not copied (unused): `degree`, `bit_length`, `operator[]`, unary
   `operator*`, `len`, `mont32_t(const uint32_t*)`, `mont32_t(int)`, conversions/`store`/
   `operator=(uint32_t)`, shifts, `cneg`, unary `-`, `one`/`is_one`/`is_zero`/`zero`, `czero`,
   `mul_by_1`, the power operators, `sqr`, `to`/`from`, `dot_product`s, reciprocal/division,
   `sqr_n`/`sqr_n_mul`, `==`/`!=`, `operator<<(ostream)`. The `mem_t` alias was dropped from
   mont32_t (unused).
7. `bb31_base` = the instantiated `mont32_t`; `bb31_t` with its `mem_t` alias and three of its
   constructors (default, from `bb31_base`, from `uint32_t`); `reciprocal`, `/`, `/=`,
   `heptaroot` and the `const uint32_t*` / `int` constructors not copied (unused).
   `typedef bb31_t fr_t;` as in baby_bear.hpp.
8. `bit_rev<T>` instantiated for `T = unsigned int` (both calls pass `unsigned int`), body verbatim.
   `get_intermediate_roots<fr_t>` instantiated, body verbatim (only called on the dead stage != 0
   path).
9. Added `// lemma:` lines: shapes, `update ret x`, `launch _CT_NTT grid 1 block 64`. The 256 bytes
   of dynamic shared memory cannot be stated (no grammar for it); recorded as a blocker.
10. Removed host code: `CT_launcher` (it is the source of the launch configuration above).
11. `#include <cstddef>` / `<cstdint>` kept at the top (mont32_t.cuh lines 8-9).

Nothing else changed: arithmetic, loops (`#pragma unroll` / `#pragma unroll 1` kept), indexing,
`__syncthreads`, the shuffles, the PTX asm, the volatile prefetch and `noop()` calls are as upstream.

## Baseline verdict

`python benchmarks/production/run.py d13_sppark_ntt -v --timeout 300`:
**refused**, stage **front-end**, 0.2 s. First failure:
`candidate rejected by the front-end: no string literals` (the inline PTX `asm("...")` strings in
mont32_t).

## Blockers (whole kernel, not just the first)

1. Inline PTX (`asm`) for every field operation: `operator-=` (setp/sub/@pred add), `csel`
   (setp/selp), `final_sub` (setp/@pred sub), `mul` (mul.lo/mul.hi/mad.lo.cc/madc.hi.cc carry chain).
   The screen refuses string literals and the name `asm`; beyond that, clang itself refuses the
   PTX predicate names `%brw`, `%sel_a`, `%p` in extended asm ("invalid % escape"), which nvcc
   accepts. Lemma would need a PTX-asm semantics for these instructions (and an nvcc-compatible
   asm-string parse).
2. Preprocessor beyond `#define NAME value`: function-like `#define noop()`, `#define inline ...`
   and `#define asm ...` (keyword redefinition), `#undef`, `#include <cstddef>`.
3. C++ classes: a class with private/protected data, member functions, static member functions,
   operator overloading (`+ - * += -= *=`), friend functions, inheritance (`bb31_t : bb31_base`),
   constexpr constructors, `using` aliases, references (`fr_t&` out-parameters of
   `get_intermediate_roots`), `auto`, `volatile`, `decltype`, `reinterpret_cast`,
   `__host__`, `__launch_bounds__`, `__builtin_assume`.
4. Integer / bitwise semantics: the value type is a uint32 Montgomery word; the index math uses
   `& | ~ ^ << >>`, `__brev`/`__brevll` bit reversal, 7-bit rotations of the store index. Lemma's
   index language has `+ * // %` only, and its values are reals.
5. Finite-field semantics (spec gap / claim layer): equality holds only in F_p with
   p = 0x78000001, under the twiddle-table invariant; over reals the kernel and any DFT spec differ.
6. Warp shuffle: `t.shfl_bfly(laneMask)` = `__shfl_xor_sync(0xFFFFFFFF, val, laneMask)`, a
   butterfly exchange for stages 1-5, selected in and out with `csel` on a lane-bit predicate.
7. Dynamic shared memory: `extern __shared__ fr_t shared_exchange[]` (256 bytes from the launch),
   reinterpreted as `fr_t (*)[z_count]`, read at `threadIdx.x ^ laneMask` between two
   `__syncthreads()` (stage 6). The launch grammar cannot state dynamic shared memory.
8. In-place transform: d_inout is read (all 128 elements) and every element overwritten, at
   bit-permuted positions. `// lemma: update` only covers a launch that stores one row and reads
   nothing of the buffer.
9. Loops carrying register state across iterations: `for (s = 1; s < min(iterations, 6u); s++)`
   and `for (s = 6; s < iterations; s++)` (`#pragma unroll 1`) carry `r[2][1]` (field elements),
   with per-iteration selects `csel(..., pos)` where `pos` is a bit of the bit-reversed lane.
10. `while (off-- && (idxo & mask))` in `get_intermediate_roots` (only on the dead stage != 0
    path; needs folding `stage = 0` first) and reads of `partial_twiddles`, a buffer no launch
    writes and the spec does not name.
11. `volatile auto prefetch = inner_twiddles[threadIdx.x]; (void)prefetch;` - a read with no
    effect on the result.

## NVRTC

`nvrtc_check.py` rejected the file as written (`cannot open source file "cstddef"`); it is now accepted (c++14,
sm_90). Scaffolding only; no statement of `_CT_NTT` or of the inlined `mont32_t` / `bb31_t` members was edited.

- `#include <cstddef>` / `<cstdint>` removed (NVRTC has no host headers): `typedef unsigned int uint32_t;`
  (the only fixed-width integer the file names; `size_t` is built in).
- Next error: `identifier "__asm__" is undefined` at the `asm(...)` statements of `mont32_t`. The upstream
  `# define asm __asm__ __volatile__` (ff/mont32_t.cuh lines 12-17, the `__GNUC__` branch, kept as is) expands
  to the GCC keyword spellings, which NVRTC does not know. Fix: `#define __asm__ asm` and
  `#define __volatile__ volatile` ahead of it; every asm statement stays byte-identical to upstream.
  Flag for review: a keyword alias, not a statement change.
