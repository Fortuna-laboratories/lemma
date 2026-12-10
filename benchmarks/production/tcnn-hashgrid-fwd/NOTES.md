# tcnn-hashgrid-fwd

## Provenance

- Kernel: tiny-cuda-nn `include/tiny-cuda-nn/encodings/grid.h` @ 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38,
  lines 48-212 (`tcnn::kernel_grid<T, N_POS_DIMS, N_FEATURES_PER_LEVEL, HASH_TYPE>`).
- Host launcher (same file): `GridEncodingTemplated::forward_impl`, lines 739-814: grid
  `dim3{div_round_up(num_elements, 512), m_n_levels, 1}`, `N_THREADS_HASHGRID = 512` threads, no dynamic shared
  memory, `encoded_positions_soa = output->data()` when the output is SoA (the transpose launch at lines 803-811
  runs only for an AoS output), `forward->dy_dx` only when `prepare_input_gradients`. The constructor (lines
  673-738) builds the offset table; `create_grid_encoding*` (lines 1729-1856) is the dispatch: only
  `HashType::CoherentPrime` is compiled, `n_features_per_level` in {1, 2, 4, 8} (default 2), input dims {2, 3, 4},
  defaults `log2_hashmap_size = 19`, `n_levels = 16`, `base_resolution = 16`, `per_level_scale = 2` (Hash),
  `interpolation = Linear`. `preferred_output_layout()` is SoA (line 1070).
- Helpers inlined from the same commit:
  - `include/tiny-cuda-nn/common.h`: lines 52-54 (`TCNN_PRAGMA_UNROLL`, expanded at every use), 69-70
    (`TCNN_HOST_DEVICE`), 97-102 (`PARAMS_ALIGNED`), 146-164 (`GridType`, `HashType`, `InterpolationType`),
    287-299 + 312-316 + 370-372 (`MatrixView`, subset).
  - `include/tiny-cuda-nn/encodings/multi_level_interface.h` lines 84-88 (`MAX_N_LEVELS`, `ParamsOffsetTable`).
  - `include/tiny-cuda-nn/vec.h`: lines 40-45 (`conjunction`, `enable_if_size_and_type_match_t`), 47-115
    (`TVEC_BODY`, expanded), 117-124 (`tvec`), 133-155 (`tvec<T, 2, A>`, `tvec<T, 3, A>`), 209 (`fma(float,
    float, float)`), 223-232 + 254 (`CWISE_OP` for `fma(T a, const TVEC& b, const TVEC& c)`, expanded for
    float/2/8), 495-496 + 503 + 507 (`vec`, `uvec` alias templates from `DEF_NON_TEMPLATED_VECTOR_TYPES`).
  - `include/tiny-cuda-nn/common_device.h`: lines 767-779 (`lcg_hash`), 787-791 (`coherent_prime_hash`),
    826-838 (`grid_hash`), 847-884 (`grid_index`), 886-895 (`grid_scale`, `grid_resolution`), 976-994
    (`smoothstep`, `smoothstep_derivative`, `identity_fun`, `identity_derivative`, with the unused
    `smoothstep_2nd_derivative` between them), 1016-1029 (`pos_fract`, 7-argument overload).
- Reference semantics for spec.py: the Instant-NGP paper (Mueller et al. 2022, Sec. 3 and Appendix A: the +0.5
  offset), tiny-cuda-nn's GridEncoding documentation (DOCUMENTATION.md) and the encoding constructor
  (resolution/offset table). A numpy transliteration of the kernel (uint32 hash, float32 floor) was used only to
  check the spec numerically.
- License: BSD-3-Clause (file headers).
- Raw upstream copies: scratch only (`upstream/tcnn-hashgrid-fwd/`), never in the repo.

## Instantiation

`T = float` (GridEncodingTemplated is instantiated for float and for network_precision_t = __half; fp32 chosen per
the rules), `N_POS_DIMS = 3`, `N_FEATURES_PER_LEVEL = 2` (default), `HASH_TYPE = HashType::CoherentPrime` (the only
compiled hash), `PARAMS_ALIGNED = true` (TCNN_PARAMS_UNALIGNED undefined). Runtime configuration: `interpolation =
Linear` (default), grid type `Hash` (default for otype Grid/HashGrid), `n_levels = 2`, `base_resolution = 2`,
`per_level_scale = 2` (`log2_per_level_scale = std::log2(2.0f) = 1`), `log2_hashmap_size = 4`, `max_level = 1000.f`
(the default of `MultiLevelEncoding::m_max_level`), `max_level_gpu = nullptr` (default), forward without input
gradients (`prepare_input_gradients = false`, so `dy_dx = forward->dy_dx.data() = nullptr`), SoA output (the
encoding's preferred layout, so `encoded_positions_soa = output->data()` and no transpose launch), input positions a
column-major (default) `3 x N` GPUMatrix, so `input.view() = {data, 1, 3}` and `positions_in(dim, i) =
positions[dim + 3 * i]`.

Offset table from the constructor: level 0 `scale = 2^0 * 2 - 1 = 1`, `resolution = 2`, `params = min(next_multiple(8,
8), 16) = 8`; level 1 `scale = 3`, `resolution = 4`, `params = min(64, 16) = 16`; so `{0, 8, 24}`, size 3, 48 floats
of parameters. In the kernel, level 0 is dense (`hashmap_size = 8`, not `< stride = 8`, index `x + 2y + 4z mod 8`) and
level 1 is hashed (`hashmap_size = 16 < stride = 64`): both `grid_index` paths run.

## Shapes

N = 4 points (`num_elements`), positions [4, 3] in [0, 1)^3, grid [24, 2], output ret = encoded_positions [4, 4]
(feature-major: row `level * 2 + f`). Upstream launch grid `dim3{1, 2, 1}`, block 512: threads 4..511 take the
`i >= num_elements` exit; the two y-blocks are the two levels, one dense and one hashed. Smallest configuration that
has both a dense and a hashed level; N has no alignment precondition.

## Changes made while flattening (check against upstream)

1. Template instantiated `<T = float, N_POS_DIMS = 3, N_FEATURES_PER_LEVEL = 2, HASH_TYPE = CoherentPrime>`;
   `template<...>` header dropped; namespace `tcnn` dropped.
   - Every `N_POS_DIMS` -> `3` (`float pos[3]`, `pos_derivative[3]`, `uvec<3>`, `(1 << 3)`, `(1 << (3-1))`,
     `non_grad_dim < 3-1`, `vec<3>`, every `dim < 3` / `grad_dim < 3` bound).
   - Every `N_FEATURES_PER_LEVEL` -> `2` (`/ 2` in both max_level lines, `level * 2 + f` in every store,
     `offset_table.data[level] * 2`, `grid_index(...) * 2`, `f < 2`, `feature < 2`, `grads[2]`).
   - `T` -> `float`: `(T)0.0f` -> `(float)0.0f`, `(T)weight` -> `(float)weight`,
     `tvec<T, N_FEATURES_PER_LEVEL, PARAMS_ALIGNED ? sizeof(T) * N_FEATURES_PER_LEVEL : sizeof(T)>` ->
     `tvec<float, 2, PARAMS_ALIGNED ? sizeof(float) * 2 : sizeof(float)>` (twice).
   - `grid_index<N_POS_DIMS, HASH_TYPE>(...)` -> `grid_index(...)` (the helper instantiated, below).
2. Helpers (see Provenance for the lines), copied verbatim except:
   - `lcg_hash`, `coherent_prime_hash`, `grid_hash`, `grid_index` instantiated (`N_DIMS = 3`, `N_PRIMES = 7`,
     `HASH_TYPE = CoherentPrime`): template headers dropped, `N_DIMS` -> `3`, explicit template arguments at their
     calls dropped. `grid_hash`: the `std::enable_if<...>::type` return type resolved to `uint32_t`; the switch on
     the template constant kept as `switch (HashType::CoherentPrime)` with only its taken case (the Prime,
     ReversedPrime, Rng cases dropped as dead for this instantiation).
   - `static_assert`s removed (rule 5, asserts): in `lcg_hash`, in `grid_index`, and the two in `TVEC_BODY`'s
     `slice()` members (each of the three expansions).
   - `TVEC_BODY` (a multi-line macro) expanded in place in the three `tvec` structs, its `\` line continuations
     removed; `#undef TVEC_BODY` dropped. `CWISE_OP(fma, ...)` (a function-like macro) expanded for the one overload
     the kernel calls, instantiated for `T = float, N = 2, A = 8`. `DEF_NON_TEMPLATED_VECTOR_TYPES(vec, float)` and
     `(uvec, unsigned int)` expanded to their first line only (the alias templates used).
   - `TCNN_PRAGMA_UNROLL` (`_Pragma("unroll")` on device) expanded at every use and written `#pragma unroll`.
   - `PARAMS_ALIGNED`: the `#if defined(TCNN_PARAMS_UNALIGNED)` resolved to its `#else` branch.
   - `tvec` partial specializations `tvec<T, 1, A>` (vec.h 126-131) and `tvec<T, 4, A>` (vec.h 157-172) NOT copied:
     only the primary template and the `N = 2` / `N = 3` specializations are present. Consequence: every `tvec<T, 4>`
     named inside the expanded `TVEC_BODY` (the return types of `xyzw()` / `rgba()`) and any `tvec<T, 1>` refer to the
     primary template instead of upstream's specialization. These members are never called by the kernel and a
     reference return type needs no complete type, so nothing reachable changes; the omission is listed so a
     reviewer can check it (found in review).
   - `MatrixView`: only constructors, `signed_index_t`/`unsigned_index_t`, both `operator()` and the data members
     copied; `advance*`, `row`, `col`, `set_row`, `set_col`, `operator bool` (unused) omitted.
   - `pos_fract` kept a template (its parameters are the functor types; the kernel calls it with
     identity_fun/identity_derivative and with smoothstep/smoothstep_derivative).
   - Comment-only edits, forced by the reader's text screen (no quote characters anywhere, comments included):
     `"Instant Neural Graphics Primitives"` -> without the quotes (pos_fract), `didn't` -> `did not` (pos_fract),
     `there's` -> `there is` (kernel, Nearest branch).
   - Minimal declarations, not upstream: `#include <cstddef>`, `<cstdint>`, `<type_traits>`;
     `#define __host__ __attribute__((host))`; `#define __restrict__ __restrict`; `exp2f`, `ceilf`, `floorf`.
3. Parameters: the scalar runtime parameters removed from the list and declared at the top of the body with the same
   names and the values of this configuration: `num_elements = 4`, `num_grid_features = 4`, `offset_table =
   {{0, 8, 24}, 3}` (the by-value struct), `base_resolution = 2`, `log2_per_level_scale = 1.0f`, `max_level = 1000.f`
   (not const: the kernel assigns it, as upstream's non-const parameter), `interpolation_type =
   InterpolationType::Linear`, `grid_type = GridType::Hash`. The absent pointers are declared the same way, as
   `nullptr` locals, so every branch on them stays verbatim: `const float* __restrict__ max_level_gpu = nullptr;`,
   `float* __restrict__ dy_dx = nullptr;` (precedent: `masks` in gsplat-raster-fwd).
   `MatrixView<const float> positions_in` (a by-value struct parameter) -> parameter `const float* __restrict__
   positions` plus the local `MatrixView<const float> positions_in = {positions, 1u, 3u};` (the view
   `input.view()` gives a CM 3 x N matrix), so `positions_in(dim, i)` stays verbatim. This is a parameter type change
   beyond rule 3, needed because a Lemma parameter must be a buffer pointer.
   Alpha-renaming: `encoded_positions` -> `ret` (the spec's output; 5 uses). `grid` keeps its name.
4. Lemma lines: `shape positions 4 3`, `shape grid 24 2`, `shape ret 4 4`, `launch kernel_grid grid 1 block 512`.
   The launch grammar has no y extent: upstream's grid is `{1, 2, 1}` and the kernel's level is `blockIdx.y`, so
   the launch line states only the x extent. Recorded as a blocker; the line must become a 2-D launch once the
   grammar has one.
5. Nothing else removed: the Nearest/Smoothstep branches, the max_level masking, and all `dy_dx` code are kept
   (reachable in the text through runtime conditions on the constant locals).

## Spec (spec.py) and spec gaps

ret[l * 2 + f, n] = sum over the 8 corners of the cell floor(scale_l * x_n + 0.5) of the N-linear weight times
grid[offset_l + index_l(corner), f], index_l the dense row-major index mod T_l (level 0) or the CoherentPrime hash
`x * 1 ^ y * 2654435761 ^ z * 805459861` (uint32) mod T_l (level 1). Lemma lacks:

- floor of a real and a real-valued index (no real -> index conversion). Worked around by enumerating every cell the
  input can fall in (b_d in 0..floor(scale + 0.5) for x_d in [0, 1]) with the indicator
  [floor(p) == b] = [p >= b] * (1 - [p >= b + 1]), [p >= k] = 1 - step(k - p).
- uint32 wrap-around multiplication, xor and mod on data-derived integers (the hash). Worked around by computing
  index(b + c) in Python at trace time for every enumerated cell and corner (constant rows of `grid`).
- input-domain preconditions: the spec equals the kernel only for coordinates in [0, 1] (tcnn's documented input
  range); outside it the kernel hashes whatever cell it computes (negative floors wrap through `(uint32_t)(int)`)
  and the spec gives 0. Lemma cannot state "x in [0, 1]", so even a perfect reader/prover would have to refuse
  (correctly, over all reals) or be given the precondition.
- the `level >= max_level + 1e-3f` masking is not modelled (never fires with max_level = 1000; Lemma has no
  float comparison producing a branch on a non-input constant anyway, it would fold).

Numerical check: spec (Lemma interpreter) vs a numpy transliteration of kernel_grid (float32 positions, uint32 hash
with wrap, `floorf`), 20 random draws of positions in [0, 1)^3 and grid in [-1, 1), plus boundary points 0, 1/3, 2/3
and 1.0: max abs difference 9.3e-8 (float32 rounding).

## Baseline verdict

`python benchmarks/production/run.py tcnn-hashgrid-fwd -v --timeout 300`: **refused, 0.4 s, stage front-end**:
(re-run after the review fix: same result, refused, 0.4 s, front-end, same message)
`candidate rejected by the front-end: the only preprocessor directive is an object-like `#define NAME value``
(the `#include <cstddef>` line). Earlier screen refusals, each of upstream text, were removed only by allowed
flattening (macro expansion of `TVEC_BODY` for `no backslashes (line continuations)`, of `TCNN_PRAGMA_UNROLL` and
removal of static_asserts for `no string literals`) or comment-only edits (`no character literals`).

Probing a scratch copy (not the benchmark file) past that: with the includes replaced by typedefs the next refusal
is ``#define __host__` redefines a reserved name``, then `the name '__restrict__' is reserved` (the `__restrict__`
locals), then, with a stub `std`, `only function definitions may appear at the top level, found TypedefDecl` (so
every struct, template, enum and constexpr global below would be refused next).

## Blockers (whole kernel, not only the first failure)

1. Front end: system `#include`s (`cstdint`, `cstddef`, `type_traits`; uint32_t/size_t/std:: traits).
2. Front end: `__host__` (every `TCNN_HOST_DEVICE` helper) and `__restrict__` on locals are not in the prelude.
3. Front end: top-level declarations other than functions: the `tvec` class template and its partial
   specializations (unions, constructors, member templates), `MatrixView` (template struct, operator()), alias
   templates `vec`/`uvec`, `ParamsOffsetTable`, `enum class` GridType/HashType/InterpolationType,
   `static constexpr` globals (`PARAMS_ALIGNED`, `MAX_N_LEVELS`), `conjunction`/`enable_if_size_and_type_match_t`.
4. Struct values in the kernel: `uvec<3> pos_grid`, `pos_grid_local`, `tvec<float, 2, 8> result = {}`,
   `vec<3> grads[2] = {0.0f}`, member operator[] implemented as `((T*)this)[idx]`, struct copies and returns.
5. Lambda `grid_val` (`[&]` capture of grid, hashmap_size, resolution, grid_type) returning a struct.
6. Vector load by pointer reinterpretation: `*(tvec<float, 2, 8>*)&grid[index]` (an 8-byte-aligned 2-float load);
   Lemma reads only `float4` from `const float*`.
7. Pointer arithmetic on a parameter: `grid += offset_table.data[level] * 2;` with the offset read from a local
   struct array indexed by `blockIdx.y`.
8. 2-D grid: `level = blockIdx.y`; the `// lemma: launch` grammar has a 1-D grid.
9. Data-dependent addresses: the grid row is `offset + grid_index(...)` of `floor(scale * position + 0.5)`; the load
   bound must come from `% hashmap_size` (index < 8 or 16) plus the level offset.
10. Integer semantics: uint32 multiplication that wraps (`pos_grid[i] * primes[i]`, 2654435761 * coordinate),
    `^=` (xor), `idx & (1<<dim)` bit tests and `<<`, `index % hashmap_size` on a data-derived value, hex constants
    up to 0xFFFFFFFF, `stride = 0xFFFFFFFF`, `hashmap_size < stride` comparison on data; the reader's integers are
    naturals with no overflow.
11. Float -> integer conversion and rounding: `floorf`, `(uint32_t)(int)tmp`, `ceilf` and `(uint32_t)ceilf(scale)`
    in `grid_resolution`, `exp2f` in `grid_scale`, `(float)tmp`; uint -> float conversion of `level` in
    `level >= max_level + 1e-3f` and `level * log2_per_level_scale`.
12. Control flow on non-thread data: `if (max_level_gpu)`, `if (ret)`, `if (dy_dx)` (pointer truthiness on nullptr
    locals and on the output), the float comparison `level >= max_level + 1e-3f` with early `return`, runtime enum
    branches `interpolation_type == ...`, `grid_type == GridType::Hash && ...`, `grid_resolution <= MAX_BASES[3]`,
    and the `switch` in grid_hash.
13. Out-parameters through pointers and function arguments: `pos_fract(..., &pos[dim], &pos_derivative[dim],
    &pos_grid[dim], scale, identity_fun, identity_derivative)` (a function template taking functions by value,
    writing a thread's local arrays and a struct member through pointers).
14. Loops whose body branches on bits of the counter: the 8-corner loop `if ((idx & (1<<dim)) == 0)` choosing
    weight factor and corner, and the gradient loops with `non_grad_dim >= grad_dim ? (non_grad_dim+1) :
    non_grad_dim`; a struct accumulator `result = fma(weight, grid_val(...), result)` carried through it.
15. Dead but present `dy_dx` code: `((vec<3>*)dy_dx)[...] = {0.0f}` / `= grads[f]` (casts of float* to struct
    pointers, struct stores), `grads[feature][grad_dim] +=`.
16. Spec gap (Lemma cannot express the op): floor / real-to-index, xor and wrap-around hashing, mod on data-derived
    indices, input-domain precondition x in [0, 1] (see above).
17. Prover/claim: even with the reading done, the proof must show that the kernel's hashed index of the floor
    cell equals the spec's enumerated constant index on each cell, i.e. a case split over data-dependent floor
    values with integer (xor/wrap) evaluation per case, under the domain precondition.

Blockers added after the adversarial review (each confirmed against kernel.cu):

18. `constexpr` local arrays indexed by a loop counter or constant: `MAX_BASES[3]` in `grid_index`, and
    `factors[7]` in `coherent_prime_hash` passed into the array-typed parameter `const uint32_t primes[7]` of
    `lcg_hash` (array-to-pointer decay across a call), then read as `primes[i]` in the loop.
19. C++ class features beyond plain structs: `alignas(ALIGNMENT)` on `tvec`, anonymous unions (`x/r`, `y/g`, `z/b`)
    aliased through `((T*)this)[idx]`, defaulted constructors and value-initialization `result = {}`, member
    functions/operators taking and returning references, a variadic constructor gated by SFINAE
    (`enable_if_size_and_type_match_t`).
20. `MatrixView::operator()` overload resolution between the signed and unsigned overloads, default argument
    `j = 0`, casts to `std::ptrdiff_t` / `size_t` (64-bit index arithmetic), all through a by-value struct holding
    a pointer.
21. `fmaf` as the accumulation primitive inside the expanded CWISE `fma` (`result[i] = fma(a, b[i], c[i])` ->
    `fmaf`), and `fma` overloaded scalar/vector, resolved by C++ overload rules; also `fmaf(scale, input, 0.5f)` in
    `pos_fract`.
22. Function templates taking function names as by-value functor arguments: `pos_fract<F, FPRIME>` called with
    `identity_fun`/`identity_derivative` and `smoothstep`/`smoothstep_derivative` (function pointers / template
    argument deduction).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/tcnn-hashgrid-fwd/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(32): catastrophic error: cannot open source file "cstddef"`. Scaffolding changes, nothing else:

- `#include <cstddef>`, `<cstdint>`, `<type_traits>` removed (host headers). Added `typedef unsigned int uint32_t;`
  (`size_t` is NVRTC's own), `#include <cuda/std/cstddef>`, `#include <cuda/std/type_traits>` and
  `namespace std { using namespace ::cuda::std; }`, so `std::ptrdiff_t`, `std::true_type`, `std::conditional_t`,
  `std::enable_if_t`, `std::is_same`, `std::make_signed_t`, `std::make_unsigned_t`, `std::remove_const_t` are
  libcudacxx's (the `MatrixView` and `tvec` templates use them verbatim).
- The port's declarations of builtins deleted: the `#define __host__ __attribute__((host))` and `#define __restrict__
  __restrict` macros and `exp2f(float)`, `ceilf(float)`, `floorf(float)`; NVRTC provides all of them.
