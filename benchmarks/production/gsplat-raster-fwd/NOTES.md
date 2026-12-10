# gsplat-raster-fwd

## Provenance

- Kernel: gsplat `gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu` @ 512d366b67073d77ca099ede742683c165dfc23b,
  lines 41-299 (`gsplat::rasterize_to_pixels_3dgs_fwd_kernel<CDIM, TILE_SIZE, CTA_SIZE>`).
- Host launcher (same file): `launch_rasterize_to_pixels_3dgs_fwd_kernel`, lines 301-418 (single device,
  `block_offset = 0`, grid `{I * grid_h * grid_w, 1, 1}`, threads `{CTA_SIZE, 1, 1}`, dynamic shared memory
  `CTA_SIZE * (sizeof(int32_t) + 2 * sizeof(vec3))`, `tile_size == 16 -> <16, 256>`, `tile_size == 4 -> <4, 16>`,
  CDIM dispatched over `GSPLAT_NUM_CHANNELS` from `csrc/Config.h` line 72, which contains 3). The multi-device
  variant `launch_rasterize_to_pixels_3dgs_fwd_kernels` (lines 420-548) launches the same kernel per device with
  `block_offset` from `chunk(n_tiles, device_id)`; on one device that is the same launch.
- Helpers inlined from the same commit:
  - `gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh` lines 37-55: `struct GaussianWeight`, `eval_gaussian_weight`
    (verbatim).
  - `gsplat/cuda/include/Common.h` lines 64-65 (`using vec2 = glm::vec<2, float>; using vec3 = glm::vec<3, float>;`)
    and lines 97-106 (`ALPHA_THRESHOLD`, `GAUSSIAN_EXTEND`, `MAX_ALPHA`, `TRANSMITTANCE_THRESHOLD` #defines with
    their comments, verbatim).
- Reference semantics for spec.py: `gsplat/cuda/_torch_impl.py` at the same commit, `_rasterize_to_pixels`
  (lines 814-924) and `accumulate` (lines 713-811): per pixel, alpha = min(MAX_ALPHA, opacity * exp(-sigma)),
  weights = alpha * transmittance via nerfacc `render_weight_from_alpha`, render = sum(weights * colors),
  alphas = sum(weights), `render_colors + backgrounds * (1 - render_alphas)`; which gaussians count (validity,
  the 1e-4 transmittance stop) is `rasterize_to_indices_in_range`, the same rule as the kernel.
- License: Apache-2.0 (file header SPDX).
- Raw upstream copies: scratch only (`upstream/gsplat-raster-fwd/`), never in the repo.

## Instantiation

`CDIM = 3` (RGB, the common case), `TILE_SIZE = 4`, `CTA_SIZE = 16` (the `tile_size == 4` branch of the launcher,
`launch_variant<4, 16>`), fp32 (the only precision). Hence `BATCH_SIZE = 16`, `PIXELS_PER_THREAD = 1`,
`ROW_STRIDE = 4`, `TILE_MASK = 3`, `TILE_SHIFT = 2`, `ALL_DONE = 1`, and `if constexpr(CTA_SIZE <= 32)` takes the
`__syncwarp()` branch. Chosen over the default `tile_size = 16` (`<16, 256>`) because it is the smallest
configuration upstream dispatches; the 16/256 configuration has the same code with other constants and
`__syncthreads()` in place of `__syncwarp()`.
Runtime configuration: non-packed (`means2d` `[I, N, 2]`, `packed = false`, `N = 4`), `backgrounds` given
(`[I, 3]`), `masks = None` (`masks_ptr = nullptr`), single device (`block_offset = 0`).

## Shapes

I = 2 images, N = 4 gaussians per image, image 5 x 6 (height x width), tile grid 2 x 2 (`tile_height =
ceil(5/4)`, `tile_width = ceil(6/4)`), n_isects = 20. Buffers: means2d [8, 2], conics [8, 3], colors [8, 3],
opacities [8] (the [I, N, ...] tensors as the flat [I * N, ...] arrays the kernel indexes with the flattened
gaussian id `g`), backgrounds [2, 3], isect_offsets [2, 2, 2] int64, flatten_ids [20] int32; outputs
render_colors (ret0) [2, 5, 6, 3], render_alphas (ret1) [2, 5, 6, 1], last_ids [2, 5, 6] int32.
Launch: grid 8 (one block per tile), block 16, 448 bytes dynamic shared memory.
Why: two images exercise the `image_id` offsets and the "last tile of the last image" end rule; a 5 x 6 image
leaves partial tiles on both axes, so the out-of-image `done_mask` path and the guarded stores run; 20
intersections let one tile hold 17 of them (two batches of 16: the batch loop, the partial last batch and
`__syncthreads_count` early exit all run). The traced data has offsets [[0,1],[3,3]], [[3,20],[20,20]] (tile 0 of
image 1 has 17 intersections, several tiles are empty).

## Changes made while flattening (check against upstream)

1. Template instantiated `<CDIM = 3, TILE_SIZE = 4, CTA_SIZE = 16>`; `template<...>` header dropped; namespace
   `gsplat` dropped.
   - `__launch_bounds__(CTA_SIZE)` -> `__launch_bounds__(16)`.
   - `BATCH_SIZE = CTA_SIZE` -> `= 16`; `PIXELS_PER_THREAD = TILE_SIZE * TILE_SIZE / CTA_SIZE` -> `4 * 4 / 16`;
     `ROW_STRIDE = CTA_SIZE / TILE_SIZE` -> `16 / 4`; `TILE_MASK = TILE_SIZE - 1` -> `4 - 1`;
     `TILE_SHIFT = __builtin_ctz(TILE_SIZE)` -> `__builtin_ctz(4)`; `ALL_DONE` unchanged (no template parameter).
   - `static_assert((TILE_SIZE & (TILE_SIZE - 1)) == 0, ...)` -> `(4 & (4 - 1)) == 0`; both static_asserts kept.
   - Every `CDIM` -> `3` (`render_colors += image_id * image_height * image_width * CDIM`, `backgrounds += image_id *
     CDIM`, `k < CDIM` (three loops), `pix_id[p] * CDIM + k` (two stores), `colors + g * CDIM`,
     `float pix_out[PIXELS_PER_THREAD][CDIM]`).
   - Every `TILE_SIZE` in expressions -> `4` (`out_x = tile_x * 4 + thread_x`, `out_y[p] = tile_y * 4 + ...`).
   - `if constexpr(CTA_SIZE <= 32) { __syncwarp(); } else { __syncthreads(); }` -> `{ __syncwarp(); }` (the taken
     branch kept as a block, the dead `else` dropped).
2. Helpers: `GaussianWeight` / `eval_gaussian_weight` copied verbatim above the kernel; the `Common.h` #defines
   copied verbatim; `vec2` / `vec3` aliases copied verbatim, with a minimal GLM declaration (data members only,
   `template <int L, typename T> struct vec;` and the two specializations) since GLM is an external library.
   Minimal declarations added for CUDA built-ins outside Lemma's prelude: `__expf`, `min(float, float)`,
   `__syncwarp(unsigned)`, `__syncthreads_count(int)`; `#include <cstdint>` (for `int64_t` / `int32_t` /
   `uint32_t`); `#define __launch_bounds__(...)` (the CUDA keyword is not in the prelude; without it clang reads
   `__launch_bounds__(16)` as an unknown attribute-like token and misparses the kernel head). Each was checked
   necessary with clang-18 `-fsyntax-only` on PRELUDE + kernel.cu with Lemma's `_ARGS` (removing either gives an
   error). `__restrict__` needs no declaration: clang accepts it natively (an earlier version of this port added
   `#define __restrict__ __restrict`; it was removed after review, see "Review fixes").
   The comments of these added declarations are written without apostrophes, so they add no character-literal
   refusal of their own; all remaining quotes are upstream's.
3. Parameters: scalar runtime parameters removed from the list and declared as const locals with the same names
   and the values the chosen shapes give, at the top of the body: `N = 4` (unused upstream too),
   `n_isects = 20`, `packed = false` (unused upstream too), `image_width = 6`, `image_height = 5`, `I = 2`,
   `tile_width = 2`, `tile_height = 2`, `block_offset = 0`. The optional `masks` pointer (absent: the launcher passes
   `nullptr`) is declared the same way, `const bool *__restrict__ masks = nullptr;` (as `finished = nullptr` in
   benchmarks/production/vllm-topk-softmax), so both `masks != nullptr` branches stay verbatim.
   Alpha-renaming: `render_colors` -> `ret0`, `render_alphas` -> `ret1` (the spec's outputs; in the `masks` branch
   the alignment of the original `render_alphas[pix_id[p]] = 0.0f;` changed by the rename only). All other
   parameter names already match the spec's inputs (`means2d`, `conics`, `colors`, `opacities`, `backgrounds`,
   `isect_offsets`, `flatten_ids`); `last_ids` stays (private buffer, not in the spec).
4. `// lemma:` shape lines for every buffer and `// lemma: launch rasterize_to_pixels_3dgs_fwd_kernel grid 8
   block 16`. The 448 bytes of dynamic shared memory cannot be stated (no field in the launch grammar); recorded
   in the header comment.
5. Host code (launchers, dispatch) not copied. Nothing else removed: every statement, comment (including the
   non-ASCII em dash in the masks comment), `#pragma unroll` and the dead-at-runtime `masks` / `backgrounds ==
   nullptr` paths are kept.

No change to arithmetic, loops, indexing, synchronization, memory spaces, types or reduction order.

## Spec

`spec.py` writes the operation from its definition (see its docstring), in Lemma's core calculus since the
surface has no gather by data-dependent ranges:
- raw alpha per (image, pixel, intersection j) with g = flatten_ids[j]: `min(0.99, opacity[g] * exp(-sigma))`;
- validity `[sigma >= 0] * [alpha >= 1/255]` with `step`;
- tile membership `isect_offsets[t] <= j < end(t)` as `[j < end] * (1 - [j < start])`,
  `[j < b] = sum[m: b] (m == j)` (data-dependent reduction bounds); `end` is the next tile's offset, or n_isects
  for the last tile of the last image (a `select` on the flat tile index);
- transmittance before j, `T_j = prod_{k<j}(1 - a_k)`, as a recurrence (`recur`) over 21 rows;
- weight `w_j = a_j * T_j * step(T_{j+1} - 1e-4)` (T is non-increasing, so this is "compositing has not stopped
  yet, and j itself does not stop it": the kernel's exclusive stop);
- `render_alphas = sum_j w_j`, `render_colors = sum_j w_j * colors[g_j] + backgrounds * (1 - render_alphas)`.

Numerical check (scratch `work/check_spec.py`): the traced spec, run with Lemma's interpreter
(`LEMMA_DTYPE=float64`), against a direct sequential Python transliteration of the kernel (per tile, per
pixel, break at the threshold), on 30 random inputs per seed (random sorted offsets, ids, negative-sigma and
saturating cases; 209-250 pixels hit the transmittance stop per seed): max abs difference 4.4e-16 on both
outputs (seeds 3, 4, 5). With float32 the kernel's `0.99f` makes `(1 - 0.99f)^2 < 1e-4f` (stop), and the spec's
literal is the same float32 value; in exact reals (1 - 0.99)^2 = 1e-4 and `<=` stops too.

### Spec gaps

1. `last_ids` (int32 output, tile-relative offset of the last contributing intersection) is not specified:
   Lemma has no integer outputs. The kernel takes it as a private buffer.
2. No index-to-real conversion: `(float)out_x + 0.5f` is written `sum[k: x] 1 + 0.5`.
3. No comparisons on reals except `step` (and max/min): `sigma >= 0`, `alpha >= 1/255`, `T > 1e-4` are
   `1 - step(-x)` / `step(x)`. The boundary cases (`sigma == 0`, `alpha == 1/255`, `next_T == 1e-4`) agree with
   the kernel's `<` / `<=` over reals.
4. No ordering or subtraction on index expressions: membership of a data-dependent range is written with sums of
   deltas; the spec holds for any offsets in [0, n_isects] (an empty range when end < start, as the kernel's
   `num_batches <= 0`), but the preconditions upstream relies on (offsets non-decreasing, produced by
   `isect_offset_encode`; flatten_ids of image i in [i*N, (i+1)*N)) cannot be stated (not needed here).
5. Inputs are given as the flat `[I * N, ...]` views the kernel indexes (same memory as upstream's `[I, N, ...]`),
   because an index computed as `flatten_ids[j] // N` gets no bound in Lemma.
6. `masks` (bool per tile) is not an input: masks = None was chosen; a spec with masks would need a boolean
   input.

## Baseline verdict

`python benchmarks/production/run.py gsplat-raster-fwd -v --timeout 300` (after the review fixes): **refused,
0.1 s, stage front-end**: `candidate rejected by the front-end: non-ASCII character` (the em dash in the upstream
comment `then return — so no output buffer ...`, kernel.cu line 182).

Further failures found with scratch-only probes (copies outside the repo, each step cumulative, never this
kernel.cu): comments and static_asserts stripped -> `the only preprocessor directive is an object-like #define
NAME value` (`#include`, function-like `#define __launch_bounds__(...)`); those and `#pragma unroll` /
`__launch_bounds__` / `__restrict__` removed -> `the name '__expf' is reserved`; `__expf` -> `expf`, `min` ->
`fminf`, `__syncwarp` -> `__syncthreads` -> `the name '__syncthreads_count' is reserved`; the early exit
`if(__syncthreads_count(...) >= BATCH_SIZE) break;` replaced by `__syncthreads();` -> `the name '__builtin_ctz' is
reserved`; folded -> `unknown type name 'int64_t'`; int types renamed -> `only function definitions may appear at
the top level, found namespace glm` (and `struct GaussianWeight`, `vec2`/`vec3`). A hand-simplified scratch
version (float arrays for vec2/vec3, static `__shared__` arrays, no struct, int offsets) then gives
`unsupported type int[16]` (`id_batch` in shared memory), then (ids read from flatten_ids directly)
`a condition on the thread compares one index with a constant` (`out_x >= image_width` with
`out_x = tile_x * 4 + thread_x` mixing block and lane), then (bounds checks dropped, meaning lost)
`a conditional expression chooses between two floats` (the int ternary for `range_end`). Probing stopped there;
the core of the kernel (data-dependent batch loop with a data-dependent trip count, the exclusive stop) was not
reached.

## Blockers (whole kernel)

1. Front-end screen (`lemma/clang.py` `screen`, after `without_compiler_hints`), exactly what remains, each
   found with a scratch script that runs those two functions over kernel.cu:
   - non-ASCII: the em dash in the upstream masks comment (line 182);
   - quotes: `"` in the upstream comment `... standard deviations."` (Common.h L98, kernel.cu line 54) and the
     two upstream `static_assert` messages (lines 119, 121); `'` in the upstream comment `We can't directly OOB
     return` (line 167). The screen refuses quotes in comments too;
   - preprocessor: `#include <cstdint>` (only `cuda_fp16.h` / `cuda_bf16.h` are allowed) and the function-like
     `#define __launch_bounds__(...)` (both minimal declarations, needed by clang);
   - reserved names: `__launch_bounds__`, `__attribute__`, `__VA_ARGS__`, `__expf`, `__syncwarp`,
     `__syncthreads_count`, `__builtin_ctz` (in the `TILE_SHIFT` constexpr), and `__restrict__` (11 uses).
     `#pragma unroll` / `#pragma unroll 1` are NOT blockers (`_PRAGMA_UNROLL` blanks them). `__restrict__` on a
     `float*` / `int*` kernel parameter is normally blanked, but here none is: `_KERNEL_HEAD` requires
     `__global__ void NAME(`, and upstream writes `__global__ void __launch_bounds__(16) NAME(`, so no parameter of
     this kernel is recognised. Even with that matched (scratch probe), 6 remain because their pointee is not
     `float`/`int`: `const vec2 *__restrict__ means2d`, `const vec3 *__restrict__ conics`, `const int64_t
     *__restrict__ isect_offsets`, `const int32_t *__restrict__ flatten_ids`, `int32_t *__restrict__ last_ids`,
     and the local `const bool *__restrict__ masks` (not a parameter at all);
   - after the screen: `static_assert` and `constexpr` locals (`BATCH_SIZE`, `PIXELS_PER_THREAD`, `ROW_STRIDE`,
     `TILE_MASK`, `TILE_SHIFT`, `ALL_DONE`) must be read.
2. Library / aggregate types: `glm::vec<2, float>` / `glm::vec<3, float>` as buffer element types
   (`const vec2 *means2d`, `const vec3 *conics`, `means2d[g]` read as a struct of two floats), struct locals
   (`const vec3 conic = conic_batch[t]`), brace assignment `xy_opacity_batch[tid] = {xy.x, xy.y, opac}`; the
   device helper returns a struct `GaussianWeight` with a `bool` member, passed `const vec3 &` by reference.
3. Dynamic shared memory: `extern __shared__ int s[];` carved by `reinterpret_cast` into an `int32_t[16]`
   (`id_batch`) and two `vec3[16]` arrays (448 bytes from the launch); the launch grammar has no dynamic shared
   memory field, and shared memory of int / struct element type is unsupported.
4. Data-dependent bounds and addresses: `range_start = isect_offsets[tile_id]`, `range_end` (int64 ternary between
   `n_isects` and `isect_offsets[tile_id + 1]`), `num_batches` from them as the trip count of the batch loop
   (`for(int64_t b = 0; b < num_batches; ++b)`); the inner loop bound `batch_size` (int64 ternary
   `remaining < BATCH_SIZE ? remaining : BATCH_SIZE`); gather `g = flatten_ids[idx]`, then `means2d[g]`,
   `opacities[g]`, `conics[g]`, and later `colors + g * 3` through `id_batch[t]` held in shared memory; the load
   guard `if(idx < range_end)` is a data-dependent predicate on the lane.
5. Integer types: `int64_t` buffer (`isect_offsets`) and int64 locals/loop counter, `int32_t` / `uint32_t`
   arithmetic with casts (`(int32_t)I - 1`, `static_cast<uint32_t>(remaining ...)`), `bool` locals and the
   `const bool *masks` pointer; int32 output buffer `last_ids` and `last_intersection_offset` (int, `batch_offset
   + t`).
6. Bitwise ops: `tid & TILE_MASK`, `tid >> TILE_SHIFT`, `done_mask |= (1u << p)`, `done_mask & (1u << p)`,
   `done_mask != ALL_DONE`, `ALL_DONE = (1u << PIXELS_PER_THREAD) - 1u` (a bit set of finished pixels per thread).
7. Control flow: `continue` (out-of-tile pixels, invalid gaussian, the exclusive stop), `break` out of the batch
   loop, early `return` in the masks branch, a loop whose condition reads loop-carried state
   (`(t < batch_size) && (done_mask != ALL_DONE)`), branches on floats (`if(!gw.valid)` from `sigma < 0.f ||
   alpha < ALPHA_THRESHOLD`, `if(next_T <= TRANSMITTANCE_THRESHOLD)`) that select whether a carried float is
   updated: an alpha-compositing recurrence with a data-dependent stop, which the proof has to match with the
   spec's product recurrence and step-gated weights.
8. Block reduction / vote: `__syncthreads_count(done_mask == ALL_DONE) >= BATCH_SIZE` decides `break` for the whole
   block (the result does not change the outputs, but the reader must model the vote or prove the exit is
   output-neutral).
9. Warp-level sync: `__syncwarp()` as the barrier for the shared batch (valid because the CTA is one warp).
10. Pointer-typed local: `const bool *__restrict__ masks = nullptr;` is a non-buffer pointer variable initialised
    to `nullptr` (the absent optional input); the reader would have to accept a local pointer and fold it as null.
    Null-pointer tests: `backgrounds != nullptr`, `backgrounds == nullptr ? ... : ...`, `masks != nullptr` and
    `masks != nullptr && !masks[tile_id]` (folding a const local null pointer; comparing a buffer parameter to null).
11. Pointer arithmetic on parameters: `isect_offsets += ...`, `ret0 += ...`, `ret1 += ...`, `last_ids += ...`,
    `backgrounds += image_id * 3` (per-image base offsets from `image_id = blockIdx.x / 4`), and the local
    pointer `c_ptr = colors + g * 3`.
12. Thread-private arrays with a constant extent of 1 and 2-D `pix_out[1][3]` with brace initializers
    (`= {0}`, `= {0.f}`); `float T[1]` carried across both loops and stored after them.
13. Index / mixing conditions: `out_x >= image_width`, `out_y[p] >= image_height` with positions mixing block and
    lane digits (`tile_x * 4 + thread_x`), and `(float)out_x + 0.5f` (int-to-float conversion of a position).
14. Intrinsics `__expf` (fast exp) and CUDA `min(float, float)` (read as expf / fminf over reals).

## Review fixes

Adversarial review must-fix items, each checked against the pinned upstream and `lemma/clang.py`:
1. Remove `#define __restrict__ __restrict`: ACCEPTED. clang-18 `-fsyntax-only` on PRELUDE + kernel.cu with
   Lemma's `_ARGS` parses cleanly without it; it was an added directive the screen refuses on top of upstream.
   Removed from kernel.cu and from the change list. (The other two minimal declarations, `#include <cstdint>` and
   `#define __launch_bounds__(...)`, were re-checked the same way and are needed.)
2. Correct Blockers item 1: ACCEPTED with one correction. `#pragma unroll` / `#pragma unroll 1` are indeed
   accepted, and `#include <cstdint>` is a blocker. But the review's statement that `__restrict__` on the
   `float*` parameters is accepted does not hold for this kernel: the parameter list is only found by
   `_KERNEL_HEAD` (`__global__ void NAME(`), which upstream's `__global__ void __launch_bounds__(16) NAME(` does
   not match, so all 11 `__restrict__` remain (6 even if the head were matched). Item 1 now lists the exact
   remaining front-end blockers.
Also found while re-checking: the two port-added comments `outside Lemma's prelude` contained an apostrophe that
the screen refuses as a character literal; reworded to `outside the Lemma prelude` (comment-only, not upstream
text). Missed blocker from the review recorded: the pointer-typed local `masks` (Blockers item 10).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/gsplat-raster-fwd/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(34): catastrophic error: cannot open source file "cstdint"`. Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header). Added `typedef int int32_t;`, `typedef unsigned int uint32_t;`,
  `typedef long long int64_t;`.
- The port's declarations of CUDA builtins deleted: the `__launch_bounds__` macro and `__expf(float)`,
  `min(float, float)`, `__syncwarp(unsigned int = 0xffffffff)`, `__syncthreads_count(int)` are NVRTC's own.
- Added `__device__ constexpr int __builtin_ctz(unsigned int x)` (a loop counting trailing zero bits), because the
  kernel line `constexpr uint32_t TILE_SHIFT = __builtin_ctz(4);` calls the GCC builtin `__builtin_ctz`, which NVRTC does
  not define (`identifier "__builtin_ctz" is undefined`). The statement is not edited: it is upstream's
  `__builtin_ctz(TILE_SIZE)` with `TILE_SIZE = 4` (instantiated for TILE_SIZE = 4 in the changes above). The helper is a declaration the
  code needs; its value on the one argument used is 2, as the builtin's. To review: a reader that treats
  `__builtin_ctz` as a known builtin sees a user function of the same name.
- Kept: the `namespace glm { template <> struct vec<2, float> { float x, y; }; template <> struct vec<3, float> {
  float x, y, z; }; }` data-only declarations. GLM is not in the CUDA toolkit or CCCL, and the kernel reads only the
  `.x`, `.y`, `.z` members of `vec2` / `vec3` (no GLM function is called), so this declares layout, not a call of
  nothing. A real GLM header would be the faithful replacement if the gate ever carries it.

### Proposed changes

- Audit finding, `__builtin_ctz`: the helper above has the builtin's meaning (checked: NVRTC has no `__builtin_ctz`
  (`identifier "__builtin_ctz" is undefined`), the helper returns 2 for the one call `__builtin_ctz(4)`), but
  Lemma's own front end (libclang, the prelude of lemma/clang.py) rejects the definition: `1:26: error: __device__
  function '__builtin_ctz' cannot overload __host__ __device__ function '__builtin_ctz'` (clang knows the builtin
  and declares it `__host__ __device__`). So the text compiles with NVRTC and cannot be read by the reader. No
  scaffolding-only fix exists: guarding the helper with `#ifdef __CUDACC_RTC__` would make clang and NVRTC read
  different texts, and replacing the call by `2` or `__clz`-based code edits the upstream statement. Decision for
  the reader owner: either the reader accepts a prelude-level alias for this builtin, or the port stays NVRTC-only
  until then. Not fixed by the audit.
