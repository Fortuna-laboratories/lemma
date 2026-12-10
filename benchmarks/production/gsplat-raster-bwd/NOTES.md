# gsplat-raster-bwd

## Provenance

- Kernel: gsplat `gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu` @ 512d366b67073d77ca099ede742683c165dfc23b,
  lines 41-323 (`gsplat::rasterize_to_pixels_3dgs_bwd_kernel<CDIM, scalar_t>`).
- Host launcher: same file, lines 325-434 (`launch_rasterize_to_pixels_3dgs_bwd_kernel`, single device,
  `block_offset = 0`), called by `rasterize_to_pixels_3dgs_bwd` in `gsplat/cuda/csrc/Rasterization.cpp`
  (lines ~484-580), which zero-initializes the four gradient outputs with `at::zeros_like` before the launch
  and computes `v_backgrounds` on the host (not part of this kernel). The multi-device launcher (lines 436-562)
  is the `..._kernels` variant used by another entry point; not ported.
  Launch: grid `{n_tiles = I * tile_height * tile_width, 1, 1}`, threads `{tile_size, tile_size, 1}`,
  dynamic shared memory `tile_size^2 * (sizeof(int32_t) + 2 * sizeof(vec3) + CDIM * sizeof(float))`,
  dispatch over `CDIM` in `GSPLAT_NUM_CHANNELS` (gsplat/cuda/csrc/Config.h: 1, 2, 3, 4, ... 513), always
  `scalar_t = float`.
- Helpers inlined (same commit):
  - `gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh` lines 37-55: `struct GaussianWeight`, `eval_gaussian_weight`.
  - `gsplat/cuda/include/Utils.cuh` lines 153-191: the `warpSum` overloads the kernel calls (`float*` with DIM,
    `float&`, `vec3&`, `vec2&`), with `WarpT = cg::thread_block_tile<32>`.
  - `gsplat/cuda/include/Common.h` lines 64-65 (`vec2`, `vec3`), 97 (`ALPHA_THRESHOLD`), 105 (`MAX_ALPHA`),
    112-114 (`MIN_ONE_MINUS_ALPHA` and its comment).
  - `namespace cg = cooperative_groups;` (kernel file line 39).
- Reference semantics: `gsplat/cuda/_torch_impl.py` `_rasterize_to_pixels` (line 814) + `accumulate` (line 713)
  (the forward; the backward is its autograd gradient).
- License: Apache-2.0.
- Raw upstream copies (scratch only): /tmp/claude-0/s/887521186631/scratchpad/upstream/gsplat-raster-bwd/.

## Instantiation

`rasterize_to_pixels_3dgs_bwd_kernel<CDIM = 3, float>` (fp32 is the only scalar type the launcher uses; CDIM = 3,
RGB, is in GSPLAT_NUM_CHANNELS). Non-packed (`means2d [I, N, 2]`, `packed = false`), backgrounds given,
`masks = None` (nullptr), `absgrad = False` (`v_means2d_abs = nullptr`), single-device launcher
(`block_offset = 0`). tile_size = 8: the kernel takes `cg::tiled_partition<32>` of the block and warp-reduces,
so a block must be whole warps; 8 x 8 = 64 threads is the smallest tile with full warps and gives two warps
(gsplat's default is 16; 4 would give a 16-thread block, a partial warp).

## Shapes

I = 2 images, N = 8 gaussians per image (means2d [16, 2], conics [16, 3], colors [16, 3], opacities [16]),
backgrounds [2, 3], image 9 x 12 (height x width) -> tile grid 2 x 2 with partial tiles on both axes (rows 8,
columns 8-11 of the second tiles: threads outside the image exist and keep `inside = false`),
isect_offsets [2, 2, 2] int64 = [[[0, 66], [70, 70]], [[73, 76], [80, 82]]], n_isects = 85 (flatten_ids [85]
int32): tile (0, 0, 0) has 66 intersections, i.e. two batches of 64 (the batch loop and both `block.sync()`
run twice, the second batch partial), tile (0, 1, 0) is empty (zero batches), the last tile of the last image
uses `range_end = n_isects`. render_alphas [2, 9, 12, 1], last_ids [2, 9, 12] int32, v_render_colors
[2, 9, 12, 3], v_render_alphas [2, 9, 12, 1]. Outputs ret0 = v_means2d [16, 2], ret1 = v_conics [16, 3],
ret2 = v_colors [16, 3], ret3 = v_opacities [16]. Launch grid 8, block 64 (upstream {8, 8, 1}), 2560 bytes
dynamic shared memory.
Note: with N = 8, tile (0, 0, 0)'s 66 intersections repeat gaussians within the tile, which `isect_tiles` never
produces (a gaussian intersects a tile once); the kernel and the spec are both defined for it, and a tile with
two batches of distinct gaussians would need N >= 65. The tracing data has render_alphas / last_ids computed by
a numpy forward (consistent with the forward kernel).

## Changes made while flattening (check against upstream)

1. Template instantiated: `CDIM` -> `3` everywhere in code (array extents, loop bounds `k < 3`, offsets
   `image_id * image_height * image_width * 3`, `image_id * 3`, `pix_id * 3 + k`, `tr * 3 + k`, `t * 3 + k`,
   `g * 3 + k`, `3 * g`), `scalar_t` -> `float`; `template<uint32_t CDIM, typename scalar_t>` dropped. The one
   comment `// [block_size * CDIM]` is left as upstream.
2. `warpSum` overloads inlined from Utils.cuh with `WarpT` -> `cg::thread_block_tile<32>` and `DIM` -> 3
   (template headers dropped), bodies verbatim; consequently the call `warpSum<CDIM>(v_rgb_local, warp)` became
   `warpSum(v_rgb_local, warp)` (the only change to a kernel-body line besides renamings). The `#ifdef __CUDACC__`
   around them resolved to its body. Overloads the kernel does not call (vec4, mat2/3/4, warpMax) not copied.
3. `GaussianWeight` / `eval_gaussian_weight` copied verbatim (namespace gsplat dropped).
4. `vec2` / `vec3` aliases copied verbatim from Common.h; `ALPHA_THRESHOLD`, `MAX_ALPHA`, `MIN_ONE_MINUS_ALPHA`
   `#define`s copied verbatim (the other macros of Common.h are unused).
5. Minimal declarations added for external libraries / CUDA built-ins, no bodies (not upstream code, each a
   blocker): GLM `glm::vec<2, float>` / `glm::vec<3, float>` (data members x, y[, z] only);
   cooperative_groups `thread_block` (`group_index`, `thread_index`, `size`, `thread_rank`, `sync`),
   `this_thread_block`, `thread_block_tile<Size, ParentT>` (`thread_rank`, `any`), `tiled_partition<Size>`
   (declared returning `thread_block_tile<Size>`; real CUDA returns `<Size, ParentT>` converting to it),
   `plus<T>`, `greater<T>`, `reduce`; CUDA `__expf`, `min(float, float)`, `min(unsigned, unsigned)`,
   `abs(float)`, `atomicAdd_system(float*, float)`; `#include <cstdint>` (upstream gets the int types through its
   include chain) and `#define __restrict__ __restrict` (as in the sibling gsplat-raster-fwd port). All other
   includes (ATen, c10, Config.h, Dispatch.h) dropped; `#if GSPLAT_BUILD_3DGS` resolved to true;
   `namespace gsplat` dropped.
6. Parameters renamed (alpha-renaming): `tile_offsets` -> `isect_offsets` (spec name, as gsplat's Python API calls
   it), `v_means2d` -> `ret0`, `v_conics` -> `ret1`, `v_colors` -> `ret2`, `v_opacities` -> `ret3` (the spec's
   outputs). `means2d`, `conics`, `colors`, `opacities`, `backgrounds`, `flatten_ids`, `render_alphas`,
   `last_ids`, `v_render_colors`, `v_render_alphas` keep their names.
7. Scalar parameters removed and declared as const locals at the top of the body, same names, the values the
   launcher passes at these shapes: `I = 2`, `N = 8` (uint32_t), `n_isects = 85` (int64_t), `packed = false`,
   `image_width = 12`, `image_height = 9`, `tile_size = 8`, `tile_width = 2`, `tile_height = 2`,
   `block_offset = 0` (uint32_t). The two optional pointer parameters the launcher passes as nullptr in this
   instantiation are likewise const locals `const bool *__restrict__ masks = nullptr;` and
   `vec2 *__restrict__ v_means2d_abs = nullptr;` (as the sibling fwd port does for masks), so every branch on
   them stays verbatim (they are dead in this instantiation but kept).
8. `// lemma: shape` lines for every buffer and `// lemma: launch rasterize_to_pixels_3dgs_bwd_kernel grid 8 block 64`
   added (upstream threads {8, 8, 1}: the launch grammar has one block dimension and no dynamic shared memory
   field; both are recorded in the header comment). Host code (both launchers) dropped.
9. Two apostrophes in MY header comments reworded (the reader rejects them); upstream comments untouched.
No other change: `cg::` calls, `dim3 block_index(...)`, `auto` locals, pointer `+=` on parameters, the
`extern __shared__ int s[]` carving with `reinterpret_cast`, int64 range arithmetic, `static_cast`, `#pragma unroll`,
`warp.any`, `continue`, `fmaxf`, `atomicAdd_system`, the null-pointer tests are as upstream. A normalized
(whitespace-insensitive) diff of the kernel body against upstream lines 76-323 after the renamings in 1 and 6
shows only the `warpSum<CDIM>` -> `warpSum` change.

## Spec

`spec.py` states the gradient of the forward composite (from `_torch_impl.py`'s `_rasterize_to_pixels` /
`accumulate` and the chain rule; formulas in its docstring), in terms of what the backward op receives: the saved
`render_alphas` (T_fin = 1 - render_alphas) and `last_ids` (the forward's stop), the incoming
`v_render_colors` / `v_render_alphas`. Transmittance before j is the forward prefix product F_j scaled by
T_fin / F_M, which is F_j itself whenever render_alphas is the forward's output; the color behind j is
`total - prefix` of the blend weights. Outputs `ret0..ret3` = v_means2d, v_conics, v_colors, v_opacities
(flat [I * N, ...], indexed by flatten_ids as the kernel does).

Checks (scratch scripts only, in /tmp/claude-0/s/887521186631/scratchpad/work/):
- `check.py`: the spec run by Lemma's interpreter (LEMMA_DTYPE=float64) against a numpy emulation of the
  flattened kernel (per block / pixel, back to front, the same validity, `<= MAX_ALPHA` and clamp tests), on 4
  random input sets: consistent saved state, inconsistent render_alphas / last_ids, opacities above 0.99 (the
  clamped branch), negative sigmas, flatten_ids pointing into the other image. Max relative error 1e-14 in
  float64 (2e-8 where the emulation used float32 saved alphas).
- `fd.py`: central finite differences of a numpy forward render (loss = <v_render_colors, colors> +
  <v_render_alphas, alphas>) against the spec, for every element of means2d, conics, colors, opacities: max
  relative difference 9e-7 (means), 1e-8 to 4e-8 (others). So the spec is the true gradient.
The reader did not get far enough for an interpreter check of the lifted candidate.

Spec gaps:
- Comparisons (sigma >= 0, alpha >= 1/255, opacity * vis <= 0.99, the tile range start <= j < end and the stop
  j - start <= last_ids) are written with `step()`; indices used as numbers ((float)x, offsets, last_ids) are
  converted to reals as `sum[m: n] (ix == m) * (sum[k: m] 1)`: the calculus has no index-to-real conversion and
  no index ordering or subtraction, so the kernel's integer comparisons must be matched to real step tests.
- `min(0.99, o * vis)` as `-max(-0.99, -(o * vis))`; `1 / (1 - a)` as `recip`; `__expf` read as exp.
- The kernel's `fmaxf(MIN_ONE_MINUS_ALPHA, 1 - alpha)` clamp is not in the spec: alpha <= MAX_ALPHA = 0.99 for
  every input, so 1 - alpha >= 0.01 > 1e-6 and the clamp never acts (a proof must show this).
- The derivative of min at o * vis = 0.99 exactly is taken from the `o * vis` branch, as the kernel's `<=` does.
- absgrad (`v_means2d_abs`, |per-pixel gradient| summed) is not in this instantiation and not specified (Lemma
  has `relu`, so |x| = relu(x) + relu(-x) could express it).
- last_ids is an integer input (fine); the kernel's int32/int64 semantics are read as naturals.
- Domain / precondition (spec == kernel only on it): every index input is a natural below the bound Lemma infers
  from the spec and enforces on each call (`lemma spec` prints `flatten_ids: index[85] < 16`,
  `last_ids: index[2,9,12] < 85`, `isect_offsets: index[2,2,2] < 86`), i.e. 0 <= last_ids < n_isects and
  0 <= isect_offsets <= n_isects. The forward kernel (last_ids = tile-local `last_intersection_offset`, Fwd.cu
  lines 186, 263, 295) and isect_offset_encode guarantee this. Outside it the two differ: `as_real` reads a
  last_ids >= 85 as 0 (only j = start passes), while the kernel's `batch_end_offset - t > bin_final` admits the
  whole tile; a negative int32 last_ids (kernel: nothing composited) is not expressible. Inside it, non-monotone
  offsets agree (kernel: `(num_intersections + 63) / 64 <= 0` batches; spec: empty start <= j < end). Stated in
  the spec docstring too.

## Review response (adversarial review, round 1)

- must_fix "spec domain of last_ids / isect_offsets": checked against upstream at 512d366 (Fwd.cu stores
  last_ids as the tile-local offset; Bwd.cu line 141 reads `bin_final = last_ids[pix_id]`, line 193 tests `batch_end_offset - t > bin_final`). The
  divergence the reviewer describes is real for last_ids >= n_isects and for negative int32 values, but those
  inputs are already outside the spec's domain: Lemma infers `last_ids < 85` and `isect_offsets < 86` from the
  spec (`compiler._bounds`) and enforces the bound on every call, so a proof's claim is stated only over
  0 <= last_ids < 85, 0 <= isect_offsets <= 85, where the spec equals the kernel. Applied as documentation: the
  precondition is now stated in the spec docstring and under Spec gaps above. No change to the spec's
  semantics (saturating the encoding would only matter outside the enforced domain).
- Missed blockers accepted: the int64 isect_offsets vs. Lemma's int32 launcher buffers (blocker 16; the spec
  traces OFFSETS from an int32 numpy array, which becomes a natural index input either way) and the 1-D launch
  line vs. upstream's {8, 8, 1} block and dynamic smem (blocker 17). kernel.cu unchanged (the grammar cannot
  express either; the kernel keeps upstream's `int64_t` as the rules require).

## Baseline verdict

`python benchmarks/production/run.py gsplat-raster-bwd -v --timeout 300`: **refused, 0.2 s, stage front-end** (re-run after the review: same):
`candidate rejected by the front-end: no character literals` (the apostrophe in the upstream comment
`// batch_end_offset is relative to this tile's first intersection.`, kernel.cu line 276).

Further failures found with scratch-only probes (a copy at /tmp/claude-0/s/887521186631/scratchpad/work/probe.cu,
each step cumulative, never this kernel.cu): apostrophe removed -> `the only preprocessor directive is an
object-like #define NAME value` (`#include <cstdint>`); include, `__restrict__` and `#pragma unroll` removed ->
`the name '__expf' is reserved`; `__expf` -> `expf` -> `unknown type name 'uint32_t'`; int types renamed ->
`no matching constructor for initialization of 'dim3'` (the 3-argument `dim3 block_index(...)`); split into three
unsigned locals -> clang ambiguity on `min(unsigned, unsigned)` and a `tiled_partition` return type, both
mistakes in my declarations, fixed in kernel.cu too -> `only function definitions may appear at the top level,
found FunctionDecl min` (every declaration above, namespaces glm / cooperative_groups, `struct GaussianWeight`,
the `using` aliases). Probing stopped there: the whole kernel body (cooperative groups, dynamic shared memory,
atomics, data-dependent loops) sits behind top-level declarations the reader does not accept yet.

## Blockers (whole kernel)

1. Front-end screen: apostrophe in an upstream comment; `#include <cstdint>`; `#pragma unroll`; `__restrict__`.
2. Top-level non-function declarations: namespaces (`glm`, `cooperative_groups`, `namespace cg = ...`), class and
   function templates, `using vec2 = glm::vec<2, float>`, `struct GaussianWeight`, prototypes of built-ins.
3. CUDA built-ins / intrinsics outside the prelude: `__expf` (fast exp, read as exp), `min(float, float)`,
   `min(unsigned, unsigned)` (pixel clamp), `atomicAdd_system`, `abs` (dead absgrad branch); `dim3` with a
   3-argument constructor; `auto` locals; `static_cast<uint32_t>`.
4. Cooperative groups (library calls, kept as calls): `cg::this_thread_block()`, `block.group_index().x`,
   `block.thread_index().x / .y` (the kernel's 2-D 8 x 8 thread layout, while the launch line has one block
   dimension), `block.size()`, `block.thread_rank()`, `block.sync()` (two barriers inside the batch loop, whose
   trip count is data-dependent), `cg::tiled_partition<32>(block)`, `cg::reduce(warp, bin_final,
   cg::greater<int>())` (warp max of int last_ids), `warp.any(valid)` (warp vote deciding `continue`),
   `warp.thread_rank() == 0`, and `cg::reduce(warp, x, cg::plus<float>())` nine times per (warp, intersection)
   through the four `warpSum` overloads. Needs a model of tiled_partition as lanes 32w..32w+31 of the block
   (row-major over threadIdx.y, threadIdx.x), reduce as the sum / max over the warp's lanes returned to every
   lane, and any as a disjunction.
5. Dynamic shared memory: `extern __shared__ int s[];` carved by `reinterpret_cast` into `int32_t id_batch[64]`,
   `vec3 xy_opacity_batch[64]`, `vec3 conic_batch[64]`, `float rgbs_batch[64 * 3]` (2560 bytes from the launch);
   the launch grammar has no dynamic shared memory field and shared memory of int / struct type is unsupported.
6. Atomics into host-zeroed outputs: lane 0 of each warp `atomicAdd_system`s 9 floats per processed intersection
   into `ret2 + 3 * g`, `ret1 + 3 * g`, `ret0 + 2 * g`, `ret3 + g`, at `g = id_batch[t]` (data-dependent, many
   writers per element, across blocks). Lemma requires exactly one store per element; it needs a model of
   "output starts at 0 (at::zeros_like) and is the sum of all atomic contributions", which is order-independent
   over the reals.
7. Data-dependent bounds and addresses: `range_start = isect_offsets[tile_id]`, `range_end` (int64 ternary between
   `n_isects` and `isect_offsets[tile_id + 1]`), `num_batches` as the batch loop trip count, `batch_size`,
   `first_t` from the warp max of last_ids (`batch_end_offset - warp_bin_final`), inner loop
   `for(t = first_t; t < batch_size; ++t)`; gathers `flatten_ids[idx]` then `means2d[g]`, `opacities[g]`,
   `conics[g]`, `colors[g * 3 + k]`; the load guard `if(idx >= range_start)` with `idx = range_start +
   batch_end_offset - tr`, which is below range_start for idle lanes: signed int64 arithmetic that goes
   negative relative to the start (Lemma integers are naturals, `-` may not go below zero).
8. Back-to-front recurrence with data-dependent gating: per thread, carried floats `T` (`T *= 1 / fmaxf(1e-6,
   1 - alpha)`) and `buffer[3]` (`+= rgb * alpha * T`) updated only when `valid` (in-image pixel, `batch_end_offset
   - t <= bin_final` from last_ids, `sigma >= 0`, `alpha >= 1/255`), across batches and the inner loop, running
   from the back of the tile's list to the front; branch `if(opac * vis <= MAX_ALPHA)` on floats; `continue`
   after the warp vote; bool locals (`valid = 0`, `inside`). The proof must match this reverse recurrence (T
   recovered by division from the saved T_final) with the spec's forward prefix product F_j * T_fin / F_M and
   `total - prefix` sums, and show the clamp inactive and the `warp_bin_final` / `warp.any` skips output-neutral.
9. Structs: `glm::vec<2/3, float>` as buffer element types (`const vec2 *means2d`, `vec3 *ret1`, reads
   `means2d[g]`, `conics[g]`), struct locals, brace assignment (`xy_opacity_batch[tr] = {xy.x, xy.y, opac}`,
   `delta = {...}`, `v_conic_local = {...}`), `GaussianWeight` returned by value with a bool member, `const vec3 &`
   reference parameters, struct members passed by reference to `warpSum(vec3 &)`.
10. Pointer arithmetic and casts: `isect_offsets += image_id * ...`, same for `render_alphas`, `last_ids`,
    `v_render_colors`, `v_render_alphas`, `backgrounds` (per-image bases); `(float *)(ret2) + 3 * g` and casts of
    `vec2 *` / `vec3 *` outputs to `float *`; a thread array passed as `float *val` to `warpSum`.
11. Null-pointer tests: `backgrounds != nullptr`, `masks != nullptr && !masks[tile_id]` (early `return`),
    `v_means2d_abs != nullptr` (const local null pointers and a buffer parameter compared to null).
12. Integer types: `int64_t` buffer (`isect_offsets`) and int64 locals / loop counter `b`, `int32_t` buffers
    (`flatten_ids`, `last_ids`) and `int32_t` held in shared memory, `uint32_t` arithmetic, comparisons of int64
    with uint32 (`remaining < block_size`).
13. Thread-private arrays with brace initializers (`float buffer[3] = {0.f}`, `float v_rgb_local[3] = {0.f}`),
    `v_render_c[3]` filled in a loop.
14. Index conditions mixing block and lane: `inside = (i < image_height && j < image_width)` with
    `i = block_index.y * tile_size + thread_index().y`; `pix_id = min(..., image_width * image_height - 1)`;
    `(float)j + 0.5f` (int-to-float of a position).
16. Index element width at launch: the kernel's `const int64_t *isect_offsets` (as upstream) is fed by Lemma's
    launcher, which runs only float and int (32-bit) buffers, so an actual run would read int32 memory through
    an int64 pointer. The reader needs int64 index buffers (and the launcher an int64 upload), or a declared
    element type per buffer; the spec side is unaffected (an index input is a natural).
17. Launch grammar: `// lemma: launch ... block N` has one block dimension and no dynamic shared memory field.
    Upstream launches threads {8, 8, 1} with 2560 B of dynamic smem, and the kernel reads the 2-D layout through
    `block.thread_index().x / .y` (i = row, j = column, and `tiled_partition<32>` takes lanes row-major over
    y, x). Under the 1-D `block 64` line, thread_index().y would be 0 and .x would run 0..63, which is a
    different pixel mapping; the line must gain `block 8 8` (and a smem size) for the launch to be faithful.
15. Claim / prover: the scatter (sum over every pixel and intersection with `flatten_ids[j] == g`) against warp
    sums plus atomics; real step-encoded comparisons in the spec against integer comparisons in the kernel;
    float32 literals (`0.99f`, `1.f / 255.f`, `1e-6f`).

## NVRTC

`python benchmarks/production/nvrtc_check.py benchmarks/production/gsplat-raster-bwd/kernel.cu`: **ok** with
`--std=c++14` (no `"std"` key needed). Before this change NVRTC rejected the text with
`kernel.cu(45): catastrophic error: cannot open source file "cstdint"`. Scaffolding changes, nothing else:

- `#include <cstdint>` removed (host header). Added `typedef int int32_t;`, `typedef unsigned int uint32_t;`,
  `typedef long long int64_t;`.
- The port's declarations of CUDA builtins deleted: the `#define __restrict__ __restrict` macro and `__expf(float)`,
  `min(float, float)`, `min(unsigned int, unsigned int)`, `abs(float)`, `atomicAdd_system(float*, float)` are NVRTC's
  own.
- The stub `namespace cooperative_groups { class thread_block ...; thread_block_tile; tiled_partition; plus; greater;
  reduce }`, all declarations with no bodies (a call of nothing), deleted and replaced by the real
  `#include <cooperative_groups.h>` and `#include <cooperative_groups/reduce.h>`, the headers upstream includes
  (`cg::this_thread_block`, `cg::tiled_partition`, `cg::thread_block_tile`, `cg::reduce`, `cg::plus`, `cg::greater`
  are the real ones). `namespace cg = cooperative_groups;` is as upstream.
- Kept: the `namespace glm { template <> struct vec<2, float> { float x, y; }; template <> struct vec<3, float> {
  float x, y, z; }; }` data-only declarations. GLM is not in the CUDA toolkit or CCCL, and the kernel reads only the
  `.x`, `.y`, `.z` members (no GLM function is called), so this declares layout, not a call of nothing.
