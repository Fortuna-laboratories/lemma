# d08_torchvision_roi_align_fwd: torchvision `roi_align` forward (CUDA)

## Provenance

Pinned commit: pytorch/vision @ 4174d08e42fb04453a373a1208bb086913347adf (BSD-3-Clause).

| upstream file | lines | used for |
|---|---|---|
| torchvision/csrc/ops/cuda/roi_align_kernel.cu | 25-77 | `bilinear_interpolate<T>` (copied verbatim, instantiated) |
| torchvision/csrc/ops/cuda/roi_align_kernel.cu | 79-154 | `roi_align_forward_kernel_impl<T>` (copied verbatim apart from the changes below) |
| torchvision/csrc/ops/cuda/roi_align_kernel.cu | 345-378 | `launch_roi_align_forward_kernel_impl` (passes `double spatial_scale`, converted to `const T`) |
| torchvision/csrc/ops/cuda/roi_align_kernel.cu | 422-492 | host launcher `roi_align_forward_kernel`: grid = min(ceil_div(output_size, 512), 4096), block 512, no dynamic smem; `THO_DISPATCH_V2(..., AT_EXPAND(AT_FLOATING_TYPES), Half)` (float, double, half) |
| torchvision/csrc/ops/cuda/cuda_helpers.h | 21-25 | `CUDA_1D_KERNEL_LOOP_T` / `CUDA_1D_KERNEL_LOOP` macros (copied verbatim as `#define`s) |
| torchvision/ops/roi_align.py | 35-201 | pure-PyTorch reference `_roi_align` / `_bilinear_interpolate`, used to write the spec |
| torchvision/models/detection/mask_rcnn.py | 218 | `MultiScaleRoIAlign(..., sampling_ratio=2)`: the configuration chosen |

Raw copies are in the scratchpad (`upstream/d08_torchvision_roi_align_fwd/`), not in the repo.

## What the kernel computes

One thread per output element (n, c, ph, pw) in a grid-stride loop. For roi n it reads the batch
index `(int)rois[n, 0]` and the box, scales it, forces malformed boxes to at least 1 x 1
(`aligned = false`), splits it into pooled_height x pooled_width bins and averages
`roi_bin_grid_h x roi_bin_grid_w` bilinear samples per bin (sampling_ratio, or
ceil(roi_size / pooled) when sampling_ratio <= 0). `bilinear_interpolate` returns 0 for a sample
outside [-1, H] x [-1, W], clamps the coordinates to [0, H-1] x [0, W-1], truncates them to
integer corners and gathers the four neighbours from the selected image/channel plane.

## Instantiation

`T = float` (fp32 is dispatched through AT_FLOATING_TYPES and preferred). Runtime config:
spatial_scale = 0.5, pooled_height = pooled_width = 2, sampling_ratio = 2, aligned = false: the
Mask R-CNN `MultiScaleRoIAlign(sampling_ratio=2)` configuration (aligned defaults to False there
and in `torchvision.ops.roi_align`). sampling_ratio > 0 is chosen because the adaptive case
(`ceil(roi_height / pooled_height)` as a loop bound) cannot be expressed in the spec (see gaps);
the kernel text is identical for both, only the constant differs.

## Shapes

input [2, 2, 5, 5] (N = 2 images, C = 2, H = W = 5); rois [3, 5] traced with fixed values
(spec.py `ROIS`): roi 0 on image 0 inside the map; roi 1 on image 1 sticking out on every side
(samples below -1 / above 5 give 0, samples in [-1, 0] and [4, 5] are clamped, exercising every
branch of `bilinear_interpolate`); roi 2 on image 1 smaller than one feature pixel (forced to
1 x 1). Output `ret` [3, 2, 2, 2], nthreads = output_size = 24. Upstream launch for that size:
grid = min(ceil_div(24, 512), 4096) = 1, block 512 (`// lemma: launch roi_align_forward_kernel_impl
grid 1 block 512`). Upstream launches more than one block only past 512 outputs; the grid-stride
loop then still runs once per thread until 4096 * 512 outputs. Two images and three rois exercise
both batch rows and every roi case; 2 x 2 bins with 2 x 2 samples populate every (ph, pw, iy, ix).
(Note the spec's rois values are an input: the proof would be for all rois, the fixed values only
matter for the traced call.)

## Flattening changes (each checkable against upstream lines 25-154)

1. [rule 1] Dropped both `template <typename T>` headers; `T` -> `float` everywhere (parameter
   and local types, `(T)y_low`, `(T)x_low`, `(T)0.5`, `(T)0.0`, `(T)1.`, `static_cast<T>(...)`).
   The call `bilinear_interpolate(offset_input, ...)` was template-deduced upstream; unchanged.
2. [rule 2] Copied `CUDA_1D_KERNEL_LOOP_T` and `CUDA_1D_KERNEL_LOOP` from cuda_helpers.h
   (lines 21-25) verbatim as `#define`s (including the backslash line continuations).
3. [rule 3] Renamed parameter `output` -> `ret` (the spec's output). `input`, `rois` keep their
   names.
4. [rule 3] Scalar parameters moved to const locals with the same names and types and the values
   of the chosen configuration: `const int nthreads = 24`, `const float spatial_scale = 0.5f`
   (upstream `const T`, passed a double 0.5), `const int channels = 2`, `height = 5`,
   `width = 5`, `pooled_height = 2`, `pooled_width = 2`, `sampling_ratio = 2`,
   `const bool aligned = false`. The `aligned ? ... : ...`, `if (!aligned)` and the
   `sampling_ratio > 0 ? ... : ceil(...)` selects are kept verbatim (no branch dropped).
5. [rule 5] Dropped the surrounding `namespace vision { namespace ops { namespace {` (outside the
   pinned range), includes, `using torch::stable::Tensor`, and the host code. The backward
   kernel and its helper (lines 156-343) are not launched by the forward op and are not included.
6. [rule 4] Added `// lemma: shape` lines (input 2 2 5 5, rois 3 5, ret 3 2 2 2) and the launch
   line above.

Nothing else changed: arithmetic, the grid-stride loop, the index decomposition, the early
return, the float->int truncations, the chained assignments, the uninitialised `y_high`/`x_high`,
the gathers, `max`/`ceil` overload calls and double literals are as upstream.

## Spec (spec.py)

From the op's definition (torchvision.ops.roi_align docs and the pure-PyTorch reference
`_roi_align`), not from the kernel: for each roi, scaled box, size max(., 1), bins of size/2,
2 x 2 samples per bin at (p + (s + 0.5) / 2) * bin, each sample bilinearly interpolated with
zero outside [-1, H] x [-1, W] and coordinates clamped to the map, averaged over the 4 samples.
The bilinear interpolation is written densely over the reals as
`sum_{h,w} img[h, w] * tent(clamp(y) - h) * tent(clamp(x) - w)` with `tent(d) = relu(1 - |d|)`,
which equals the corner-gather form exactly (only floor(yc) and floor(yc) + 1 get nonzero
weight, 1 - frac and frac; yc = H - 1 gives weight 1 on row H - 1). The image row is selected by
`bsel[n, b] = [b <= v < b + 1] + [b == 0] * [-1 < v < 0]` with v = rois[n, 0] and
`[b == 0] = relu(1 - b)`: C's float -> int conversion truncates toward zero, so row 0 takes the
open interval (-1, 1) and each row b >= 1 takes [b, b + 1).

Numerical check (scratch script, not in the repo): the spec evaluated by Lemma's interpreter vs a
line-by-line NumPy transliteration of the CUDA kernel, on 41 random cases (random rois in
[-6, 16] including integer-valued boxes that hit the tent kinks exactly, random batch indices,
random inputs) plus the traced rois: max abs difference 1.2e-7 (fp32 rounding). After the review
fix to the batch selector, a second check (30 cases with rois[:, 0] drawn from
{-0.9, -0.5, -0.01, 0, 0.4, 0.99, 1, 1.7}) gave max abs difference 2.4e-7.

### Spec gaps
- No real -> index conversion: `int roi_batch_ind = offset_rois[0]` (float truncated to an
  address) and `(int)y`, `(int)x` (truncation to gather corners) cannot be written. The spec
  uses a dense indicator over all batch rows and a dense tent-weighted sum over all H x W pixels
  instead, equal over the reals but O(B * H * W) per sample instead of 4 reads.
- The batch indicator equals C truncation for every v = rois[n, 0] in (-1, B). For v <= -1 or
  v >= B the kernel reads out of bounds, and no spec can match that. The precondition
  "rois[:, 0] is in (-1, N)" (in practice an integer in [0, N)) cannot be stated.
- No index -> real conversion: ph, pw, iy, ix, h, b as reals are written `sum[k: i] 1`.
- Comparisons y < -1, y > H are written with step(); clamps and max(size, 1) with Max.
- Adaptive sampling (sampling_ratio <= 0, the op's default): roi_bin_grid = ceil(roi_size /
  pooled) is a data-dependent loop bound and count. Lemma has no ceil of a real and no sum with a
  real-derived length, so only sampling_ratio > 0 is specified.
- aligned = True is expressible (offset 0.5, no max); not chosen.

## Review fixes

- must_fix (accepted, applied to spec.py): upstream line 101 is `int roi_batch_ind = offset_rois[0];`,
  a float -> int conversion that truncates toward zero, so any rois[n, 0] in (-1, 0) selects
  batch 0, an in-bounds read with a defined result. The old selector `[b <= v < b + 1]` gave all
  zeros there. Row 0 now covers (-1, 1) through the added term `relu(1 - b) * step(v + 1) * step(-v)`.
  The docstring and the spec-gap text no longer claim that every negative index reads out of bounds.
  kernel.cu is unchanged.
- Missed blockers from the review (accepted, added as blockers 15 and 16 below).

## Baseline verdict

`python benchmarks/production/run.py d08_torchvision_roi_align_fwd -v --timeout 300`:
**refused, 0.1 s, stage front-end** (rerun after the review fix: refused, 0.2 s, same stage and
same message). First failure:
`candidate rejected by the front-end: no backslashes (line continuations)`
(the `CUDA_1D_KERNEL_LOOP_T` macro copied from cuda_helpers.h).

## Blockers (whole kernel)

Probed in scratch copies (never in kernel.cu) by removing each blocker in turn; each line gives
the refusal it produced. After all of them were stubbed out the stubbed kernel reached the
prover (`eq_ret: proof search budget exceeded`, meaningless for the stub), so the list below is
the complete front-end list for this kernel text.

1. Function-like macros with line continuations (`#define CUDA_1D_KERNEL_LOOP_T(i, n, index_t) \`
   and `#define CUDA_1D_KERNEL_LOOP(i, n) ...`): `no backslashes (line continuations)`, and the
   screen accepts only object-like `#define NAME value`. Front-end (first failure). With the
   macro expanded by hand the grid-stride loop itself is read.
2. (Not a kernel blocker; porting note.) The screen also scans comments: an apostrophe in my own
   header comment gave `no character literals`; the header text was reworded. Upstream's own
   comments in the copied range contain no quote characters.
3. CUDA overloaded `max(float, float)` / `max(int, int)` and `ceil(float)` (double-named math
   overloads from CUDA's math headers): `use of undeclared identifier 'max'`, then `'ceilf'`
   undeclared as well. Front-end must declare CUDA's overloaded math functions (`max`, `min`,
   `ceil`, and read `max(roi_width, 1.f)` as a maximum; `max(int, int)` on constants).
4. `const bool aligned = false;` plus `aligned ? (float)0.5 : (float)0.0` and `if (!aligned)`:
   `unsupported type for aligned`. Lifter needs bool constants and uniform branches on them.
5. `(sampling_ratio > 0) ? sampling_ratio : ceil(roi_height / pooled_height)`: an int select on
   a constant condition whose dead arm is a float ceil converted to int (FloatingToIntegral).
   Needs constant folding of the uniform condition (dead arm never evaluated).
6. `int roi_batch_ind = offset_rois[0];` (float -> int truncation of a data value) used in the
   address `input + (roi_batch_ind * channels + c) * height * width`:
   `unsupported conversion FloatingToIntegral from float to int`. Data-dependent address from a
   real; Lemma's core has index reads only from integer buffers (IRead), no real -> index.
7. `ph * bin_size_h`, `pw * bin_size_w` (thread-derived int times float) and
   `static_cast<float>(iy + .5f)`, `static_cast<float>(ix + .5f)` (loop counter -> float):
   `only a constant integer is converted to float`. Lifter needs index -> real conversion (the
   core would express it as `sum[k: i] 1`, which the prover would then need to relate).
8. `int y_low = (int)y; int x_low = (int)x;` in `bilinear_interpolate`: FloatingToIntegral of a
   computed real, used as gather addresses `input[y_low * width + x_low]` etc. and as reals in
   `y - y_low`, `(float)y_low` (data-dependent int -> float). This is the README's
   "addresses read from data" blocker: a gather whose index is floor of a real.
9. `y_high = y_low = height - 1;` (chained assignment): `unsupported operator =`.
10. Early return under a compound float condition:
    `if (y < -1.0 || y > height || x < -1.0 || x > width) { return 0; }` (float/double and
    float/int comparisons joined by `||`, `return 0` int -> float, return not in last statement).
11. Float branches that assign: `if (y <= 0) y = 0;` (parameter reassigned):
    `a branch on a float value is written as a conditional expression`.
12. Data-dependent integer branches `if (y_low >= height - 1) { ... } else { y_high = y_low + 1; }`
    (y_low derived from data) assigning ints and a float.
13. Locals declared without a value and assigned in both arms (`int y_high; int x_high;`):
    `y_high is read before it has a value` (no definite-assignment analysis through if/else).
14. Prover/claim: even with all of the above read, the candidate is a 4-corner gather at
    floor(clamp(y)) with weights (1 - frac, frac) under a validity guard, while the spec is the
    dense tent sum; equality needs a lemma "gather at floor = sum_h img[h] * relu(1 - |yc - h|)"
    (piecewise over the reals with floor) plus the guard/step correspondence, and the batch
    gather vs the dense `bsel` indicator. Spec gap and prover gap together.
15. Implicit integral -> floating conversions of non-literal ints, beyond those in 7:
    `const float count = max(roi_bin_grid_h * roi_bin_grid_w, 1);` (an int `max` of a product
    of locals, implicitly converted to float, then used as the divisor in `output_val /= count`),
    and `y > height` / `x > width` in `bilinear_interpolate` (float compared with an int
    parameter, so `height` and `width` are implicitly converted to float). The lifter has to read
    int locals and parameters as reals (constant-folded here, since all of them are constants).
16. `bilinear_interpolate` takes an unused `int index` parameter (debug only) and is passed the
    grid-stride loop variable. The reader has to accept and ignore an unused parameter. This is
    probably already handled; it is listed so the inventory is complete.

