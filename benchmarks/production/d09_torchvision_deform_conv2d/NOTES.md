# d09_torchvision_deform_conv2d: torchvision `deform_conv2d` forward, sampling kernel (CUDA)

## Provenance

Pinned commit: pytorch/vision @ 4174d08e42fb04453a373a1208bb086913347adf (BSD-3-Clause; the file
header also carries the Caffe BSD-2 notice and Microsoft 2018 MIT notice).

| upstream file | lines | used for |
|---|---|---|
| torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu | 122-159 | `bilinear_interpolate<scalar_t, index_t>` (copied verbatim, instantiated) |
| torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu | 161-234 | `deformable_im2col_kernel<scalar_t, index_t>` (copied verbatim apart from the changes below) |
| torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu | 104-120 | `GET_THREADS()` = 512 (non-HIP), `GET_BLOCKS` = min(maxGridDimX, ceil(N / 512)) |
| torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu | 240-314 | `launch_deformable_im2col_kernel`: `<scalar_t, int64_t>` if use_64bits_indexing else `<scalar_t, int>`, `<<<blocks, threads, 0, stream>>>` |
| torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu | 316-386 | host `deformable_im2col`: num_kernels = n_in_channels * out_h * out_w * parallel_imgs; 64-bit indexing only past 2^31; `THO_DISPATCH_V2(..., AT_EXPAND(AT_FLOATING_TYPES), Half)` |
| torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu | 394-401, 1266-1491 | `get_greatest_divisor_below_bound`, `deform_conv2d_forward_kernel`: n_parallel_imgs = greatest divisor of batch <= 32; one `deformable_im2col` per chunk of n_parallel_imgs images into `columns` [C*KH*KW, n_parallel_imgs*OH*OW]; the rest (mm_out per weight group, transpose, copy_, bias add) is torch library calls, not CUDA in this file |
| torchvision/csrc/ops/cuda/cuda_helpers.h | 21-23 | `CUDA_1D_KERNEL_LOOP_T` macro (copied verbatim as a `#define`) |
| test/test_ops.py (TestDeformConv.expected_fn), torchvision/ops/deform_conv.py | - | the op's definition, used to write the spec |

Raw copies are in the scratchpad (`upstream/d09_torchvision_deform_conv2d/`), not in the repo.

## What the kernel computes

`deformable_im2col_kernel` is the only CUDA kernel the forward op launches. One thread per
(in_c, out_b, out_y, out_x) in a grid-stride loop (`CUDA_1D_KERNEL_LOOP_T`). The thread moves its
four pointer parameters to its column row, image plane, offset group and mask group, then for
each kernel tap (i, j) reads the (dy, dx) offset and the mask value, samples the input plane at
(out_y * stride_h - pad_h + i * dilation_h + dy, out_x * stride_w - pad_w + j * dilation_w + dx)
with `bilinear_interpolate` (0 if outside (-1, H) x (-1, W), otherwise the four corners
floor/floor+1 with each corner outside the image reading 0), multiplies by the mask, stores it
through `*columns_ptr` and bumps `columns_ptr` by one column row (batch_sz * out_h * out_w).

The forward's weight GEMM and bias are host-side torch calls (`stable_helpers::mm_out`,
`transpose`, `copy_`, `add`), so the benchmark's spec is the column buffer this kernel writes,
exactly the tensor `columns` upstream allocates.

The README's "atomics" blocker belongs to the backward kernels in the same file
(`deformable_col2im_kernel` uses `fastAtomicAdd` at line 474), which the forward does not
launch; they are outside the pinned range (L122-L234) and not ported.

## Instantiation

`scalar_t = float` (fp32 is dispatched through AT_FLOATING_TYPES and preferred), `index_t = int`
(the host picks int64_t only when num_kernels or the column count exceeds 2^31 - 1). Runtime
configuration: 3 x 3 kernel, stride 1, padding 1, dilation 1 (the standard DCN layer
configuration, e.g. torchvision's test_ops and mmdet DCNv2 3x3 layers), n_offset_grps = 2, and
use_mask = true (DCNv2; torchvision.ops.deform_conv2d passes use_mask = mask is not None).
use_mask = true is chosen so that the `if (use_mask)` arms run and the mask is a real input; with
use_mask = false the same text runs with a constant mask of 1.

## Shapes

input [2, 2, 3, 3] (batch 2, C = 2, H = W = 3), offset [2, 36, 3, 3] (G * 2 * KH * KW = 36),
mask [2, 18, 3, 3] (G * KH * KW = 18); OH = OW = (3 + 2 - 3) / 1 + 1 = 3. n_parallel_imgs =
greatest divisor of 2 below 32 = 2, so one chunk covers the whole batch and the kernel's
batch_sz = 2. Output `ret` = columns [18, 18] = [C * KH * KW, B * OH * OW].
num_kernels = 2 * 3 * 3 * 2 = 36; upstream launch: threads 512, blocks = min(maxGridDimX,
ceil(36 / 512)) = 1, no dynamic shared memory (`// lemma: launch deformable_im2col_kernel grid 1
block 512`). Two images, two channels in two offset groups (c_per_offset_grp = 1, so grp_idx
takes both values), every tap, and offsets drawn in [-2.5, 2.5) (spec.py `OFFSET`) so samples
fall inside, on the border (some corners outside) and fully outside (early return) of the 3 x 3
image. Upstream launches more than one block only past 512 threads; that structure is the same
grid-stride loop. (The offset values are an input; the proof would be for all offsets.)

## Flattening changes (each checkable against upstream lines 122-234)

1. [rule 1] Dropped both `template <typename scalar_t, typename index_t>` headers;
   `scalar_t` -> `float`, `index_t` -> `int` everywhere (parameter, local and
   `CUDA_1D_KERNEL_LOOP_T(index, n, index_t)` -> `CUDA_1D_KERNEL_LOOP_T(index, n, int)`). The call
   `bilinear_interpolate(input_ptr, ...)` was template-deduced upstream; unchanged apart from the
   rename in 3.
2. [rule 2] Copied `CUDA_1D_KERNEL_LOOP_T` from cuda_helpers.h (lines 21-23) verbatim as a
   `#define` (with its backslash line continuations). `bilinear_interpolate` is kept as a
   `__device__` function with its body verbatim.
3. [rule 3] Renamed pointer parameters to spec buffer names: `input_ptr` -> `input`,
   `offset_ptr` -> `offset`, `mask_ptr` -> `mask`, `columns_ptr` -> `ret` (the spec's output),
   in the parameter list and every use (`ret += ...`, `*ret = ...`, `input += ...`,
   `offset += ...`, `mask += ...`, `mask[...]`, `offset[...]`, `offset\n [...]`,
   `bilinear_interpolate(input, ...)`). The parameter order is now input, offset, mask, ret
   (upstream: n, input_ptr, offset_ptr, mask_ptr, scalars..., use_mask, columns_ptr).
4. [rule 3] Scalar parameters moved to const locals with the same names and the values of the
   chosen configuration, at the top of the kernel body: `const int n = 36`, `height = 3`,
   `width = 3`, `weight_h = 3`, `weight_w = 3`, `pad_h = 1`, `pad_w = 1`, `stride_h = 1`,
   `stride_w = 1`, `dilation_h = 1`, `dilation_w = 1`, `batch_sz = 2`, `n_in_channels = 2`,
   `n_offset_grps = 2`, `out_h = 3`, `out_w = 3`, `const bool use_mask = true`. Both
   `if (use_mask)` statements are kept verbatim.
5. [rule 5] Dropped `namespace vision { namespace ops { namespace {`, includes, host code
   (GET_THREADS/GET_BLOCKS, launchers, dispatch), and the backward kernels.
6. [rule 4] Added `// lemma: shape` lines (input 2 2 3 3, offset 2 36 3 3, mask 2 18 3 3,
   ret 18 18) and the launch line.

Nothing else changed: arithmetic, the grid-stride loop, index decomposition, pointer bumps,
early return, `floor` calls (float -> int), int-literal comparisons (`h <= -1`), the four
guarded corner reads, `float v1 = 0` style initialisations, and the `*ret = ...; ret += ...`
store are as upstream.

## Spec (spec.py)

From the op's definition (torchvision.ops.deform_conv2d docs, DCNv1/v2 papers and the
reference `expected_fn` in torchvision's test_ops.py), not from the kernel:
`columns[(c*KH+i)*KW+j, (b*OH+oy)*OW+ox] = mask[b, g*KH*KW + k, oy, ox] *
bilinear(input[b, c], oy*SH - PH + i*DH + offset[b, g*2*KH*KW + 2k, oy, ox],
ox*SW - PW + j*DW + offset[b, g*2*KH*KW + 2k + 1, oy, ox])` with k = i*KW + j and
g = c // (C / G). Bilinear interpolation with zero padding is written densely over the reals as
`sum_{h,w} img[h, w] * tent(y - h) * tent(x - w)`, `tent(d) = relu(1 - |d|)`, which equals the
corner-gather form with its per-corner bounds and its early return exactly (rows outside the
image are absent from the sum; y <= -1 or y >= H leaves every in-image row at distance >= 1).
The 6-axis result [C, KH, KW, B, OH, OW] is flattened to [18, 18] as upstream allocates columns.

Numerical check (scratch script, not in the repo): the spec evaluated by Lemma's interpreter vs a
line-by-line NumPy transliteration of the flattened CUDA, on 30 random cases (offsets in [-3, 3),
every third case rounded to multiples of 0.5 so samples hit integer coordinates / tent kinks and
the boundary values -1 and H exactly; random input and mask): max abs difference 2.4e-7 (fp32
rounding).

### Spec gaps
- No real -> index conversion: `floor(h)` used as a gather address (data-dependent corner
  reads). The spec uses a dense tent-weighted sum over all H x W pixels instead, equal over the
  reals but O(H * W) per sample instead of 4 reads.
- No index -> real conversion: oy, ox, i, j, h, w as reals are written `sum[k: i] 1`.
- |d| is written as a 1-term max of (d, -d); nothing else is missing. The full op's GEMM + bias
  is expressible but is host-side torch calls, not part of the pinned CUDA, so it is not in the
  spec.

## Baseline verdict

`python benchmarks/production/run.py d09_torchvision_deform_conv2d -v --timeout 300`:
**refused, 0.2 s, stage front-end**. First failure:
`candidate rejected by the front-end: no backslashes (line continuations)`
(the `CUDA_1D_KERNEL_LOOP_T` macro copied from cuda_helpers.h).

## Blockers (whole kernel)

Probed in scratch copies (never in kernel.cu) by stubbing out each blocker in turn; each line
gives the refusal it produced. With all of them stubbed the stub reached the prover (`bend
rejected the proof of eq_ret`, meaningless for the stub), so this is the complete front-end list
for this text.

1. Function-like macro with line continuations (`#define CUDA_1D_KERNEL_LOOP_T(i, n, index_t) \`):
   `no backslashes (line continuations)`. Front-end screen (first failure). With the macro
   expanded by hand the grid-stride loop is read.
2. `floor(h)`, `floor(w)` (CUDA math overload; also `floorf`): `use of undeclared identifier
   'floor'`. Front-end needs CUDA's math declarations, and then:
3. `int h_low = floor(h);` (float -> int of a computed real) used as gather addresses
   `in[h_low * width + w_low]` etc., and back as reals in `h - h_low`: `unsupported conversion
   FloatingToIntegral from float to int`. Data-dependent addresses from a real (README's
   "addresses read from data"); the guards `h_low >= 0`, `w_high <= width - 1` are conditions on
   a data-dependent int around those reads (`float v1 = 0; if (...) v1 = in[...]`). Lemma's core
   has no floor / real -> index; the lifter would need it plus a law relating the 4-corner
   gather to the dense tent form.
4. `const bool use_mask = true;` with `if (use_mask) {...}`: `unsupported type for use_mask`.
   Lifter needs bool constants (with `const int` the uniform branch is read).
5. Pointer parameters moved in place: `*ret = ...` (`unsupported unary operator * on float*`),
   `ret += ...`, `input += ...`, `offset += ...`, `mask += ...` (`unsupported assignment to
   ret`). Lifter needs pointer-valued locals/parameters that are reassigned (per-thread base
   offset) and dereference `*p`.
6. `ret += batch_sz * out_h * out_w;` inside the (i, j) tap loops: an output pointer carried
   across loop iterations (`the integer ro is changed inside a loop around stores or under a
   condition on the thread`, probed with an int offset in place of the pointer). Lifter needs
   induction of a carried address (ro = ro0 + (i * KW + j) * step).
7. `(out_y * stride_h - pad_h)`, `(out_x * stride_w - pad_w)`: `a subtraction may go below zero`
   (signed int arithmetic that is negative at the border; Lemma integers are naturals).
8. `... + i * dilation_h + offset_h`: thread-/loop-derived int converted to float (`only a
   constant integer is converted to float`). Lifter needs index -> real conversion.
9. In `bilinear_interpolate`: `h <= -1` (int literal -1 against a float: `integers are naturals:
   no unary minus`), `height <= h` (int parameter vs float), and the early `return 0;` under a
   float condition (`a branch on a float value is written as a conditional expression`). Lifter
   needs float comparisons with int operands and an early return under a data-dependent float
   condition (step-weighted select).

None of: warp shuffles, shared memory, atomics, reductions. The atomics named in the README are
in the backward `deformable_col2im_kernel` (fastAtomicAdd), not in this forward kernel.
