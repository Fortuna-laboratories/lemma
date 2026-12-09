// torchvision torchvision/csrc/ops/cuda/deform_conv2d_kernel.cu @ 4174d08e42fb04453a373a1208bb086913347adf,
// lines 122-234 (bilinear_interpolate<scalar_t, index_t> and deformable_im2col_kernel<scalar_t, index_t>),
// as launched by deformable_im2col (lines 316-386) through launch_deformable_im2col_kernel
// (lines 240-314) from deform_conv2d_forward_kernel (lines 1266-1491), instantiated for
// scalar_t = float (THO_DISPATCH_V2 over AT_FLOATING_TYPES + Half) and index_t = int
// (use_64bits_indexing = false: every count is far below 2^31).
// Runtime configuration: batch 2 (n_parallel_imgs = 2), 2 input channels, 3 x 3 image,
// 3 x 3 kernel, stride 1, padding 1, dilation 1, 2 offset groups, use_mask = true (DCNv2).
// Macro inlined at the same commit from torchvision/csrc/ops/cuda/cuda_helpers.h (lines 21-23).
// See NOTES.md for every change.
//
// Upstream launch: num_kernels = n_in_channels * out_h * out_w * parallel_imgs = 2 * 3 * 3 * 2 = 36,
//   threads = GET_THREADS() = 512, blocks = min(maxGridDimX, ceil(36 / 512)) = 1, no dynamic smem.
//
// lemma: shape input 2 2 3 3
// lemma: shape offset 2 36 3 3
// lemma: shape mask 2 18 3 3
// lemma: shape ret 18 18
// lemma: launch deformable_im2col_kernel grid 1 block 512

#define CUDA_1D_KERNEL_LOOP_T(i, n, index_t)                         \
  for (index_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < (n); \
       i += (blockDim.x * gridDim.x))

__device__ float bilinear_interpolate(
    const float* in,
    int height,
    int width,
    float h,
    float w) {
  if (h <= -1 || height <= h || w <= -1 || width <= w) {
    return 0;
  }

  int h_low = floor(h);
  int w_low = floor(w);
  int h_high = h_low + 1;
  int w_high = w_low + 1;

  float lh = h - h_low;
  float lw = w - w_low;
  float hh = 1 - lh, hw = 1 - lw;

  float v1 = 0;
  if (h_low >= 0 && w_low >= 0)
    v1 = in[h_low * width + w_low];
  float v2 = 0;
  if (h_low >= 0 && w_high <= width - 1)
    v2 = in[h_low * width + w_high];
  float v3 = 0;
  if (h_high <= height - 1 && w_low >= 0)
    v3 = in[h_high * width + w_low];
  float v4 = 0;
  if (h_high <= height - 1 && w_high <= width - 1)
    v4 = in[h_high * width + w_high];

  float w1 = hh * hw, w2 = hh * lw, w3 = lh * hw, w4 = lh * lw;

  float val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);
  return val;
}

__global__ void deformable_im2col_kernel(
    const float* input,
    const float* offset,
    const float* mask,
    float* ret) {
  const int n = 36;
  const int height = 3;
  const int width = 3;
  const int weight_h = 3;
  const int weight_w = 3;
  const int pad_h = 1;
  const int pad_w = 1;
  const int stride_h = 1;
  const int stride_w = 1;
  const int dilation_h = 1;
  const int dilation_w = 1;
  const int batch_sz = 2;
  const int n_in_channels = 2;
  const int n_offset_grps = 2;
  const int out_h = 3;
  const int out_w = 3;
  const bool use_mask = true;

  CUDA_1D_KERNEL_LOOP_T(index, n, int) {
    const int out_x = index % out_w;
    const int out_y = (index / out_w) % out_h;
    const int out_b = (index / (out_w * out_h)) % batch_sz;
    const int in_c = index / (out_w * out_h * batch_sz);
    const int out_c = in_c * weight_h * weight_w;

    int c_per_offset_grp = n_in_channels / n_offset_grps;
    const int grp_idx = in_c / c_per_offset_grp;

    ret +=
        (out_c * (batch_sz * out_h * out_w) + out_b * (out_h * out_w) +
         out_y * out_w + out_x);

    input +=
        (out_b * (n_in_channels * height * width) + in_c * (height * width));

    offset += (out_b * n_offset_grps + grp_idx) * 2 * weight_h * weight_w *
        out_h * out_w;

    if (use_mask) {
      mask += (out_b * n_offset_grps + grp_idx) * weight_h * weight_w *
          out_h * out_w;
    }

    for (int i = 0; i < weight_h; ++i) {
      for (int j = 0; j < weight_w; ++j) {
        const int mask_idx = i * weight_w + j;
        const int offset_idx = 2 * mask_idx;

        float mask_value = 1;
        if (use_mask) {
          mask_value =
              mask[mask_idx * (out_h * out_w) + out_y * out_w + out_x];
        }

        const float offset_h =
            offset[offset_idx * (out_h * out_w) + out_y * out_w + out_x];
        const float offset_w = offset
            [(offset_idx + 1) * (out_h * out_w) + out_y * out_w + out_x];
        const float y =
            (out_y * stride_h - pad_h) + i * dilation_h + offset_h;
        const float x =
            (out_x * stride_w - pad_w) + j * dilation_w + offset_w;
        *ret =
            mask_value * bilinear_interpolate(input, height, width, y, x);
        ret += batch_sz * out_h * out_w;
      }
    }
  }
}
