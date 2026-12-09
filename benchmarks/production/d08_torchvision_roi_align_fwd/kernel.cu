// torchvision torchvision/csrc/ops/cuda/roi_align_kernel.cu @ 4174d08e42fb04453a373a1208bb086913347adf,
// lines 25-154 (bilinear_interpolate<T> and roi_align_forward_kernel_impl<T>), as launched by
// roi_align_forward_kernel (lines 422-492) through launch_roi_align_forward_kernel_impl
// (lines 349-378), instantiated for T = float (THO_DISPATCH_V2 over AT_FLOATING_TYPES + Half).
// Runtime configuration: spatial_scale = 0.5, pooled 2 x 2, sampling_ratio = 2, aligned = false
// (the Mask R-CNN MultiScaleRoIAlign configuration: sampling_ratio = 2, aligned = False).
// Macro inlined at the same commit from torchvision/csrc/ops/cuda/cuda_helpers.h (lines 21-25).
// See NOTES.md for every change.
//
// Upstream launch: output_size = 3 * 2 * 2 * 2 = 24,
//   grid = min(ceil_div(24, 512), 4096) = 1, block = 512, no dynamic shared memory.
//
// lemma: shape input 2 2 5 5
// lemma: shape rois 3 5
// lemma: shape ret 3 2 2 2
// lemma: launch roi_align_forward_kernel_impl grid 1 block 512

#define CUDA_1D_KERNEL_LOOP_T(i, n, index_t)                         \
  for (index_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < (n); \
       i += (blockDim.x * gridDim.x))

#define CUDA_1D_KERNEL_LOOP(i, n) CUDA_1D_KERNEL_LOOP_T(i, n, int)

__device__ float bilinear_interpolate(
    const float* input,
    int height,
    int width,
    float y,
    float x,
    int index /* index for debug only*/) {
  // deal with cases that inverse elements are out of feature map boundary
  if (y < -1.0 || y > height || x < -1.0 || x > width) {
    // empty
    return 0;
  }

  if (y <= 0)
    y = 0;
  if (x <= 0)
    x = 0;

  int y_low = (int)y;
  int x_low = (int)x;
  int y_high;
  int x_high;

  if (y_low >= height - 1) {
    y_high = y_low = height - 1;
    y = (float)y_low;
  } else {
    y_high = y_low + 1;
  }

  if (x_low >= width - 1) {
    x_high = x_low = width - 1;
    x = (float)x_low;
  } else {
    x_high = x_low + 1;
  }

  float ly = y - y_low;
  float lx = x - x_low;
  float hy = 1. - ly, hx = 1. - lx;

  // do bilinear interpolation
  float v1 = input[y_low * width + x_low];
  float v2 = input[y_low * width + x_high];
  float v3 = input[y_high * width + x_low];
  float v4 = input[y_high * width + x_high];
  float w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;

  float val = (w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4);

  return val;
}

__global__ void roi_align_forward_kernel_impl(
    const float* input,
    const float* rois,
    float* ret) {
  const int nthreads = 24;
  const float spatial_scale = 0.5f;
  const int channels = 2;
  const int height = 5;
  const int width = 5;
  const int pooled_height = 2;
  const int pooled_width = 2;
  const int sampling_ratio = 2;
  const bool aligned = false;

  CUDA_1D_KERNEL_LOOP(index, nthreads) {
    // (n, c, ph, pw) is an element in the pooled output
    int pw = index % pooled_width;
    int ph = (index / pooled_width) % pooled_height;
    int c = (index / pooled_width / pooled_height) % channels;
    int n = index / pooled_width / pooled_height / channels;

    const float* offset_rois = rois + n * 5;
    int roi_batch_ind = offset_rois[0];

    // Do not using rounding; this implementation detail is critical
    float offset = aligned ? (float)0.5 : (float)0.0;
    float roi_start_w = offset_rois[1] * spatial_scale - offset;
    float roi_start_h = offset_rois[2] * spatial_scale - offset;
    float roi_end_w = offset_rois[3] * spatial_scale - offset;
    float roi_end_h = offset_rois[4] * spatial_scale - offset;

    float roi_width = roi_end_w - roi_start_w;
    float roi_height = roi_end_h - roi_start_h;
    if (!aligned) {
      // Force malformed ROIs to be 1x1
      roi_width = max(roi_width, (float)1.);
      roi_height = max(roi_height, (float)1.);
    }

    float bin_size_h = static_cast<float>(roi_height) / static_cast<float>(pooled_height);
    float bin_size_w = static_cast<float>(roi_width) / static_cast<float>(pooled_width);

    const float* offset_input =
        input + (roi_batch_ind * channels + c) * height * width;

    // We use roi_bin_grid to sample the grid and mimic integral
    int roi_bin_grid_h = (sampling_ratio > 0)
        ? sampling_ratio
        : ceil(roi_height / pooled_height); // e.g., = 2
    int roi_bin_grid_w =
        (sampling_ratio > 0) ? sampling_ratio : ceil(roi_width / pooled_width);

    // We do average (integral) pooling inside a bin
    // When the grid is empty, output zeros.
    const float count = max(roi_bin_grid_h * roi_bin_grid_w, 1); // e.g. = 4

    float output_val = 0.;
    for (int iy = 0; iy < roi_bin_grid_h; iy++) // e.g., iy = 0, 1
    {
      const float y = roi_start_h + ph * bin_size_h +
          static_cast<float>(iy + .5f) * bin_size_h /
              static_cast<float>(roi_bin_grid_h); // e.g., 0.5, 1.5
      for (int ix = 0; ix < roi_bin_grid_w; ix++) {
        const float x = roi_start_w + pw * bin_size_w +
            static_cast<float>(ix + .5f) * bin_size_w /
                static_cast<float>(roi_bin_grid_w);

        float val = bilinear_interpolate(offset_input, height, width, y, x, index);
        output_val += val;
      }
    }
    output_val /= count;

    ret[index] = output_val;
  }
}
