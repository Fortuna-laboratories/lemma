// torchsparse torchsparse/backend/convolution/convolution_gather_scatter_cuda.cu
// @ 385f5ce8718fcae93540511b7f5832f4e71fd835, lines 17-67 (gather_kernel, scatter_kernel), with
// the CONVERT_HALF2 macro (line 14) expanded in place, as launched by
// conv_forward_gather_scatter_cuda_fallback
// (lines 681-807, conv_mode 0) for one kernel offset with cur_offset = 0, instantiated for
//   scalar_t = float (AT_DISPATCH_FLOATING_TYPES_AND_HALF with in_feat.dtype = float32),
//   transpose = false.
// The torch::mm_out between the two launches (cuBLAS) is not part of this file: out_buffer is
// an input. See NOTES.md for every change.
//
// lemma: shape in_feat 34 8
// lemma: shape kmap 33 2
// lemma: shape out_buffer 33 16
// lemma: shape out_feat 34 16
// lemma: shape ret0 33 8
// lemma: update ret1 out_feat
// lemma: launch gather_kernel grid 2 block 256
// lemma: launch scatter_kernel grid 3 block 256

#include <cuda_fp16.h>

__global__ void gather_kernel(float *in_feat, float *ret0, const int *kmap) {
  const int n_k = 33;
  const int n_in = 34;
  const int c = 8;
  const bool transpose = false;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  bool isfloat = sizeof(float) == 4;
  int i, j;
  if (isfloat) {
    i = index / c;
    j = index % c;
  } else {
    i = index / (c >> 1);
    j = index % (c >> 1);
  }
  if (i >= n_k) return;
  int in_pos = kmap[2 * i + transpose];
  if (in_pos < 0) return;
  if (isfloat) {
    ret0[i * c + j] = in_feat[in_pos * c + j];
  } else {
    (reinterpret_cast<half2 *>(&(ret0[i * c + (j << 1)]))[0]) =
        (reinterpret_cast<half2 *>(&(in_feat[in_pos * c + (j << 1)]))[0]);
  }
}

__global__ void scatter_kernel(float *out_buffer, float *out_feat, const int *kmap) {
  const int n_in = 33;
  const int n_out = 34;
  const int c = 16;
  const bool transpose = false;
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int i, j;
  bool isfloat = sizeof(float) == 4;
  if (isfloat) {
    i = index / c;
    j = index % c;
  } else {
    i = index / (c >> 1);
    j = index % (c >> 1);
  }
  if (i >= n_in) return;
  int out_pos = kmap[2 * i + 1 - transpose];
  if (out_pos < 0 || out_pos >= n_out) return;
  if (isfloat) {
    out_feat[out_pos * c + j] += out_buffer[i * c + j];
  } else {
    half2 cur_out_feat = (reinterpret_cast<half2 *>(&(out_feat[out_pos * c + (j << 1)]))[0]);
    cur_out_feat =
        __hadd2(cur_out_feat, (reinterpret_cast<half2 *>(&(out_buffer[i * c + (j << 1)]))[0]));
    (reinterpret_cast<half2 *>(&(out_feat[out_pos * c + (j << 1)]))[0]) = cur_out_feat;
  }
}
