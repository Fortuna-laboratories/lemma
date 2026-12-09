// PyTorch aten/src/ATen/native/cuda/ScanUtils.cuh @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 311-399 (tensor_kernel_scan_innermost_dim_impl and tensor_kernel_scan_innermost_dim), as
// launched by scan_innermost_dim (lines 2028-2065) from scan_dim (lines 2067-2101), from
// launch_cumsum_cuda_kernel (aten/src/ATen/native/cuda/CumsumKernel.cu lines 10-23), instantiated for
//   T = scalar_t = float, BinaryFunction = std::plus<float>, index_t = uint32_t (CUDA, not USE_ROCM);
//   runtime arguments num_rows = 33, row_size = 33, log_num_threads_x = 4, init = 0.
// See NOTES.md for every change against upstream.
//
// Upstream launch (scan_innermost_dim): num_threads = 512, log_num_threads_x = 4,
//   threads = dim3(16, 32), grid = dim3(min(maxGridSize[0], ceil_div(33, 32))) = 2,
//   dynamic shared memory = num_threads * 2 * sizeof(float) = 4096 bytes.
// The lemma launch line takes a 1-D block and no dynamic shared memory size, so the block is written
// as its 512 threads and the 4096 bytes are recorded here only (blockers, NOTES.md).
//
// lemma: shape x 33 33
// lemma: shape ret 33 33
// lemma: launch tensor_kernel_scan_innermost_dim grid 2 block 512

#include <stdint.h>
#include <stddef.h>
#include <limits.h>

// Minimal declaration of the C++ standard library functor the dispatch passes as binary_op
// (CumsumKernel.cu: std::plus<scalar_t>(); <functional>). Declaration only: its body belongs to the
// standard library, not to this repository (blocker, NOTES.md).
namespace std {
template <class _Tp> struct plus {
  __device__ _Tp operator()(const _Tp& __x, const _Tp& __y) const;
};
}

__device__ void tensor_kernel_scan_innermost_dim_impl(float* row_buf, float *tgt_, const float *src_,
                                      const uint32_t num_rows, const uint32_t row_size,
                                      const uint32_t log_num_threads_x,
                                      float init, std::plus<float> binary_op){
  const uint32_t num_threads_x = 1 << log_num_threads_x;
  for (uint32_t block_row = blockIdx.x * (uint32_t) blockDim.y;
       block_row < num_rows;
       block_row += blockDim.y * gridDim.x) {
    uint32_t row = block_row + (uint32_t) threadIdx.y;
    float block_total = init;

    const float *row_src = src_ + row * row_size;
    float *row_tgt = tgt_ + row * row_size;
    const bool row_exists = row < num_rows;

    // Perform scan on one block at a time, keeping track of the total value of
    // all blocks processed so far.
    for (uint32_t block_col = 0; block_col < row_size; block_col += 2 * num_threads_x) {
      // Load data into shared memory (two values per thread).
      uint32_t col1 = block_col + (uint32_t) threadIdx.x;
      uint32_t col2 = block_col + num_threads_x + (uint32_t) threadIdx.x;
      if (row_exists) {
        if (col1 < row_size) {
          row_buf[threadIdx.x] = row_src[col1];
        } else {
          row_buf[threadIdx.x] = init;
        }

        if (col2 < row_size) {
          row_buf[num_threads_x + threadIdx.x] = row_src[col2];
        } else {
          row_buf[num_threads_x + threadIdx.x] = init;
        }

        // Add the total value of all previous blocks to the first value of this block.
        if (threadIdx.x == 0) {
          row_buf[0] = binary_op(row_buf[0], block_total);
        }
      }
      __syncthreads();

      // Parallel reduction with Sklansky method. The diagram can be seen on this paper:
      // https://research.nvidia.com/publication/single-pass-parallel-prefix-scan-decoupled-look-back
      for (int m = 0; m <= log_num_threads_x; ++m) {
        if (row_exists) {
          uint32_t s = 1 << m; // s = 2 ^ m
          auto a = static_cast<uint32_t>((threadIdx.x >> m) << (m + 1)) | s; // a = (threadIdx.x / s) * (2 * s) + s
          uint32_t ti = a + (threadIdx.x % s);
          uint32_t si = a - 1;
          row_buf[ti] = binary_op(row_buf[ti], row_buf[si]);
        }
        __syncthreads();
      }

      // Write back to output.
      if (row_exists) {
        if (col1 < row_size) row_tgt[col1] = row_buf[threadIdx.x];
        if (col2 < row_size) row_tgt[col2] = row_buf[num_threads_x + threadIdx.x];
      }
      block_total = row_buf[2 * num_threads_x - 1];
      __syncthreads();
    }
  }
}

__global__ void tensor_kernel_scan_innermost_dim(
    float* ret,
    const float* x) {
  const uint32_t num_rows = 33;
  const uint32_t row_size = 33;
  const uint32_t log_num_threads_x = 4;
  const float init = 0;
  const std::plus<float> binary_op = std::plus<float>();
  alignas(sizeof(double)) extern __shared__ char sbuf[];
  float* sbuf2 = reinterpret_cast<float*>(sbuf);
  const uint32_t num_threads_x = 1 << log_num_threads_x;
  float* row_buf = reinterpret_cast<float*>(sbuf2 + num_threads_x * 2 * threadIdx.y);
  if (num_rows * (size_t) row_size <= UINT_MAX) {
      tensor_kernel_scan_innermost_dim_impl(
          row_buf, ret, x, num_rows, row_size, log_num_threads_x, init, binary_op);
  }
}
