// pytorch_sparse csrc/cuda/spmm_cuda.cu @ ef897d8a019771c0d93d6de2e4d3dda52e8faf62,
// lines 13-90 (spmm_kernel), as launched by spmm_cuda (lines 92-155) for
//   scalar_t = float (AT_DISPATCH_ALL_TYPES_AND(Half, ...) with mat.dtype = float32),
//   REDUCE = SUM (AT_DISPATCH_REDUCTION_TYPES, reduce = sum),
//   HAS_VALUE = true (optional_value given: a weighted SparseTensor).
// Helpers inlined from the same commit:
//   csrc/cuda/spmm_cuda.cu lines 8-9      (THREADS, FULL_MASK)
//   csrc/cuda/utils.cuh   lines 47-51     (SHFL_SYNC -> __shfl_sync, the !USE_ROCM branch)
//   csrc/cuda/reducer.cuh lines 42-84     (Reducer<float, SUM>::init / update / write)
// See NOTES.md for every change.
//
// Upstream launch: BLOCKS = dim3((32 * B * M + THREADS - 1) / THREADS, (K + 31) / 32)
//   = dim3(2, 1) for B = 1, M = 9, K = 24; THREADS = 256; no dynamic shared memory.
// K <= 32 keeps grid.y = 1, so the 1-D launch line below is exactly the upstream launch
// (blockIdx.y is 0); see NOTES.md for why K > 32 was not chosen.
//
// lemma: shape rowptr_data 10
// lemma: shape col_data 40
// lemma: shape value_data 40
// lemma: shape mat_data 8 24
// lemma: shape ret 9 24
// lemma: launch spmm_kernel grid 2 block 256

// ---- minimal declarations (not upstream code) ----
typedef long long int64_t;
__device__ int64_t __ldg(const int64_t *ptr);                      // CUDA builtin
__device__ float __ldg(const float *ptr);                          // CUDA builtin
__device__ int __shfl_sync(unsigned mask, int var, int srcLane);   // CUDA builtin
__device__ float __shfl_sync(unsigned mask, float var, int srcLane); // CUDA builtin
// ---- end of declarations ----

#define THREADS 256
#define FULL_MASK 0xffffffff

// Paper: Design Principles for Sparse Matrix Multiplication on the GPU
// Code:  https://github.com/owensgroup/merge-spmm
__global__ void spmm_kernel(const int64_t *rowptr_data, const int64_t *col_data,
                            const float *value_data,
                            const float *mat_data, float *ret,
                            int64_t *arg_out_data) {
  const int B = 1;
  const int M = 9;
  const int N = 8;
  const int K = 24;

  // We ignore blockIdx.y here, because threads
  // across `blockIdx.y` are treated equally.
  int thread_idx = blockDim.x * blockIdx.x + threadIdx.x;

  int row = thread_idx >> 5;            // thread_idx / 32
  int lane_idx = thread_idx & (32 - 1); // thread_idx % 32
  int batch_idx = row / M;

  // Compute the column index of `mat` in which the thread is operating.
  int mat_col_idx = lane_idx + (blockIdx.y << 5);

  // Compute the output index (row-major order).
  int out_idx = row * K + mat_col_idx;

  // Helper arrays for warp communication.
  int mat_row, mat_rows[32];
  float val, vals[32];

  // Do not aggregate/write across the Y-axis (lane_idx < leftover).
  int leftover = K - (blockIdx.y << 5);

  if (batch_idx < B) {
    int row_start = __ldg(rowptr_data + (row % M));
    int row_end = __ldg(rowptr_data + (row % M) + 1);
    int col_idx = row_start + lane_idx;

    float result = (float)0;
    int64_t arg;

    // Iterate over all `col` indices in parallel within a warp.
    for (int c = row_start; c < row_end; c += 32) {

      if (col_idx < row_end) {
        // Coalesced memory access into `col` and `val`.
        mat_row = __ldg(col_data + col_idx) * K;
        val = __ldg(value_data + col_idx);
      } else {
        mat_row = -1;
        val = (float)0;
      }
      col_idx += 32;

#pragma unroll
      for (int i = 0; i < 32; i++) {
        // Communication between all threads in a warp.
        mat_rows[i] = __shfl_sync(FULL_MASK, mat_row, i);
        vals[i] = __shfl_sync(FULL_MASK, val, i);
      }

#pragma unroll
      for (int i = 0; i < 32; i++) {
        if (lane_idx < leftover && mat_rows[i] != -1) {
          // Coalesced memory access into `mat`.
          val = __ldg(mat_data + batch_idx * N * K + mat_rows[i] + mat_col_idx);
          val = vals[i] * val;
          result = result + val;
        }
      }
    }

    if (lane_idx < leftover) {
      // Coalesced write into `out`.
      *(ret + out_idx) = result;
    }
  }
}
