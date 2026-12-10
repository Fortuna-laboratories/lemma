// PyTorch aten/src/ATen/native/cuda/layer_norm_kernel.cu @ 7ae3cf1096b3714a72aba1faaaadda1f24dd4c90,
// pinned range lines 466-1000; the two kernels CUDA launches for native_layer_norm_backward on an
// aligned fp32 input:
//   layer_norm_grad_input_kernel_vectorized   (lines 569-710)  -> dX
//   GammaBetaBackwardCUDAKernelTemplate       (lines 752-993, with blockReduceGammaBetaBackwardsHelper
//                                              and blockReduceGammaBetaBackwardsWithChecks) -> dgamma, dbeta
// as launched by LayerNormBackwardKernelImplInternal (lines 1910-2053, !USE_ROCM) through
// LaunchGammaBetaBackwardCUDAKernel<T, T_ACC, 32, false> (lines 1088-1176, M < 64 branch) and
// ConfigureAndLaunchGammaBetaBackwardKernel / LaunchAndCheckGammaBetaBackwardKernel (lines 995-1076),
// instantiated for
//   T = float, T_ACC = acc_type<float, true> = float, rms_norm = false, T_OUT = float,
//   block_dim_x = 32, block_dim_y = 1, rows_per_block_y = 8, skip_block_reduction = true,
//   aligned_grid = false   (M = 9, N = 132)
// Helpers inlined at the same commit from:
//   aten/src/ATen/native/cuda/layer_norm_kernel.cu lines 41-48 (vec_size, aligned_vector)
//   aten/src/ATen/native/cuda/block_reduce.cuh     (WarpReduceSum, Block1D, BlockReduceSum<float, Block1D>)
//   aten/src/ATen/cuda/DeviceUtils.cuh             (WARP_SYNC, WARP_SHFL, WARP_SHFL_DOWN; !USE_ROCM)
//   torch/headeronly/macros/Macros.h               (C10_WARP_SIZE, C10_WARP_SIZE_LOWER_BOUND; !USE_ROCM)
// See NOTES.md for every change.
//
// Upstream launches (LayerNormBackwardKernelImplInternal, !USE_ROCM):
//   dX:  blocks = dim3(M) = 9, threads_per_row = min(round_up(ceil_div(132, 4), 32), num_threads() = 128) = 64,
//        nshared = (num_threads() / warp_size) * sizeof(float) = 16 bytes of dynamic shared memory.
//   dgamma/dbeta: threads = dim3(32, 1), blocks = dim3((132 + 31) / 32 = 5, 1),
//        shmem_sz = (32 + 1) * 1 * sizeof(float) * 2 = 264 bytes of dynamic shared memory (unused on
//        the skip_block_reduction path).
// The lemma launch line takes a 1-D grid and block and no dynamic shared memory size, so the sizes
// above are recorded here only (blockers).
//
// lemma: shape dY 9 132
// lemma: shape X 9 132
// lemma: shape mean 9
// lemma: shape rstd 9
// lemma: shape gamma 132
// lemma: shape ret0 9 132
// lemma: shape ret1 132
// lemma: shape ret2 132
// lemma: launch layer_norm_grad_input_kernel_vectorized grid 9 block 64
// lemma: launch GammaBetaBackwardCUDAKernelTemplate grid 5 block 32

// Port scaffolding (NOTES.md, NVRTC): no host headers; int64_t is a typedef.
typedef long long int64_t;

// --- torch/headeronly/macros/Macros.h (!USE_ROCM)
#define C10_WARP_SIZE 32
#define C10_WARP_SIZE_LOWER_BOUND 32

// --- aten/src/ATen/cuda/DeviceUtils.cuh (!USE_ROCM): WARP_SYNC, WARP_SHFL<float>, WARP_SHFL_DOWN<float>
__device__ __forceinline__ void WARP_SYNC(unsigned mask = 0xffffffff) {
  return __syncwarp(mask);
}

__device__ __forceinline__ float WARP_SHFL(float value, int srcLane, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_sync(mask, value, srcLane, width);
}

__device__ __forceinline__ float WARP_SHFL_DOWN(float value, unsigned int delta, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_down_sync(mask, value, delta, width);
}

// --- aten/src/ATen/native/cuda/block_reduce.cuh: WarpReduceSum<float>, Block1D, BlockReduceSum<float, Block1D>
namespace at::native::cuda_utils {

// Sums `val` across all threads in a warp.
//
// Assumptions:
//   - The size of each block should be a multiple of `C10_WARP_SIZE`
__inline__ __device__ float WarpReduceSum(float val) {
#pragma unroll
  for (int offset = (C10_WARP_SIZE >> 1); offset > 0; offset >>= 1) {
    val += WARP_SHFL_DOWN(val, offset);
  }
  return val;
}

struct Block1D {
    static __forceinline__ __device__ int Tid() { return threadIdx.x; }

    static __forceinline__ __device__ int Warps() {
        return blockDim.x / C10_WARP_SIZE;
    }
};

// Sums `val` across all threads in a block.
//
// Warning: the return value is only valid for thread 0.
// Assumptions:
//   - The size of each block should be a multiple of `C10_WARP_SIZE`
//   - `shared` should be a pointer to shared memory with size of, at least,
//     `sizeof(T) * number_of_warps`
__inline__ __device__ float BlockReduceSum(float val, float* shared) {
  const int tid = Block1D::Tid();
  const int lid = tid % C10_WARP_SIZE;
  const int wid = tid / C10_WARP_SIZE;
  val = WarpReduceSum(val);
  __syncthreads(); // prevent races when BlockReduces are called in a row.
  if (lid == 0) {
    shared[wid] = val;
  }
  __syncthreads();
  val = (tid < Block1D::Warps()) ? shared[lid] : float(0);
  if (wid == 0) {
    val = WarpReduceSum(val);
  }
  return val;
}

} // namespace at::native::cuda_utils

namespace at::native {

namespace {

constexpr int vec_size = 4; //we could make it dependent on dtype, but that would lead to different results between float and low-p types

// aligned vector generates vectorized load/store on CUDA (copy-pasted from MemoryAccess.cuh)
struct alignas(sizeof(float) * 4) aligned_vector {
  float val[4];
};


// This implementation gets called when input buffers (dY, X, gamma and dX) are aligned
// to vec_size * sizeof(T). Compared to the unvectorized implementation, it is about 10%
// faster measured at PT operator level, with cases seeing a 2X speedup (where N >> M).
// There are no noticeable regressions on the rest of the sizes.

__global__ void layer_norm_grad_input_kernel_vectorized(
  const float* __restrict__ dY,
  const float* __restrict__ X,
  const float* __restrict__ mean,
  const float* __restrict__ rstd,
  const float* __restrict__ gamma,
  float* ret0) {
  const int N = 132;
  alignas(sizeof(double)) extern __shared__ char shared_data[];
  float* reduce_buf = reinterpret_cast<float*>(&shared_data);

  const auto bIdx = blockIdx.x;
  const int64_t row_offset = static_cast<int64_t>(bIdx) * static_cast<int64_t>(N);
  float mean_val = 0;
  mean_val = mean[bIdx];
  const float rstd_val = rstd[bIdx];
  const float* X_i = X + row_offset;
  const float* dY_i = dY + row_offset;
  float* dX_i = ret0 + row_offset;

  using vec_t = aligned_vector;
  const vec_t* const X_i_vec_ptr = reinterpret_cast<const vec_t*>(X_i);
  const vec_t* const dY_i_vec_ptr = reinterpret_cast<const vec_t*>(dY_i);
  const vec_t* const gamma_vec_ptr = (gamma != nullptr) ? reinterpret_cast<const vec_t*>(gamma) : nullptr;
  vec_t* const dX_i_vec = reinterpret_cast<vec_t*>(dX_i);

  vec_t X_i_vec_reg, dY_i_vec_reg, gamma_vec_reg, dX_i_vec_reg;
  for (int k = 0; k < vec_size; ++k) {
    gamma_vec_reg.val[k] = float(1);
  }

  float stats_x1{0}, stats_x2{0};
  unsigned int l = threadIdx.x * vec_size;
  for (; l + vec_size - 1 < N; l += blockDim.x * vec_size) {
    unsigned int vec_idx = l / vec_size;
    if (gamma != nullptr) {
      gamma_vec_reg = gamma_vec_ptr[vec_idx];
    }

    X_i_vec_reg = X_i_vec_ptr[vec_idx];
    dY_i_vec_reg = dY_i_vec_ptr[vec_idx];

    for (int k = 0; k < vec_size; ++k) {
      const auto gamma_val = static_cast<float>(gamma_vec_reg.val[k]);
      const auto c_h = static_cast<float>(X_i_vec_reg.val[k]);
      const auto c_loss = static_cast<float>(dY_i_vec_reg.val[k]);
      stats_x1 += c_loss * gamma_val;
      stats_x2 += c_loss * gamma_val * (c_h - mean_val) * rstd_val;
    }
  }

  // Tail Loop
  for (; l < N; l++) {
    const auto gamma_val = (gamma != nullptr) ? static_cast<float>(gamma[l]) : float(1);
    const auto c_h = static_cast<float>(X_i[l]);
    const auto c_loss = static_cast<float>(dY_i[l]);
    stats_x1 += c_loss * gamma_val;
    stats_x2 += c_loss * gamma_val * (c_h - mean_val) * rstd_val;
  }

  // Reduction in Shared Memory
  stats_x1 = cuda_utils::BlockReduceSum(stats_x1, reduce_buf);
  stats_x2 = cuda_utils::BlockReduceSum(stats_x2, reduce_buf);
  if (threadIdx.x == 0) {
    reduce_buf[0] = stats_x1;
    reduce_buf[1] = stats_x2;
  }
  __syncthreads();
  stats_x1 = reduce_buf[0];
  stats_x2 = reduce_buf[1];

  float fH = N;
  float term1 = (float(1) / fH) * rstd_val;

  l = threadIdx.x * vec_size;
  for (; l + vec_size - 1 < N; l += blockDim.x * vec_size) {
    unsigned int vec_idx = l / vec_size;
    if (gamma != nullptr) {
      gamma_vec_reg = gamma_vec_ptr[vec_idx];
    }

    X_i_vec_reg = X_i_vec_ptr[vec_idx];
    dY_i_vec_reg = dY_i_vec_ptr[vec_idx];

    for (int k = 0; k < vec_size; ++k) {
      const auto gamma_val = static_cast<float>(gamma_vec_reg.val[k]);
      const auto x = static_cast<float>(X_i_vec_reg.val[k]);
      const auto dy = static_cast<float>(dY_i_vec_reg.val[k]);

      float f_grad_input = fH * gamma_val * dy;
      f_grad_input -= (x - mean_val) * rstd_val * stats_x2;
      f_grad_input -= stats_x1;
      f_grad_input *= term1;
      dX_i_vec_reg.val[k] = f_grad_input;
    }

    dX_i_vec[vec_idx] = dX_i_vec_reg;
  }

  // Tail Loop
  for (; l < N; l += blockDim.x) {
    const auto x = X_i[l];
    const auto dy = dY_i[l];
    const auto gamma_val = (gamma != nullptr) ? static_cast<float>(gamma[l]) : float(1);

    float f_grad_input = fH * gamma_val * dy;
    f_grad_input -= (x - mean_val) * rstd_val * stats_x2;
    f_grad_input -= stats_x1;
    f_grad_input *= term1;
    dX_i[l] = f_grad_input;
  }
}


// blockReduceGammaBetaBackwardsHelper<float, float, 32, 1, 8, check_x, check_y, false>, one copy per
// (check_x, check_y) instantiation reached: _cx0_cy0, _cx0_cy1, _cx1_cy0, _cx1_cy1.
__device__
__forceinline__
void
blockReduceGammaBetaBackwardsHelper_cx0_cy0(
    int64_t M_start,
    int64_t M,
    int64_t N,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float &dg_sum,
    float &db_sum
) {
  constexpr int rows_per_thread_y = 8 / 1;
  int64_t thread_x = blockIdx.x * 32 + threadIdx.x;

    int lane_id = (threadIdx.y * blockDim.x + threadIdx.x) & (C10_WARP_SIZE - 1);
    int64_t mean_index = M_start + threadIdx.y * rows_per_thread_y;
    float warp_mean = 0, warp_rstd = 0;
    if (lane_id < rows_per_thread_y && mean_index + lane_id < M) {
      warp_mean = mean[mean_index + lane_id];
      warp_rstd = rstd[mean_index + lane_id];
    }
    // We do a WARP_SYNC() here because we use WARP_SHFL below to access
    // warp_mean and warp_rstd.
    WARP_SYNC();

    float dY_regs[rows_per_thread_y] = {0};
    float X_regs[rows_per_thread_y] = {0};
    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      int64_t current_y = M_start + threadIdx.y * rows_per_thread_y + i;
      bool active = true;
      if (false && thread_x >= N) {
        active = false;
      }
      if (false && current_y >= M) {
        active = false;
      }
      if (active) {
        dY_regs[i] = dY[current_y * N + thread_x];
        X_regs[i] = X[current_y * N + thread_x];
      }
    }

    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      float rstd_reg = WARP_SHFL(warp_rstd, i, C10_WARP_SIZE);
      float mean_reg = WARP_SHFL(warp_mean, i, C10_WARP_SIZE);
      dg_sum += dY_regs[i] * (X_regs[i] - mean_reg) * rstd_reg;
      db_sum += dY_regs[i];
    }
}

__device__
__forceinline__
void
blockReduceGammaBetaBackwardsHelper_cx0_cy1(
    int64_t M_start,
    int64_t M,
    int64_t N,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float &dg_sum,
    float &db_sum
) {
  constexpr int rows_per_thread_y = 8 / 1;
  int64_t thread_x = blockIdx.x * 32 + threadIdx.x;

    int lane_id = (threadIdx.y * blockDim.x + threadIdx.x) & (C10_WARP_SIZE - 1);
    int64_t mean_index = M_start + threadIdx.y * rows_per_thread_y;
    float warp_mean = 0, warp_rstd = 0;
    if (lane_id < rows_per_thread_y && mean_index + lane_id < M) {
      warp_mean = mean[mean_index + lane_id];
      warp_rstd = rstd[mean_index + lane_id];
    }
    // We do a WARP_SYNC() here because we use WARP_SHFL below to access
    // warp_mean and warp_rstd.
    WARP_SYNC();

    float dY_regs[rows_per_thread_y] = {0};
    float X_regs[rows_per_thread_y] = {0};
    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      int64_t current_y = M_start + threadIdx.y * rows_per_thread_y + i;
      bool active = true;
      if (false && thread_x >= N) {
        active = false;
      }
      if (true && current_y >= M) {
        active = false;
      }
      if (active) {
        dY_regs[i] = dY[current_y * N + thread_x];
        X_regs[i] = X[current_y * N + thread_x];
      }
    }

    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      float rstd_reg = WARP_SHFL(warp_rstd, i, C10_WARP_SIZE);
      float mean_reg = WARP_SHFL(warp_mean, i, C10_WARP_SIZE);
      dg_sum += dY_regs[i] * (X_regs[i] - mean_reg) * rstd_reg;
      db_sum += dY_regs[i];
    }
}

__device__
__forceinline__
void
blockReduceGammaBetaBackwardsHelper_cx1_cy0(
    int64_t M_start,
    int64_t M,
    int64_t N,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float &dg_sum,
    float &db_sum
) {
  constexpr int rows_per_thread_y = 8 / 1;
  int64_t thread_x = blockIdx.x * 32 + threadIdx.x;

    int lane_id = (threadIdx.y * blockDim.x + threadIdx.x) & (C10_WARP_SIZE - 1);
    int64_t mean_index = M_start + threadIdx.y * rows_per_thread_y;
    float warp_mean = 0, warp_rstd = 0;
    if (lane_id < rows_per_thread_y && mean_index + lane_id < M) {
      warp_mean = mean[mean_index + lane_id];
      warp_rstd = rstd[mean_index + lane_id];
    }
    // We do a WARP_SYNC() here because we use WARP_SHFL below to access
    // warp_mean and warp_rstd.
    WARP_SYNC();

    float dY_regs[rows_per_thread_y] = {0};
    float X_regs[rows_per_thread_y] = {0};
    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      int64_t current_y = M_start + threadIdx.y * rows_per_thread_y + i;
      bool active = true;
      if (true && thread_x >= N) {
        active = false;
      }
      if (false && current_y >= M) {
        active = false;
      }
      if (active) {
        dY_regs[i] = dY[current_y * N + thread_x];
        X_regs[i] = X[current_y * N + thread_x];
      }
    }

    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      float rstd_reg = WARP_SHFL(warp_rstd, i, C10_WARP_SIZE);
      float mean_reg = WARP_SHFL(warp_mean, i, C10_WARP_SIZE);
      dg_sum += dY_regs[i] * (X_regs[i] - mean_reg) * rstd_reg;
      db_sum += dY_regs[i];
    }
}

__device__
__forceinline__
void
blockReduceGammaBetaBackwardsHelper_cx1_cy1(
    int64_t M_start,
    int64_t M,
    int64_t N,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float &dg_sum,
    float &db_sum
) {
  constexpr int rows_per_thread_y = 8 / 1;
  int64_t thread_x = blockIdx.x * 32 + threadIdx.x;

    int lane_id = (threadIdx.y * blockDim.x + threadIdx.x) & (C10_WARP_SIZE - 1);
    int64_t mean_index = M_start + threadIdx.y * rows_per_thread_y;
    float warp_mean = 0, warp_rstd = 0;
    if (lane_id < rows_per_thread_y && mean_index + lane_id < M) {
      warp_mean = mean[mean_index + lane_id];
      warp_rstd = rstd[mean_index + lane_id];
    }
    // We do a WARP_SYNC() here because we use WARP_SHFL below to access
    // warp_mean and warp_rstd.
    WARP_SYNC();

    float dY_regs[rows_per_thread_y] = {0};
    float X_regs[rows_per_thread_y] = {0};
    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      int64_t current_y = M_start + threadIdx.y * rows_per_thread_y + i;
      bool active = true;
      if (true && thread_x >= N) {
        active = false;
      }
      if (true && current_y >= M) {
        active = false;
      }
      if (active) {
        dY_regs[i] = dY[current_y * N + thread_x];
        X_regs[i] = X[current_y * N + thread_x];
      }
    }

    #pragma unroll
    for (int i = 0; i < rows_per_thread_y; ++i) {
      float rstd_reg = WARP_SHFL(warp_rstd, i, C10_WARP_SIZE);
      float mean_reg = WARP_SHFL(warp_mean, i, C10_WARP_SIZE);
      dg_sum += dY_regs[i] * (X_regs[i] - mean_reg) * rstd_reg;
      db_sum += dY_regs[i];
    }
}

// blockReduceGammaBetaBackwardsWithChecks<float, float, 32, 1, 8, check_x, true, false>, one copy per
// check_x instantiation reached: _cx0_cy1, _cx1_cy1.
__device__
__forceinline__
void
blockReduceGammaBetaBackwardsWithChecks_cx0_cy1(
    int64_t M,
    int64_t N,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float &dg_sum,
    float &db_sum
) {
  for (int64_t M_start = blockIdx.y * 8;
        M_start < M;
        M_start += 8 * gridDim.y) {
    int64_t M_end = M_start + 8 - 1;
    if (!true || M_end < M) {
      blockReduceGammaBetaBackwardsHelper_cx0_cy0
      (M_start, M, N, dY, X, mean, rstd, dg_sum, db_sum);
    } else {
      blockReduceGammaBetaBackwardsHelper_cx0_cy1
      (M_start, M, N, dY, X, mean, rstd, dg_sum, db_sum);
    }
  }
}

__device__
__forceinline__
void
blockReduceGammaBetaBackwardsWithChecks_cx1_cy1(
    int64_t M,
    int64_t N,
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float &dg_sum,
    float &db_sum
) {
  for (int64_t M_start = blockIdx.y * 8;
        M_start < M;
        M_start += 8 * gridDim.y) {
    int64_t M_end = M_start + 8 - 1;
    if (!true || M_end < M) {
      blockReduceGammaBetaBackwardsHelper_cx1_cy0
      (M_start, M, N, dY, X, mean, rstd, dg_sum, db_sum);
    } else {
      blockReduceGammaBetaBackwardsHelper_cx1_cy1
      (M_start, M, N, dY, X, mean, rstd, dg_sum, db_sum);
    }
  }
}

// block_dim_x is the number of threads in the x dimension per block.
// block_dim_y is the number of threads in the y dimension per block.
// rows_per_block_y is the size of the tile (number of data elements)
// in the y dimension per block.
// skip_block_reduction indicates whether we want to skip the block reduction
// step.
// Current usage:
//   M >> N  (skip=true, block_dim_y==1, gridDim.y>1):
//           It's faster to use two-pass process. Write partial sums and use
//           another kernel to do a full final reduction.
//   M < 64  (skip=true, block_dim_y==1, gridDim.y==1):
//           Use 1 y-thread to sum each column. No need to further reduce.
//   M >=64  (skip=false, block_dim_y>1, gridDim.y==1):
//           Use multiple y-threads. Requires block reduce.
// aligned_grid means the data size is a multiple of tile size. In that
// case we don't need to check for boundary conditions which can provide
// a further speedup by not needing instructions to check for edge cases
// and not needing predicate registers.
// T_OUT is the type of dg/db: T for final gradients, T_ACC for the per-block
// partial sums of the huge-M path so they are not rounded before the final sum.
__global__
void
__launch_bounds__(32 * 1)
 GammaBetaBackwardCUDAKernelTemplate(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ mean,
    const float* __restrict__ rstd,
    float* __restrict__ ret1,
    float* __restrict__ ret2) {
  const int64_t M = 9;
  const int64_t N = 132;

  // This assert is a compile-time check only.
  constexpr int rows_per_thread_y = 8 / 1;
  static_assert(rows_per_thread_y <= C10_WARP_SIZE_LOWER_BOUND);

  // skip_block_reduction must match (block_dim_y == 1).
  // See the parameter comments above.
  static_assert(true == (1 == 1),
                "skip_block_reduction must match (block_dim_y == 1)");

  float dg_sum = 0;
  float db_sum = 0;

  {
    // In the general case we need to check boundary conditions in the M
    // dimension. However, we can still avoid boundary checks in the N dimension
    // for the inner blocks. So try to avoid those checks when possible.
    if (blockIdx.x * 32 + 32 - 1 < N) {
      blockReduceGammaBetaBackwardsWithChecks_cx0_cy1
          (M, N, dY, X, mean, rstd, dg_sum, db_sum);
    } else {
      blockReduceGammaBetaBackwardsWithChecks_cx1_cy1
          (M, N, dY, X, mean, rstd, dg_sum, db_sum);
    }
  }

  int64_t thread_x = ((int64_t)blockIdx.x) * 32 + threadIdx.x;

  {
    // Direct write path (no block reduction needed):
    //   gridDim.y == 1 (M < 64):   dg_sum is the final per-column total.
    //   gridDim.y >  1 (M >> N):   dg_sum is a per-block partial; the launcher
    //                              runs .sum(0) afterwards.
    // Note, currently blockDim.y == 1 for both cases above.
    if (false || thread_x < N) {
      int64_t thread_y = ((int64_t)blockIdx.y) * blockDim.y + threadIdx.y;
      if (ret1) {
        ret1[thread_y * N + thread_x] = dg_sum;
      }
      if (ret2 && !false) {
        ret2[thread_y * N + thread_x] = db_sum;
      }
    }
  }
}

}  // namespace

}  // namespace at::native
