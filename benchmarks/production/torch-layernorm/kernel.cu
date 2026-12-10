// PyTorch aten/src/ATen/native/cuda/layer_norm_kernel.cu @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 143-378 (WelfordDataLN, cuWelfordOnlineSum, cuWelfordCombine, compute_stats,
// vectorized_layer_norm_kernel_impl, vectorized_layer_norm_kernel), as launched by
// launch_vectorized_layer_norm_kernel (lines 1270-1335) from LayerNormKernelImplInternal (lines 1339-1438,
// vectorized branch, !USE_ROCM), instantiated for
//   T = float, T_ACC = acc_type<float, true> = float, rms_norm = false
//   (fp32 layer norm with weight and bias; M = 2, N = 260, eps = 1e-5)
// Helpers inlined at the same commit from:
//   aten/src/ATen/native/cuda/layer_norm_kernel.cu lines 41-49 (vec_size, aligned_vector)
//   aten/src/ATen/cuda/DeviceUtils.cuh        (WARP_SHFL, WARP_SHFL_DOWN, !USE_ROCM branch)
//   c10/cuda/CUDAMathCompat.h                  (c10::cuda::compat::rsqrt(float))
//   torch/headeronly/macros/Macros.h           (C10_HOST_DEVICE, C10_WARP_SIZE for !USE_ROCM)
// See NOTES.md for every change.
//
// Upstream launch: blocks = M = 2, threads = dim3(warp_size = 32, threads_y = 4, 1)
// (num_threads() = 128, N / vec_size = 65 > 2 * 32 so threads_y stays 4),
// dynamic shared memory nshared = threads.y * 3/2 * sizeof(float) = 24 bytes.
// The lemma launch line takes a 1-D block and no dynamic shared memory size, so the block is
// written as its 128 threads and the 24 bytes are recorded here only (blockers).
//
// lemma: shape X 2 260
// lemma: shape gamma 260
// lemma: shape beta 260
// lemma: shape ret0 2 260
// lemma: shape ret1 2
// lemma: shape ret2 2
// lemma: launch vectorized_layer_norm_kernel grid 2 block 128

// Port scaffolding (NOTES.md, NVRTC): no host headers; int64_t is a typedef.
typedef long long int64_t;

// --- torch/headeronly/macros/Macros.h (!USE_ROCM, __CUDACC__)
#define C10_HOST_DEVICE __host__ __device__
#define C10_WARP_SIZE 32

// --- c10/cuda/CUDAMathCompat.h (__CUDACC__, not __CUDACC_RTC__): rsqrt(float)
#define __MATH_FUNCTIONS_DECL__ inline C10_HOST_DEVICE
namespace c10::cuda::compat {
__MATH_FUNCTIONS_DECL__ float rsqrt(float x) {
  return ::rsqrtf(x);
}
}  // namespace c10::cuda::compat

// --- aten/src/ATen/cuda/DeviceUtils.cuh (!USE_ROCM): WARP_SHFL<float>, WARP_SHFL_DOWN<float>
__device__ __forceinline__ float WARP_SHFL(float value, int srcLane, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_sync(mask, value, srcLane, width);
}

__device__ __forceinline__ float WARP_SHFL_DOWN(float value, unsigned int delta, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_down_sync(mask, value, delta, width);
}

namespace at::native {

namespace {

constexpr int vec_size = 4; //we could make it dependent on dtype, but that would lead to different results between float and low-p types

// aligned vector generates vectorized load/store on CUDA (copy-pasted from MemoryAccess.cuh)
struct alignas(sizeof(float) * 4) aligned_vector {
  float val[4];
};

struct WelfordDataLN{
  float mean;
  float sigma2;
  float count;
  C10_HOST_DEVICE WelfordDataLN(): mean(0.f), sigma2(0.f), count(0.f){}
  C10_HOST_DEVICE WelfordDataLN(float mean, float sigma2, float count): mean(mean), sigma2(sigma2), count(count) {}
};

__device__
WelfordDataLN cuWelfordOnlineSum(
  const float val,
  const WelfordDataLN& curr_sum)
{
    float delta = val - curr_sum.mean;
    float new_count = curr_sum.count + 1.f;
    // TODO: should this use __fdividef?
    auto fn_rcp_mul = [](auto a, auto b) {return a * (1.0f / b);};
    //proper division is slow, this is less accurate but noticeably faster:
    float new_mean = curr_sum.mean + fn_rcp_mul(delta, new_count);
    return {new_mean, curr_sum.sigma2 + delta * (val - new_mean), new_count};
}

__device__
WelfordDataLN cuWelfordCombine(
  const WelfordDataLN dataB,
  const WelfordDataLN dataA
) {
    using U = decltype(dataB.count);
    U delta = dataB.mean - dataA.mean;
    U count = dataA.count + dataB.count;
    U mean, sigma2;
    if (count > decltype(dataB.count){0}) {
      // TODO: should this use __fdividef?
      auto fn_rcp = [](auto a) {return 1.0f / a;};
      auto coef = fn_rcp(count); //NB we don't use --use_fast_math, but this is emulation, 1./count goes to intrinsic, `* coef` is multiplication, instead of slow fp division
      auto nB = dataB.count * coef;
      // Welford increment, not a weighted average of the two means: the rounding
      // of nA and nB does not guarantee nA+nB == 1, even with an exact reciprocal.
      mean = (dataA.count == U(0)) ? dataB.mean : dataA.mean + delta * nB;
      sigma2 = dataA.sigma2 + dataB.sigma2 + delta * delta * dataA.count * nB;
    } else {
      mean = U(0);
      sigma2 = U(0);
    }
    return {mean, sigma2, count};
}

__device__ WelfordDataLN compute_stats(
  const float*  __restrict__ X,
  const int N,
  float * buf
  ) {
    //X points to the row to read
    using vec_t = aligned_vector;
    using acc_t = float;
    const vec_t * X_vec = reinterpret_cast<const vec_t*>(X);
    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec_to_read = N/vec_size;
    WelfordDataLN wd(0.f, 0.f, 0.f);
    //no tail, we check that N is multiple of vec_size
    for (int i = thrx; i < n_vec_to_read; i += numx) {
      vec_t data = X_vec[i];
      #pragma unroll
      for (int ii=0; ii < vec_size; ii++){
        wd = cuWelfordOnlineSum(static_cast<acc_t>(data.val[ii]), wd);
      }
    }
    // intra-warp reduction
    for (int offset = (C10_WARP_SIZE >> 1); offset > 0; offset >>= 1) {
        WelfordDataLN wdB{WARP_SHFL_DOWN(wd.mean, offset), WARP_SHFL_DOWN(wd.sigma2, offset), WARP_SHFL_DOWN(wd.count, offset)};
        wd = cuWelfordCombine(wd, wdB);
    }
    // threadIdx.x == 0 has correct values for each warp
    // inter-warp reductions
    if (blockDim.y > 1) {
      float * meansigmabuf = buf;
      float * countbuf = buf + blockDim.y;
      for (int offset = blockDim.y/2;  offset > 0;  offset /= 2) {
        // upper half of warps write to shared
        if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2*offset) {
          const int wrt_y = threadIdx.y - offset;
          meansigmabuf[2*wrt_y] = wd.mean;
          meansigmabuf[2*wrt_y+1] = wd.sigma2;
          countbuf[wrt_y] = wd.count;
        }
        __syncthreads();
        // lower half merges
        if (threadIdx.x == 0 && threadIdx.y < offset) {
          WelfordDataLN wdB{meansigmabuf[2*threadIdx.y],
                          meansigmabuf[2*threadIdx.y+1],
                          countbuf[threadIdx.y]};
          wd = cuWelfordCombine(wd, wdB);
        }
        __syncthreads();
      }
      if (threadIdx.x == 0 && threadIdx.y ==0) {
        meansigmabuf[0] = wd.mean;
        meansigmabuf[1] = wd.sigma2/float(N);
      }
      __syncthreads();
      return WelfordDataLN{meansigmabuf[0], meansigmabuf[1],0.f};

    } else {
      return WelfordDataLN{WARP_SHFL(wd.mean,0), WARP_SHFL(wd.sigma2,0)/float(N), 0.f};
    }
}


__device__ __inline__ void vectorized_layer_norm_kernel_impl(
  const int N,
  float eps,
  const  float* __restrict__ X,
  const  float* gamma,
  const  float* beta,
  float* mean,
  float* rstd,
  float* Y){
    extern __shared__ float s_data[]; //if we made smem WelfordDataLN type, there would be bank conflicts,
    //as one thread would have to write 3 consecutive floats
    auto i1 = blockIdx.x;
    const int64_t row_offset = static_cast<int64_t>(i1) * static_cast<int64_t>(N);
    const float * block_row = X + row_offset;
    WelfordDataLN wd = compute_stats(block_row, N, s_data);

    using vec_t = aligned_vector;
    const vec_t * X_vec = reinterpret_cast<const vec_t*>(block_row);
    const vec_t * gamma_vec = (gamma != nullptr) ? reinterpret_cast<const vec_t*>(gamma) : nullptr;
    const vec_t * beta_vec = (beta != nullptr) ? reinterpret_cast<const vec_t*>(beta) : nullptr;
    vec_t * Y_vec = reinterpret_cast<vec_t*>(Y + row_offset);

    const int numx = blockDim.x * blockDim.y;
    const int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    const int n_vec_to_read = N/vec_size;

    float rstd_val = c10::cuda::compat::rsqrt(wd.sigma2 + eps);

    // No tail, N is guaranteed to be multiple of vec size
    for (int i = thrx; i < n_vec_to_read; i += numx) {
      vec_t data = X_vec[i];
      vec_t out;

      // Computation is performed in T_ACC, X is cast to T_ACC and result is implicitly cast to T
      if (gamma_vec != nullptr && beta_vec != nullptr) {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
            out.val[ii] = static_cast<float>(gamma_vec[i].val[ii]) * (rstd_val * (static_cast<float>(data.val[ii]) - wd.mean))
              + static_cast<float>(beta_vec[i].val[ii]);
        }
      } else if (gamma_vec != nullptr) {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
            out.val[ii] = static_cast<float>(gamma_vec[i].val[ii]) * (rstd_val * (static_cast<float>(data.val[ii]) - wd.mean));
        }
      } else if (beta_vec != nullptr) {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
            out.val[ii] = (rstd_val * (static_cast<float>(data.val[ii]) - wd.mean)) + static_cast<float>(beta_vec[i].val[ii]);
        }
      } else {
        #pragma unroll
        for (int ii=0; ii < vec_size; ii++){
            out.val[ii] = rstd_val * (static_cast<float>(data.val[ii]) - wd.mean);
        }
      }
      Y_vec[i] = out;
    }
    if (thrx == 0) {
      mean[i1] = wd.mean;
      rstd[i1] = rstd_val;
    }
}

//to avoid windows SFINAE errors
__global__ void vectorized_layer_norm_kernel(
  const  float* __restrict__ X,
  const  float* gamma,
  const  float* beta,
  float* ret1,
  float* ret2,
  float* ret0){
    const int N = 260;
    const float eps = 1e-05f;
    vectorized_layer_norm_kernel_impl(N, eps, X, gamma, beta, ret1, ret2, ret0);
  }

}  // namespace
}  // namespace at::native
