// PyTorch aten/src/ATen/native/cuda/group_norm_kernel.cu @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 45-98 (RowwiseMomentsContiguousCUDAKernel), as launched by GroupNormKernelImplInternal
// (lines 818-997, contiguous branch, lines 905-915), instantiated for
//   VecSize = kVecSize = 16 / sizeof(float) = 4, T = float, T_ACC = acc_type<float, true> = float
//   (fp32 input; N = 2, C = 4, HxW = 16, group = 2, eps = 1e-5)
// Helpers inlined at the same commit from:
//   aten/src/ATen/native/SharedReduceOps.h   (WelfordData, WelfordOps)
//   aten/src/ATen/native/cuda/block_reduce.cuh (Block1D, WarpReduce, BlockReduce)
//   aten/src/ATen/cuda/DeviceUtils.cuh       (WARP_SHFL_DOWN, CUDA branch)
//   aten/src/ATen/native/cuda/DeviceSqrt.cuh  (device_sqrt, CUDA branch)
//   aten/src/ATen/native/cuda/MemoryAccess.cuh (aligned_vector)
//   c10/cuda/CUDAMathCompat.h                 (c10::cuda::compat::rsqrt(float))
//   torch/headeronly/macros/Macros.h          (C10_WARP_SIZE, C10_HOST_DEVICE, ... for !USE_ROCM)
// See NOTES.md for every change.
//
// The output Y of group norm is NOT computed here: upstream computes it afterwards with
// ComputeFusedParamsCUDAKernel and a TensorIterator gpu_kernel (code generation). This file
// covers the statistics the pinned kernel writes: mean (ret0) and rstd (ret1), each [N, G].
//
// lemma: shape X 2 4 4 4
// lemma: shape ret0 2 2
// lemma: shape ret1 2 2
// lemma: shape mean_acc 2 2
// lemma: shape rstd_acc 2 2
// lemma: launch RowwiseMomentsContiguousCUDAKernel grid 4 block 32

// Port scaffolding (NOTES.md, NVRTC): no host headers. int64_t is a typedef; std::sqrt and
// std::pair come from libcudacxx.
typedef long long int64_t;
#include <cuda/std/cmath>
#include <cuda/std/utility>
namespace std { using namespace ::cuda::std; }

// --- torch/headeronly/macros/Macros.h (!USE_ROCM, __CUDACC__)
#define C10_HOST_DEVICE __host__ __device__
#define C10_DEVICE __device__
#define C10_WARP_SIZE 32
#define C10_WARP_SIZE_LOWER_BOUND 32
#define C10_WARP_SIZE_UPPER_BOUND 32

// --- c10/cuda/CUDAMathCompat.h (__CUDACC__, not __CUDACC_RTC__): rsqrt(float)
#define __MATH_FUNCTIONS_DECL__ inline C10_HOST_DEVICE
namespace c10::cuda::compat {
__MATH_FUNCTIONS_DECL__ float rsqrt(float x) {
  return ::rsqrtf(x);
}
}  // namespace c10::cuda::compat

namespace at::native {

// --- aten/src/ATen/native/cuda/DeviceSqrt.cuh (!USE_ROCM): device_sqrt<float>
__forceinline__ __device__ double device_sqrt(float val) {
  return std::sqrt(val);
}

// --- aten/src/ATen/cuda/DeviceUtils.cuh (!USE_ROCM): WARP_SHFL_DOWN<float>, WARP_SHFL_DOWN<int64_t>
__device__ __forceinline__ float WARP_SHFL_DOWN(float value, unsigned int delta, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_down_sync(mask, value, delta, width);
}

__device__ __forceinline__ int64_t WARP_SHFL_DOWN(int64_t value, unsigned int delta, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_down_sync(mask, value, delta, width);
}

// --- aten/src/ATen/native/SharedReduceOps.h: WelfordData<float, int64_t>
struct WelfordData {
  float mean;
  float m2;
  int64_t n;
  float nf;

  C10_HOST_DEVICE WelfordData() : mean(0), m2(0), n(0), nf(0) {}

  C10_HOST_DEVICE WelfordData(
      float mean,
      float m2,
      int64_t n,
      float nf)
      : mean(mean), m2(m2), n(n), nf(nf) {}
};

// --- aten/src/ATen/native/SharedReduceOps.h:
//     WelfordOps<float, float, int64_t, std::pair<float, float>> (__CUDACC__)
struct WelfordOps {
  float correction;
  bool take_sqrt;
 public:
  using acc_t = WelfordData;
  inline C10_DEVICE acc_t reduce(acc_t acc, float data, int64_t /*idx*/) const {
    // We accumulate n in index_t to avoid cumulative rounding error, but still
    // need nf for use in combine where int32 may overflow.
    int64_t new_n = acc.n + 1;
    float new_nf = static_cast<float>(new_n);
    float delta = data - acc.mean;
    float new_mean = acc.mean + delta / new_nf;
    float new_delta = data - new_mean;
    return {
      new_mean,
      acc.m2 + delta * new_delta,
      new_n,
      new_nf,
    };
  }
  inline C10_DEVICE acc_t combine(acc_t a, acc_t b) const {
    if (a.nf == 0) {
      return b;
    }
    if (b.nf == 0) {
      return a;
    }
    float delta = b.mean - a.mean;
    float new_count = a.nf + b.nf;
    float nb_over_n = b.nf / new_count;
    return {
      a.mean + delta * nb_over_n,
      a.m2 + b.m2 + delta * delta * a.nf * nb_over_n,
      // setting acc.n as -1 since acc.n might not be able to represent the count
      // correctly within its range, setting it to -1 to avoid confusion
      -1,
      new_count
    };
  }
  inline C10_DEVICE std::pair<float, float> project(acc_t acc) const {
    const auto mean = static_cast<float>(acc.mean);
    const auto divisor = acc.nf > correction ? acc.nf - correction : 0;
    const auto var = acc.m2 / divisor;
    std::pair<float, float> results(take_sqrt ? device_sqrt(var) : var, mean);
    return results;
  }

  static C10_DEVICE acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }

  inline __device__ acc_t warp_shfl_down(acc_t acc, int offset) const {
    return {
      WARP_SHFL_DOWN(acc.mean, offset)
      , WARP_SHFL_DOWN(acc.m2, offset)
      , WARP_SHFL_DOWN(acc.n, offset)
      , WARP_SHFL_DOWN(acc.nf, offset)
    };
  }
  C10_HOST_DEVICE WelfordOps(float correction, bool take_sqrt)
      : correction(correction), take_sqrt(take_sqrt) {}
};

namespace memory {
// --- aten/src/ATen/native/cuda/MemoryAccess.cuh: aligned_vector<float, 4>
struct alignas(sizeof(float) * 4) aligned_vector {
  float val[4];
};
}  // namespace memory

namespace cuda_utils {
// --- aten/src/ATen/native/cuda/block_reduce.cuh
struct Block1D {
    static __forceinline__ __device__ int Tid() { return threadIdx.x; }

    static __forceinline__ __device__ int Warps() {
        return blockDim.x / C10_WARP_SIZE;
    }
};

// WarpReduce<WelfordData<float, int64_t>, WelfordOps<...>>
__inline__ __device__ WelfordData WarpReduce(WelfordData val, const WelfordOps& op) {
#pragma unroll
  for (int offset = (C10_WARP_SIZE >> 1); offset > 0; offset >>= 1) {
    val = op.combine(val, op.warp_shfl_down(val, offset));
  }
  return val;
}

// BlockReduce<WelfordData<float, int64_t>, WelfordOps<...>, Block1D>
__inline__ __device__ WelfordData
BlockReduce(WelfordData val, const WelfordOps& op, const WelfordData& identity_element, WelfordData* shared) {
  const int tid = Block1D::Tid();
  const int lid = tid % C10_WARP_SIZE;
  const int wid = tid / C10_WARP_SIZE;
  val = WarpReduce(val, op);
  __syncthreads(); // prevent races when BlockReduces are called in a row.
  if (lid == 0) {
    shared[wid] = val;
  }
  __syncthreads();
  val = (tid < Block1D::Warps()) ? shared[lid] : identity_element;
  if (wid == 0) {
    val = WarpReduce(val, op);
  }
  return val;
}
}  // namespace cuda_utils

// --- aten/src/ATen/native/cuda/group_norm_kernel.cu lines 45-98:
//     RowwiseMomentsContiguousCUDAKernel<4, float, float>
__global__ void RowwiseMomentsContiguousCUDAKernel(
    const float* __restrict__ X,
    float* __restrict__ ret0,
    float* __restrict__ ret1,
    float* __restrict__ mean_acc,
    float* __restrict__ rstd_acc) {
  const int64_t N = 32;      // D * HxW = 2 * 16
  const float eps = 1e-05f;  // static_cast<float>(1e-5)
  using WelfordType = WelfordData;
  using WelfordOp = WelfordOps;

  const int64_t i = blockIdx.x;
  WelfordOp welford_op = {/*correction=*/0, /*take_sqrt=*/false};
  WelfordType val(0, 0, 0, 0);
  using LoadT = memory::aligned_vector;
  const auto* X_vec = reinterpret_cast<const LoadT*>(X + i * N);
  const int64_t N_vec = N / 4;
  for (int64_t j = threadIdx.x; j < N_vec; j += blockDim.x) {
    const LoadT values = X_vec[j];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      val = welford_op.reduce(
          val, static_cast<float>(values.val[k]), j * 4 + k);
    }
  }
  if (blockDim.x <= C10_WARP_SIZE) {
    val = cuda_utils::WarpReduce(val, welford_op);
  } else {
    // Use a byte array with alignas instead of a __shared__ WelfordType array
    // directly, because nvcc warns on non-trivial constructors in __shared__.
    // alignas must precede __shared__; HIP's clang rejects it placed between
    // __shared__ and the type.
    alignas(WelfordType) __shared__ char
        val_shared[sizeof(WelfordType) * C10_WARP_SIZE_UPPER_BOUND];
    WelfordType* val_shared_ptr = reinterpret_cast<WelfordType*>(val_shared);
    val = cuda_utils::BlockReduce(
        val,
        welford_op,
        /*identity_element=*/WelfordType(0, 0, 0, 0),
        val_shared_ptr);
  }
  if (threadIdx.x == 0) {
    auto [m2, m1] = welford_op.project(val);
    float rstd_val = c10::cuda::compat::rsqrt(m2 + static_cast<float>(eps));
    ret0[i] = m1;
    ret1[i] = rstd_val;
  }
}

}  // namespace at::native
