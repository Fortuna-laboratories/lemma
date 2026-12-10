// PyTorch aten/src/ATen/native/cuda/fused_adam_utils.cuh @ 7ae3cf1096b3714a72aba1faaaadda1f24dd4c90,
// lines 91-278 (adam_math, FusedAdamMathFunctor), run by multi_tensor_apply_kernel
// (aten/src/ATen/native/cuda/MultiTensorApply.cuh lines 145-154) as launched by
// multi_tensor_apply_for_fused_optimizer<4> from _fused_adam_cuda_impl_common<ADAM_MODE::ADAMW, false>
// (fused_adam_utils.cuh lines 555-658) for _fused_adamw_cuda_impl_ (fused_adamw_impl.cu, the
// double-lr overload), instantiated for
//   scalar_type = float, opmath_t = float, depth = 4, adam_mode = ADAM_MODE::ADAMW, amsgrad = false,
//   T = FusedOptimizerTensorListMetadata<4>, U = FusedAdamMathFunctor<float, 4, ADAMW, false>,
//   ArgTypes = (const float*, double, double, double, double, double, bool, const float*, const float*),
//   CUDA 12.x build (CUDART_VERSION < 13000, USE_ROCM not defined).
// Call: torch.optim.AdamW(nn.Linear(64, 64).parameters(), lr=1e-3, fused=True).step(), fp32, no
// GradScaler: params [64, 64] and [64], lr = 1e-3, betas = (0.9, 0.999), weight_decay = 1e-2,
// eps = 1e-8, maximize = False, steps = 3.
// Helpers inlined from the same commit: kILP / kChunkSize / kBlockSize, depth_to_max_tensors_fused,
// depth_to_max_blocks, block_index_t, is_aligned, load_store, FusedOptimizerTensorListMetadata
// (MultiTensorApply.cuh), init_args / load_args / store_args (ForeachFunctors.cuh), aligned_vector
// (MemoryAccess.cuh), pow_ (Pow.cuh), C10_LAUNCH_BOUNDS_1 / C10_DEVICE (torch/headeronly/macros/Macros.h).
// The metadata struct argument and the scalar arguments are built as locals with the values the
// host gives them at these shapes. See NOTES.md for every change.
//
// lemma: shape param0 64 64
// lemma: shape param1 64
// lemma: shape grad0 64 64
// lemma: shape grad1 64
// lemma: shape exp_avg0 64 64
// lemma: shape exp_avg1 64
// lemma: shape exp_avg_sq0 64 64
// lemma: shape exp_avg_sq1 64
// lemma: shape step0 1
// lemma: shape step1 1
// lemma: update ret0 param0
// lemma: update ret1 param1
// lemma: update ret2 exp_avg0
// lemma: update ret3 exp_avg1
// lemma: update ret4 exp_avg_sq0
// lemma: update ret5 exp_avg_sq1
// lemma: launch multi_tensor_apply_kernel grid 2 block 512

typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

#include <cuda/std/utility>
#include <cuda/std/cmath>
namespace std { using namespace ::cuda::std; using ::fma; }

// --- torch/headeronly/macros/Macros.h lines 287-292 (CUDA)
// CUDA_MAX_THREADS_PER_BLOCK is same for all architectures currently
constexpr uint32_t CUDA_MAX_THREADS_PER_BLOCK = 1024;
// CUDA_THREADS_PER_BLOCK_FALLBACK is the "canonical fallback" choice of block
// size. 256 is a good number for this fallback and should give good occupancy
// and versatility across all architectures.
constexpr uint32_t CUDA_THREADS_PER_BLOCK_FALLBACK = 256;

// --- aten/src/ATen/native/cuda/MultiTensorApply.cuh lines 20-22
static constexpr int64_t kILP = 4;
static constexpr int64_t kChunkSize = 65536;
static constexpr int64_t kBlockSize = 512;

// --- MultiTensorApply.cuh lines 52, 57, 58 (the CUDART_VERSION < 13000 branch), the tables used here
static constexpr int32_t depth_to_max_blocks[5] = {320, 320, 320, 320, 320};
static constexpr int32_t depth_to_max_tensors_fused[5] = {110, 64, 48, 36, 30};
using block_index_t = unsigned char;

// --- MultiTensorApply.cuh lines 61-65: is_aligned<float>
__device__ __forceinline__ bool is_aligned(float* p) {
  return ((uint64_t)p) % (kILP * sizeof(float)) == 0;
}

// --- aten/src/ATen/native/cuda/MemoryAccess.cuh lines 209-213: aligned_vector<float, 4>
// aligned vector generates vectorized load/store on CUDA
struct alignas(sizeof(float) * 4) aligned_vector_float_4 {
  float val[4];
};

// --- MultiTensorApply.cuh lines 67-75: load_store<float>
__device__ __forceinline__ void load_store(
    float* dst,
    float* src,
    int64_t dst_offset,
    int64_t src_offset) {
  using LT = aligned_vector_float_4;
  ((LT*)dst)[dst_offset] = ((LT*)src)[src_offset];
}

// --- MultiTensorApply.cuh lines 125-143: FusedOptimizerTensorListMetadata<4>
// NOTE(crcrpar): This is a conservative resolution to handle `state_steps`
// whose each element is `at::Tensor` of 1 element representing the number of
// `step`s called so far.
// We're aware this struct overflows the kernel arg limit at n=1 (4244 bytes),
// but our current fused optimizers only instantiate at n>=4 so it's not a
// concern (yet).
struct FusedOptimizerTensorListMetadata_4 {
  static constexpr int32_t max_tensors_per_launch =
      depth_to_max_tensors_fused[4 - 1];
  static constexpr int32_t max_blocks_per_launch = depth_to_max_blocks[4 - 1];
  const void* addresses[4][max_tensors_per_launch];
  int64_t numel_for_tensor[max_tensors_per_launch];
  const void* state_steps_addresses[max_tensors_per_launch];
  block_index_t block_to_tensor[max_blocks_per_launch];
  int32_t block_to_chunk[max_blocks_per_launch];
  int32_t start_tensor_this_launch;
};

// --- aten/src/ATen/native/cuda/Pow.cuh lines 40-43 (non-MSVC, non-libc++): pow_<float, float>
static inline __host__ __device__ float pow_(float base, float exp) {
  return ::pow(base, exp);
}

// --- aten/src/ATen/native/cuda/ForeachFunctors.cuh lines 61-78:
// init_args<4, float> for FusedOptimizerTensorListMetadata<4>
__device__ bool init_args(
    float** args,
    FusedOptimizerTensorListMetadata_4& tl,
    const int64_t chunk_idx,
    const int64_t chunk_size,
    const int64_t tensor_loc) {
  bool all_aligned = true;
  for (int i = 0; i < 4; i++) {
    args[i] = (float*)tl.addresses[i][tensor_loc];
    args[i] += chunk_idx * chunk_size;

    if (!is_aligned(args[i])) {
      all_aligned = false;
    }
  }
  return all_aligned;
}

// --- ForeachFunctors.cuh lines 108-125: load_args<4, float>
__device__ void load_args(
    float r_args[][kILP],
    float** args,
    const int64_t i_start,
    const int64_t chunk_size,
    const int64_t n) {
#pragma unroll
  for (int ii = 0; ii < kILP; ii++) {
    const auto i = i_start + threadIdx.x + ii * blockDim.x;
    for (int r_index = 0; r_index < 4; r_index++) {
      r_args[r_index][ii] = 0;
      if (i < n && i < chunk_size) {
        r_args[r_index][ii] = args[r_index][i];
      }
    }
  }
}

// --- ForeachFunctors.cuh lines 164-177: store_args<float>
__device__ void store_args(
    float* dst,
    float* src,
    const int64_t i_start,
    const int64_t chunk_size,
    const int64_t n) {
#pragma unroll
  for (int ii = 0; ii < kILP; ii++) {
    const int64_t i = i_start + threadIdx.x + ii * blockDim.x;
    if (i < n && i < chunk_size)
      dst[i] = src[ii];
  }
}

// --- fused_adam_utils.cuh lines 79-83
constexpr uint8_t kParamIdx = 0;
constexpr uint8_t kGradIdx = 1;
constexpr uint8_t kExpAvgIdx = 2;
constexpr uint8_t kExpAvgSqIdx = 3;
constexpr uint8_t kMaxExpAvgSqIdx = 4;

// --- fused_adam_utils.cuh lines 85-163: adam_math<float, float, 4, ADAM_MODE::ADAMW, false>
__device__ inline void adam_math(
    float r_args[4][kILP],
    const float& lr,
    const float& beta1,
    const float& beta2,
    const float& weight_decay,
    const float& eps,
    const bool& maximize,
    const float* grad_scale_ptr,
    const float* found_inf_ptr,
    const float& bias_correction1,
    const float& bias_correction2_sqrt) {
#pragma unroll
  for (int ii = 0; ii < kILP; ii++) {
    // Load values.
    auto param = static_cast<float>(r_args[kParamIdx][ii]);
    auto grad = static_cast<float>(r_args[kGradIdx][ii]);
    auto exp_avg = static_cast<float>(r_args[kExpAvgIdx][ii]);
    auto exp_avg_sq = static_cast<float>(r_args[kExpAvgSqIdx][ii]);
    float max_exp_avg_sq;

    // Scale gradient for AMP.
    if (grad_scale_ptr) {
      grad /= (static_cast<float>(*grad_scale_ptr));
    }
    const float grad_to_store = grad;

    if (maximize) {
      grad = -grad;
    }

    // Update param, grad, 1st and 2nd order momentum.
    if (weight_decay != 0) {
      param -= lr * weight_decay * param;
    }
    exp_avg = std::fma(beta1, exp_avg, std::fma(-beta1, grad, grad));
    exp_avg_sq =
        std::fma(beta2, exp_avg_sq, std::fma(-beta2, grad * grad, grad * grad));
    const float step_size = lr / bias_correction1;
    float denom;
    denom = (std::sqrt(exp_avg_sq) / bias_correction2_sqrt) + eps;
    param -= step_size * exp_avg / denom;

    // Store results.
    r_args[kParamIdx][ii] = param;
    if (grad_scale_ptr) {
      r_args[kGradIdx][ii] = grad_to_store;
    }
    r_args[kExpAvgIdx][ii] = exp_avg;
    r_args[kExpAvgSqIdx][ii] = exp_avg_sq;
  }
}

// --- fused_adam_utils.cuh lines 165-278: FusedAdamMathFunctor<float, 4, ADAM_MODE::ADAMW, false>
// [note: Conditional Gradient Store when `optimizer.step` is called by
// GradScaler] When a user is training their model(s) with an FP16 AMP recipe,
// parameter updates are done via `grad_scaler.step(optimizer)` instead of
// `optimizer.step()`. For most optimizers, GradScaler unscales gradients on
// behalf of those optimizers. Also, before `.step`, it makes sure that all the
// gradients involved are finite, which incurs a device sync. On the other hand,
// fused optimizers set their member variable of `_step_supports_amp_scaling` to
// `True` in order to remove the device sync above. This means that fused
// optimizers have to have their CUDA kernels (a) unscale gradients and (b) skip
// parameter updates accordingly. To be functionally on par with `torch.optim`
// optimizers and `_multi_tensor` ones, the kernel below writes out gradients
// only when `grad_scale_ptr != nullptr.
struct FusedAdamMathFunctor_float_4_ADAMW_false {
  using opmath_t = float;

  __device__ __forceinline__ void operator()(
      int64_t chunk_size,
      FusedOptimizerTensorListMetadata_4& tl,
      const float* lr_ptr,
      const double& lr,
      const double& beta1,
      const double& beta2,
      const double& weight_decay,
      const double& eps,
      const bool& maximize,
      const float* grad_scale_ptr,
      const float* found_inf_ptr) {
    const auto tensor_loc = tl.block_to_tensor[blockIdx.x];
    const auto chunk_idx = tl.block_to_chunk[blockIdx.x];

    const auto lr_opmath =
        lr_ptr ? static_cast<opmath_t>(*lr_ptr) : static_cast<opmath_t>(lr);
    const auto beta1_opmath = static_cast<opmath_t>(beta1);
    const auto beta2_opmath = static_cast<opmath_t>(beta2);
    const auto weight_decay_opmath = static_cast<opmath_t>(weight_decay);
    const auto eps_opmath = static_cast<opmath_t>(eps);

    if (found_inf_ptr && *found_inf_ptr == 1) {
      return;
    }
    const auto [bias_correction1, bias_correction2_sqrt] =
        [&]() -> std::pair<opmath_t, opmath_t> {
      auto step_count = static_cast<opmath_t>(*reinterpret_cast<const float*>(
          tl.state_steps_addresses[tensor_loc]));

      const opmath_t bias_correction1 =
          1 - pow_(beta1_opmath, step_count);

      const opmath_t bias_correction2 =
          1 - pow_(beta2_opmath, step_count);
      const opmath_t bias_correction2_sqrt = std::sqrt(bias_correction2);

      return {bias_correction1, bias_correction2_sqrt};
    }();

    float* args[4];
    float r_args[4][kILP];
    const auto n = tl.numel_for_tensor[tensor_loc] - chunk_idx * chunk_size;

    const bool all_aligned{
        init_args(args, tl, chunk_idx, chunk_size, tensor_loc)};

    if ((n % kILP == 0) && (chunk_size % kILP == 0) && all_aligned) {
      for (int64_t i_start = threadIdx.x;
           i_start * kILP < n && i_start * kILP < chunk_size;
           i_start += blockDim.x) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          load_store(r_args[i], args[i], 0, i_start);
        }
        adam_math(
            r_args,
            lr_opmath,
            beta1_opmath,
            beta2_opmath,
            weight_decay_opmath,
            eps_opmath,
            maximize,
            grad_scale_ptr,
            found_inf_ptr,
            bias_correction1,
            bias_correction2_sqrt);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          if (i != kGradIdx || grad_scale_ptr) {
            load_store(args[i], r_args[i], i_start, 0);
          }
        }
      }
    } else {
      for (int64_t i_start = 0; i_start < n && i_start < chunk_size;
           i_start += blockDim.x * kILP) {
        load_args(r_args, args, i_start, chunk_size, n);
        adam_math(
            r_args,
            lr_opmath,
            beta1_opmath,
            beta2_opmath,
            weight_decay_opmath,
            eps_opmath,
            maximize,
            grad_scale_ptr,
            found_inf_ptr,
            bias_correction1,
            bias_correction2_sqrt);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          if (i != kGradIdx || grad_scale_ptr) {
            store_args(args[i], r_args[i], i_start, chunk_size, n);
          }
        }
      }
    }
  }
};

// --- MultiTensorApply.cuh lines 145-154: multi_tensor_apply_kernel<FusedOptimizerTensorListMetadata<4>,
// FusedAdamMathFunctor<float, 4, ADAMW, false>, const float*, double, double, double, double, double,
// bool, const float*, const float*>, C10_LAUNCH_BOUNDS_1(kBlockSize) expanded.
// The by-value arguments tensorListMeta, callable and args... are locals holding what
// multi_tensor_apply_entries / _fused_adam_cuda_impl_common pass at these shapes.
__global__ void __launch_bounds__((
    ((kBlockSize) <= CUDA_MAX_THREADS_PER_BLOCK) ? (kBlockSize)
                                                 : CUDA_THREADS_PER_BLOCK_FALLBACK))
multi_tensor_apply_kernel(
    float* param0,
    float* param1,
    const float* grad0,
    const float* grad1,
    float* exp_avg0,
    float* exp_avg1,
    float* exp_avg_sq0,
    float* exp_avg_sq1,
    const float* step0,
    const float* step1) {
  FusedOptimizerTensorListMetadata_4 tensorListMeta = {
      {{param0, param1}, {grad0, grad1}, {exp_avg0, exp_avg1}, {exp_avg_sq0, exp_avg_sq1}},
      {4096, 64},
      {step0, step1},
      {0, 1},
      {0, 0}};
  FusedAdamMathFunctor_float_4_ADAMW_false callable;
  const float* lr_ptr = nullptr;
  const double lr = 0.001;
  const double beta1 = 0.9;
  const double beta2 = 0.999;
  const double weight_decay = 0.01;
  const double eps = 1e-08;
  const bool maximize = false;
  const float* grad_scale_ptr = nullptr;
  const float* found_inf_ptr = nullptr;
  // Hand the chunk information to the user-supplied functor to process however
  // it likes.
  callable(kChunkSize, tensorListMeta, lr_ptr, lr, beta1, beta2, weight_decay, eps, maximize,
           grad_scale_ptr, found_inf_ptr);
}
