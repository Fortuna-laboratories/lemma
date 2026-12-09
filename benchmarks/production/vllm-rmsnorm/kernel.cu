// vLLM csrc/layernorm_kernels.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 14-101
// (rms_norm_kernel), as launched by rms_norm (lines 222-290), instantiated for
//   scalar_t = float, VEC_SIZE = 4 (= gcd(16 / sizeof(float), hidden_size)), NUM_DIMS = 2,
//   HasWeight = true   (1-D weight: weight_stride = 0; epsilon = 1e-6)
// Helpers inlined from csrc/quantization/vectorization.cuh, csrc/quantization/vectorization_utils.cuh
// and csrc/cub_helpers.h at the same commit. CUB is kept as a call (minimal declarations below).
// See NOTES.md.
//
// lemma: shape input 2 8
// lemma: shape weight 8
// lemma: shape ret 2 8
// lemma: launch rms_norm grid 2 block 2

#include <cstdint>

// --- minimal declarations for the external CUB / libcu++ library (not upstream code; blocker) ---
namespace cuda {
namespace std {
template <class T = void>
struct plus;
template <>
struct plus<void> {
  template <class A, class B>
  __device__ auto operator()(A a, B b) const -> decltype(a + b);
};
}  // namespace std
}  // namespace cuda
namespace cub {
template <typename T, int BLOCK_DIM_X>
class BlockReduce {
 public:
  struct TempStorage {
    T storage[BLOCK_DIM_X];
  };
  __device__ BlockReduce(TempStorage& temp_storage);
  template <typename ReductionOp>
  __device__ T Reduce(T input, ReductionOp reduction_op, int num_valid);
};
}  // namespace cub

// --- csrc/cub_helpers.h (CUB_VERSION >= 200800 branch)
using CubAddOp = cuda::std::plus<>;

// --- csrc/quantization/vectorization.cuh: vec_n_t<float, 4>
struct __align__(4 * sizeof(float)) vec_n_t_float_4 {
  float val[4];
};

// --- csrc/quantization/vectorization_utils.cuh: vectorize_read_with_alignment<4, float, VecOp, ScaOp>
// (VecOp / ScaOp are the lambdas of the kernel, whose types cannot be named, so they stay template
// parameters)
template <typename VecOp, typename ScaOp>
__device__ inline void vectorize_read_with_alignment(const float* in, int len,
                                                     int tid, int stride,
                                                     VecOp&& vec_op,
                                                     ScaOp&& scalar_op) {
  constexpr int WIDTH = 4 * sizeof(float);
  uintptr_t addr = reinterpret_cast<uintptr_t>(in);

  // fast path when the whole region is already aligned
  bool can_vec = ((addr & (WIDTH - 1)) == 0) && ((len & (4 - 1)) == 0);
  if (can_vec) {
    int num_vec = len / 4;

    using vin_t = vec_n_t_float_4;
    auto* v_in = reinterpret_cast<const vin_t*>(in);

    for (int i = tid; i < num_vec; i += stride) {
      vin_t tmp = v_in[i];
      vec_op(tmp);
    }
    return;
  }

  int misalignment_offset = addr & (WIDTH - 1);
  int alignment_bytes = WIDTH - misalignment_offset;
  int prefix_elems = alignment_bytes & (WIDTH - 1);
  prefix_elems /= sizeof(float);
  prefix_elems = min(prefix_elems, len);

  // 1. handle the possibly unaligned prefix with scalar access.
  for (int i = tid; i < prefix_elems; i += stride) {
    scalar_op(in[i]);
  }

  in += prefix_elems;
  len -= prefix_elems;

  int num_vec = len / 4;
  using vin_t = vec_n_t_float_4;
  auto* v_in = reinterpret_cast<const vin_t*>(in);

  // 2. vectorized traversal of the main aligned region.
  for (int i = tid; i < num_vec; i += stride) {
    vec_op(v_in[i]);
  }

  // 3. handle remaining tail elements.
  int tail_start = num_vec * 4;
  for (int i = tid + tail_start; i < len; i += stride) {
    scalar_op(in[i]);
  }
}

// --- csrc/layernorm_kernels.cu: rms_norm_kernel<float, 4, 2, true> (lines 14-101)
__global__ void rms_norm(
    float* __restrict__ ret,             // [..., hidden_size]
    const float* __restrict__ input,     // [..., hidden_size]
    const float* __restrict__ weight) {  // [hidden_size]
  const int64_t input_stride_d2 = 8;
  const int64_t input_stride_d3 = 0;
  const int64_t input_stride_d4 = 0;
  const int64_t input_shape_d2 = 0;
  const int64_t input_shape_d3 = 0;
  const int64_t weight_stride = 0;
  const float epsilon = 1e-06f;
  const int num_tokens = 2;
  const int hidden_size = 8;
  __shared__ float s_variance;
  float variance = 0.0f;
  const float* input_row;
  const float* weight_row;
  // 2D for layernorm normal case [batch_size, hidden]
  input_row = input + blockIdx.x * input_stride_d2;
  weight_row = weight + blockIdx.x * weight_stride;

  auto vec_op = [&variance](const vec_n_t_float_4& vec) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float x = static_cast<float>(vec.val[i]);
      variance += x * x;
    }
  };
  auto scalar_op = [&variance](const float& val) {
    float x = static_cast<float>(val);
    variance += x * x;
  };
  vectorize_read_with_alignment(
      input_row, hidden_size, threadIdx.x, blockDim.x, vec_op, scalar_op);

  using BlockReduce = cub::BlockReduce<float, 1024>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  variance = BlockReduce(reduceStore).Reduce(variance, CubAddOp{}, blockDim.x);

  if (threadIdx.x == 0) {
    s_variance = rsqrtf(variance / hidden_size + epsilon);
  }
  __syncthreads();

  const int64_t token_idx = blockIdx.x;
  float* out_row = ret + token_idx * hidden_size;
  auto* v_in = reinterpret_cast<const vec_n_t_float_4*>(input_row);
  auto* v_w = reinterpret_cast<const vec_n_t_float_4*>(weight_row);
  auto* v_out = reinterpret_cast<vec_n_t_float_4*>(out_row);
  for (int i = threadIdx.x; i < hidden_size / 4; i += blockDim.x) {
    vec_n_t_float_4 dst;
    vec_n_t_float_4 src1 = v_in[i];
    vec_n_t_float_4 src2;
    src2 = v_w[i];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float x = static_cast<float>(src1.val[j]);
      float w = static_cast<float>(src2.val[j]);
      dst.val[j] = static_cast<float>(x * s_variance * w);
    }
    v_out[i] = dst;
  }
}
