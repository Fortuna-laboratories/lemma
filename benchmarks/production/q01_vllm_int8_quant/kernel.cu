// vLLM csrc/quantization/w8a8/int8/scaled_quant.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc,
// lines 10-37 (float_to_int8_rn) and 142-178 (dynamic_scaled_int8_quant_kernel), as launched by
// dynamic_scaled_int8_quant (lines 300-333) with azp absent (symmetric), instantiated for
//   scalar_t = float, scale_t = float   (CUDA path: USE_ROCM undefined)
// Helpers inlined from csrc/quantization/vectorization.cuh, csrc/quantization/vectorization_utils.cuh
// and csrc/cub_helpers.h at the same commit. CUB is kept as a call (minimal declarations below).
// See NOTES.md.
//
// lemma: shape input 2 32
// lemma: shape ret0 2 32
// lemma: shape ret1 2 1
// lemma: launch dynamic_scaled_int8_quant grid 2 block 32

#include <cstdint>
#include <type_traits>
#include <utility>

// --- minimal declarations for the external CUB / libcu++ library (not upstream code; blocker) ---
namespace cuda {
template <class T = void>
struct maximum;
template <>
struct maximum<void> {
  template <class A, class B>
  __device__ auto operator()(A a, B b) const -> decltype(a < b ? b : a);
};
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
using CubMaxOp = cuda::maximum<>;

// --- csrc/quantization/vectorization.cuh: vec_n_t<float, 16> and vec_n_t<int8_t, 16>
struct __align__(16 * sizeof(float)) vec_n_t_float_16 {
  float val[16];
};
struct __align__(16 * sizeof(int8_t)) vec_n_t_int8_t_16 {
  int8_t val[16];
};

// --- csrc/quantization/vectorization_utils.cuh: DefaultVecOp<16, float, int8_t, ScaOp>
template <typename ScaOp>
struct DefaultVecOp_16_float_int8_t {
  ScaOp scalar_op;

  __device__ __forceinline__ void operator()(
      vec_n_t_int8_t_16& dst, const vec_n_t_float_16& src) const {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      scalar_op(dst.val[i], src.val[i]);
    }
  }
};

// --- vectorization_utils.cuh: vectorize_with_alignment<16, float, int8_t, VecOp, ScaOp>
template <typename VecOp, typename ScaOp>
__device__ inline void vectorize_with_alignment(
    const float* in, int8_t* out, int len, int tid, int stride,
    VecOp&& vec_op,       // vec_n_t<InT,16> -> vec_n_t<OutT,16>
    ScaOp&& scalar_op) {  // InT -> OutT
  constexpr int WIDTH = 16 * sizeof(float);       // eg: 16 B
  constexpr int OUT_WIDTH = 16 * sizeof(int8_t);  // eg: 16 B
  uintptr_t addr = reinterpret_cast<uintptr_t>(in);
  uintptr_t out_addr = reinterpret_cast<uintptr_t>(out);

  // fast path when input and output are both fully aligned. The vector
  // load/store below go through vec_n_t<T, VEC_SIZE>, declared
  // __align__(VEC_SIZE * sizeof(T)), so each side must be aligned to its
  // own vector width. out is NOT generally co-aligned with in: e.g.
  // reshape_and_cache_flash writes KV-cache rows whose byte offset is a
  // multiple of head_size, which for head sizes that are not a multiple
  // of VEC_SIZE puts some rows off the vector-width boundary.
  bool can_vec = ((addr & (WIDTH - 1)) == 0) &&
                 ((out_addr & (OUT_WIDTH - 1)) == 0) &&
                 ((len & (16 - 1)) == 0);
  if (can_vec) {
    int num_vec = len / 16;

    using vin_t = vec_n_t_float_16;
    using vout_t = vec_n_t_int8_t_16;
    auto* v_in = reinterpret_cast<const vin_t*>(in);
    auto* v_out = reinterpret_cast<vout_t*>(out);

    for (int i = tid; i < num_vec; i += stride) {
      vout_t tmp;
      // Make a local copy of the entire pack
      vin_t src = v_in[i];  // <- encourages a single vector ld
      vec_op(tmp, src);
      v_out[i] = tmp;  // <- encourages a single vector st
    }
    return;
  }

  int misalignment_offset = addr & (WIDTH - 1);       // addr % 64
  int alignment_bytes = WIDTH - misalignment_offset;  // 64 - (addr % 64)
  int prefix_elems = alignment_bytes & (WIDTH - 1);   // handle 64
  prefix_elems /= sizeof(float);
  prefix_elems = min(prefix_elems, len);  // 0 ≤ prefix < 16

  // the prefix below aligns in; if that does not also align out (their
  // addresses differ modulo the vector width), vectorizing is impossible
  // and the whole copy must stay scalar.
  if (((out_addr + prefix_elems * sizeof(int8_t)) & (OUT_WIDTH - 1)) != 0) {
    for (int i = tid; i < len; i += stride) {
      scalar_op(out[i], in[i]);
    }
    return;
  }

  // 1. prefill the when it is unsafe to vectorize
  for (int i = tid; i < prefix_elems; i += stride) {
    scalar_op(out[i], in[i]);
  }

  in += prefix_elems;
  out += prefix_elems;
  len -= prefix_elems;

  int num_vec = len / 16;
  using vin_t = vec_n_t_float_16;
  using vout_t = vec_n_t_int8_t_16;
  auto* v_in = reinterpret_cast<const vin_t*>(in);
  auto* v_out = reinterpret_cast<vout_t*>(out);

  // 2. vectorize the main part
  for (int i = tid; i < num_vec; i += stride) {
    vout_t tmp;
    // Make a local copy of the entire pack
    vin_t src = v_in[i];  // <- encourages a single vector ld
    vec_op(tmp, src);
    v_out[i] = tmp;  // <- encourages a single vector st
  }

  // 3. handle the tail
  int tail_start = num_vec * 16;
  for (int i = tid + tail_start; i < len; i += stride) {
    scalar_op(out[i], in[i]);
  }
}

// --- vectorization_utils.cuh: vectorize_with_alignment<16, float, int8_t, ScaOp> (scalar_op only)
template <typename ScaOp>
__device__ __forceinline__ void vectorize_with_alignment(const float* in,
                                                         int8_t* out, int len,
                                                         int tid, int stride,
                                                         ScaOp&& scalar_op) {
  using Vec = DefaultVecOp_16_float_int8_t<std::decay_t<ScaOp>>;
  vectorize_with_alignment(in, out, len, tid, stride, Vec{scalar_op},
                           std::forward<ScaOp>(scalar_op));
}

// --- vectorization_utils.cuh: DefaultReadVecOp<16, float, ScaOp>
template <typename ScaOp>
struct DefaultReadVecOp_16_float {
  ScaOp scalar_op;

  __device__ __forceinline__ void operator()(
      const vec_n_t_float_16& src) const {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      scalar_op(src.val[i]);
    }
  }
};

// read-only version: iterate over the input with alignment guarantees
// --- vectorization_utils.cuh: vectorize_read_with_alignment<16, float, VecOp, ScaOp>
template <typename VecOp, typename ScaOp>
__device__ inline void vectorize_read_with_alignment(const float* in, int len,
                                                     int tid, int stride,
                                                     VecOp&& vec_op,
                                                     ScaOp&& scalar_op) {
  constexpr int WIDTH = 16 * sizeof(float);
  uintptr_t addr = reinterpret_cast<uintptr_t>(in);

  // fast path when the whole region is already aligned
  bool can_vec = ((addr & (WIDTH - 1)) == 0) && ((len & (16 - 1)) == 0);
  if (can_vec) {
    int num_vec = len / 16;

    using vin_t = vec_n_t_float_16;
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

  int num_vec = len / 16;
  using vin_t = vec_n_t_float_16;
  auto* v_in = reinterpret_cast<const vin_t*>(in);

  // 2. vectorized traversal of the main aligned region.
  for (int i = tid; i < num_vec; i += stride) {
    vec_op(v_in[i]);
  }

  // 3. handle remaining tail elements.
  int tail_start = num_vec * 16;
  for (int i = tid + tail_start; i < len; i += stride) {
    scalar_op(in[i]);
  }
}

// overload that requires only a scalar_op
// --- vectorization_utils.cuh: vectorize_read_with_alignment<16, float, ScaOp>
template <typename ScaOp>
__device__ __forceinline__ void vectorize_read_with_alignment(
    const float* in, int len, int tid, int stride, ScaOp&& scalar_op) {
  using Vec = DefaultReadVecOp_16_float<std::decay_t<ScaOp>>;
  vectorize_read_with_alignment(in, len, tid, stride, Vec{scalar_op},
                                std::forward<ScaOp>(scalar_op));
}

// --- csrc/quantization/w8a8/int8/scaled_quant.cu lines 10-37 (CUDA path)
static inline __device__ int8_t float_to_int8_rn(float x) {
  // CUDA path
  uint32_t dst;
  asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
  return reinterpret_cast<const int8_t&>(dst);
}

// --- scaled_quant.cu lines 142-178: dynamic_scaled_int8_quant_kernel<float, float>
__global__ void dynamic_scaled_int8_quant(
    const float* __restrict__ input, int8_t* __restrict__ ret0,
    float* ret1) {
  const int hidden_size = 32;
  const int tid = threadIdx.x;
  const int stride = blockDim.x;
  const int64_t token_idx = blockIdx.x;

  // Must be performed using 64-bit math to avoid integer overflow.
  const float* row_in = input + token_idx * hidden_size;
  int8_t* row_out = ret0 + token_idx * hidden_size;

  // calculate for absmax
  float thread_max = 0.f;
  vectorize_read_with_alignment(
      row_in, hidden_size, tid, stride, [&] __device__(const float& src) {
        const float v = fabsf(static_cast<float>(src));
        thread_max = fmaxf(thread_max, v);
      });
  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage tmp;
  float block_max = BlockReduce(tmp).Reduce(thread_max, CubMaxOp{}, blockDim.x);
  __shared__ float absmax;
  if (tid == 0) {
    absmax = block_max;
    ret1[blockIdx.x] = absmax / 127.f;
  }
  __syncthreads();

  float inv_s = (absmax == 0.f) ? 0.f : 127.f / absmax;

  vectorize_with_alignment(
      row_in, row_out, hidden_size, tid, stride,
      [=] __device__(int8_t& dst, const float& src) {
        dst = float_to_int8_rn(static_cast<float>(src) * inv_s);
      });
}
