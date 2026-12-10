// vLLM csrc/quantization/w8a8/fp8/common.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc,
// lines 15-18 (constants), 28-54 (warp/block max), 56-78 (ScaledFp8QuantOp), 147-174
// (absmax_reduction_flat) and 203-218 (scaled_fp8_quant_kernel_strided_dynamic), as launched by
// dynamic_scaled_fp8_quant (lines 417-479) on its flat path, instantiated for
//   scalar_t = float, fp8_type = c10::Float8_e4m3fn   (CUDA path: USE_ROCM undefined, ENABLE_FP8,
//   sm_90: __CUDA_ARCH__ >= 800 and < 1000, so VLLM_FP8_CVT_X2 == 0)
// Helpers inlined from csrc/quantization/w8a8/fp8/common.cuh, csrc/quantization/vectorization.cuh,
// csrc/quantization/vectorization_utils.cuh, csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh,
// csrc/quantization/utils.cuh and csrc/core/cuda_compat.h at the same commit. See NOTES.md.
//
// Host: dynamic_scaled_fp8_quant zeroes the scale first
// (cudaMemsetAsync(scale, 0, sizeof(float))), then launches the two kernels below.
//
// lemma: shape input 2 32
// lemma: shape ret0 2 32
// lemma: shape ret1 1
// lemma: launch absmax_reduction_flat grid 1 block 256
// lemma: launch scaled_fp8_quant_kernel_strided_dynamic grid 2 block 256

// Port scaffolding (NOTES.md, NVRTC): no host headers. Fixed-width integers are typedefs; the fp8 types and
// __nv_cvt_float_to_fp8 are the real <cuda_fp8.h> (upstream includes it through quant_utils.cuh).
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uintptr_t;
#include <cuda_fp8.h>

// --- torch/headeronly/util/Float8_e4m3fn.h @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962 (PyTorch), lines 38-54,
// verbatim except C10_HOST_DEVICE written out (Macros.h, __CUDACC__) and the members the kernel does not use
// left out (the float constructor, operator float, isnan, isinf: declared there, defined further down).
namespace c10 {
struct alignas(1) Float8_e4m3fn {
  uint8_t x;

  struct from_bits_t {};
  __host__ __device__ static constexpr from_bits_t from_bits() {
    return from_bits_t();
  }

  Float8_e4m3fn() = default;

  constexpr __host__ __device__ Float8_e4m3fn(uint8_t bits, from_bits_t /*unused*/)
      : x(bits) {}
};
}  // namespace c10

// --- csrc/quantization/vectorization.cuh: vec_n_t<float, 16> and vec_n_t<c10::Float8_e4m3fn, 16>
struct __align__(16 * sizeof(float)) vec_n_t_float_16 {
  float val[16];
};
struct __align__(16 * sizeof(c10::Float8_e4m3fn)) vec_n_t_Float8_e4m3fn_16 {
  c10::Float8_e4m3fn val[16];
};

// --- csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh: vec_conversion<c10::Float8_e4m3fn, float>
// (__CUDA_ARCH__ >= 800 branch)
__inline__ __device__ c10::Float8_e4m3fn
vec_conversion_Float8_e4m3fn_float(
    const float& a, const __nv_fp8_interpretation_t fp8_type = __NV_E4M3) {
  return c10::Float8_e4m3fn(__nv_cvt_float_to_fp8(a, __NV_SATFINITE, fp8_type),
                            c10::Float8_e4m3fn::from_bits());
}

// --- csrc/quantization/w8a8/fp8/common.cuh
__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
  float old;
  old = (value >= 0)
            ? __int_as_float(atomicMax((int*)addr, __float_as_int(value)))
            : __uint_as_float(
                  atomicMin((unsigned int*)addr, __float_as_uint(value)));

  return old;
}

// Reciprocal scale for scaled_fp8_conversion_vec. A zero scale only comes
// with all-zero data, which must quantize to zero: 0 * inf is NaN, and the
// saturating cvt, unlike a clamp, keeps NaN.
__device__ __forceinline__ float fp8_reciprocal_scale(float const scale) {
  return scale == 0.0f ? 0.0f : 1.0f / scale;
}

// scaled_fp8_conversion<true, c10::Float8_e4m3fn>
__device__ __forceinline__ c10::Float8_e4m3fn scaled_fp8_conversion(float const val,
                                                                    float const scale) {
  float x = 0.0f;
  {
    x = val * scale;
  }

  float r =
      fmaxf(-448.0f, fminf(x, 448.0f));
  // Use hardware cvt instruction for fp8 on nvidia
  // Currently only support fp8_type = c10::Float8_e4m3fn
  return vec_conversion_Float8_e4m3fn_float(r);
}

// Quantizes N values, matching N scaled_fp8_conversion calls for non-NaN
// input. With VLLM_FP8_CVT_X2 each cvt converts two values and saturates, so
// the clamp is skipped; an inverted scale must come from fp8_reciprocal_scale.
// scaled_fp8_conversion_vec<true, c10::Float8_e4m3fn, 16>  (VLLM_FP8_CVT_X2 == 0)
__device__ __forceinline__ void scaled_fp8_conversion_vec(c10::Float8_e4m3fn* dst,
                                                          const float* val,
                                                          float const scale) {
  int i = 0;
#pragma unroll
  for (; i < 16; ++i) {
    dst[i] = scaled_fp8_conversion(val[i], scale);
  }
}

// --- csrc/quantization/w8a8/fp8/common.cu

// 16 fp8 outputs form one 16-byte store; the matching 16-element input load
// is 32 B for 16-bit types and 64 B for fp32.
constexpr int kFp8QuantVecSize = 16;
constexpr int kFp8QuantBlockSize = 256;

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int offset = 32 / 2; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(uint32_t(-1), v, offset));
  }
  return v;
}

// Block-wide max, returned to every thread. Warp partials go through one
// shared-memory exchange, so the whole reduction costs a single
// __syncthreads. blockDim.x must be a multiple of WARP_SIZE and at most
// kFp8QuantBlockSize.
__device__ __forceinline__ float block_reduce_max(float v, float* warp_max) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int num_warps = blockDim.x / 32;
  v = warp_reduce_max(v);
  if (lane == 0) {
    warp_max[warp] = v;
  }
  __syncthreads();
  v = warp_max[0];
  for (int w = 1; w < num_warps; ++w) {
    v = fmaxf(v, warp_max[w]);
  }
  return v;
}

// Scalar and 16-wide ops for vectorize_with_alignment.
// ScaledFp8QuantOp<float, c10::Float8_e4m3fn, true>
struct ScaledFp8QuantOp_float_Float8_e4m3fn_true {
  float scale;

  __device__ __forceinline__ void operator()(c10::Float8_e4m3fn& dst,
                                             const float& src) const {
    dst = scaled_fp8_conversion(
        static_cast<float>(src), scale);
  }

  __device__ __forceinline__ void operator()(
      vec_n_t_Float8_e4m3fn_16& dst,
      const vec_n_t_float_16& src) const {
    float val[kFp8QuantVecSize];
#pragma unroll
    for (int i = 0; i < kFp8QuantVecSize; ++i) {
      val[i] = static_cast<float>(src.val[i]);
    }
    scaled_fp8_conversion_vec(
        dst.val, val, scale);
  }
};

// --- csrc/quantization/vectorization_utils.cuh:
// vectorize_with_alignment<16, float, c10::Float8_e4m3fn, VecOp, ScaOp> with
// VecOp = ScaOp = const ScaledFp8QuantOp<float, c10::Float8_e4m3fn, true>&
__device__ inline void vectorize_with_alignment(
    const float* in, c10::Float8_e4m3fn* out, int len, int tid, int stride,
    const ScaledFp8QuantOp_float_Float8_e4m3fn_true& vec_op,       // vec_n_t<InT,16> -> vec_n_t<OutT,16>
    const ScaledFp8QuantOp_float_Float8_e4m3fn_true& scalar_op) {  // InT -> OutT
  constexpr int WIDTH = 16 * sizeof(float);                // eg: 16 B
  constexpr int OUT_WIDTH = 16 * sizeof(c10::Float8_e4m3fn);  // eg: 16 B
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
    using vout_t = vec_n_t_Float8_e4m3fn_16;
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
  if (((out_addr + prefix_elems * sizeof(c10::Float8_e4m3fn)) & (OUT_WIDTH - 1)) != 0) {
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
  using vout_t = vec_n_t_Float8_e4m3fn_16;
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

// Per-tensor abs-max of a contiguous tensor viewed as a flat array of
// 16-element vectors: grid-stride loop, one atomic per block.
// absmax_reduction_flat<float, c10::Float8_e4m3fn>
__global__ void __launch_bounds__(kFp8QuantBlockSize)
    absmax_reduction_flat(float* __restrict__ ret1,
                          const float* __restrict__ input) {
  const int64_t num_vecs = 4;
  using in_vec_t = vec_n_t_float_16;
  const auto* v_in = reinterpret_cast<const in_vec_t*>(input);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  float thread_max = 0.0f;
#pragma unroll 4
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       v < num_vecs; v += stride) {
    const in_vec_t vec = v_in[v];
#pragma unroll
    for (int i = 0; i < kFp8QuantVecSize; ++i) {
      thread_max = fmaxf(thread_max, fabsf(static_cast<float>(vec.val[i])));
    }
  }

  __shared__ float warp_max[kFp8QuantBlockSize / 32];
  const float block_max = block_reduce_max(thread_max, warp_max);
  if (threadIdx.x == 0) {
    atomicMaxFloat(ret1, block_max / 448.0f);
  }
}

// scaled_fp8_quant_kernel_strided_dynamic<float, c10::Float8_e4m3fn>
__global__ void scaled_fp8_quant_kernel_strided_dynamic(
    c10::Float8_e4m3fn* __restrict__ ret0, const float* __restrict__ input,
    const float* __restrict__ ret1) {
  const int hidden_size = 32;
  const int64_t in_row_stride = 32;
  const int64_t out_row_stride = 32;
  const int64_t token_idx = blockIdx.x;
  const int tid = threadIdx.x;

  const float* token_in = input + token_idx * in_row_stride;
  c10::Float8_e4m3fn* token_out = ret0 + token_idx * out_row_stride;

  const ScaledFp8QuantOp_float_Float8_e4m3fn_true op{
      fp8_reciprocal_scale(*ret1)};
  vectorize_with_alignment(token_in, token_out, hidden_size,
                           tid, blockDim.x, op, op);
}
