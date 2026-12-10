// vLLM csrc/activation_kernels.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 106-158
// (act_and_mul_kernel), as launched by silu_and_mul (lines 244-304), instantiated for
//   scalar_t = float, packed_t = float2, ACT_FN = silu_kernel<float>,
//   PACKED_ACT_FN = packed_silu_kernel<float2>, act_first = true, use_vec = true,
//   HAS_CLAMP = false, use_256b = false   (limit = 0.0f, alpha = 1.0f, beta = 0.0f)
// Helpers inlined from csrc/cuda_vec_utils.cuh at the same commit. See NOTES.md.
//
// lemma: shape input 2 16
// lemma: shape ret 2 8
// lemma: launch silu_and_mul grid 2 block 2

// Port scaffolding (NOTES.md, NVRTC): upstream takes int64_t from host headers, which NVRTC
// does not have.
typedef long long int64_t;

// --- csrc/cuda_vec_utils.cuh: PackedVec<float, false> (VecTraits<false>::ARCH_MAX_VEC_SIZE = 16,
//     PackedTypeConverter<float>::Type = float2, NUM_ELTS = 16 / sizeof(float2) = 2)
struct alignas(16) PackedVec_float_128 {
  static constexpr int NUM_ELTS = 2;
  float2 elts[NUM_ELTS];
};

// --- csrc/cuda_vec_utils.cuh: ld128 / st128, T = PackedVec_float_128
__device__ __forceinline__ void ld128(PackedVec_float_128& val, const PackedVec_float_128* ptr) {
  *reinterpret_cast<int4*>(&val) = __ldg(reinterpret_cast<const int4*>(ptr));
}

__device__ __forceinline__ void st128(PackedVec_float_128& val, PackedVec_float_128* ptr) {
  *reinterpret_cast<int4*>(ptr) = *reinterpret_cast<int4*>(&val);
}

// --- csrc/cuda_vec_utils.cuh: cast_to_float2 / cast_to_packed, packed_t = float2
__device__ __forceinline__ float2 cast_to_float2(const float2& val) {
  return float2(val);
}

__device__ __forceinline__ float2 cast_to_packed(const float2& val) {
  return float2(val);
}

// --- activation_kernels.cu: packed_silu_kernel<float2>
__device__ __forceinline__ float2 packed_silu_kernel(const float2& val,
                                                     const float alpha) {
  // x * sigmoid(alpha * x)
  float2 fval = cast_to_float2(val);
  fval.x = fval.x / (1.0f + expf(-fval.x * alpha));
  fval.y = fval.y / (1.0f + expf(-fval.y * alpha));
  return cast_to_packed(fval);
}

// --- activation_kernels.cu: packed_compute<float2, packed_silu_kernel, act_first=true, HAS_CLAMP=false>
__device__ __forceinline__ float2 packed_compute(const float2& x,
                                                 const float2& y,
                                                 const float limit,
                                                 const float alpha,
                                                 const float beta) {
  float2 gate = x;
  float2 up = y;
  float2 u = cast_to_float2(up);
  // act_first: gate is the activated half -> alpha applies to gate;
  // beta is added to up (the non-activated half).
  float2 activated = cast_to_float2(packed_silu_kernel(gate, alpha));
  activated.x *= u.x + beta;
  activated.y *= u.y + beta;
  return cast_to_packed(activated);
}

// --- activation_kernels.cu: act_and_mul_kernel (lines 106-158)
__global__ void silu_and_mul(
    float* __restrict__ ret,             // [..., d]
    const float* __restrict__ input) {   // [..., 2, d]
  const int d = 8;
  const float limit = 0.0f;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int64_t token_idx = blockIdx.x;
  const float* x_ptr = input + token_idx * 2 * d;
  const float* y_ptr = x_ptr + d;
  float* out_ptr = ret + token_idx * d;

  using cuda_t = float;
  using pvec_t = PackedVec_float_128;

  const pvec_t* x_vec = reinterpret_cast<const pvec_t*>(x_ptr);
  const pvec_t* y_vec = reinterpret_cast<const pvec_t*>(y_ptr);
  pvec_t* out_vec = reinterpret_cast<pvec_t*>(out_ptr);
  const int num_vecs = d / 2 / pvec_t::NUM_ELTS;

  for (int i = threadIdx.x; i < num_vecs; i += blockDim.x) {
    pvec_t x, y;
    ld128(x, &x_vec[i]);
    ld128(y, &y_vec[i]);
#pragma unroll
    for (int j = 0; j < pvec_t::NUM_ELTS; j++) {
      x.elts[j] = packed_compute(x.elts[j], y.elts[j], limit, alpha, beta);
    }
    st128(x, &out_vec[i]);
  }
}
