// FlashInfer include/flashinfer/attention/decode.cuh @ f1d6774a7565e5fe4645d80833353ae399ef643a, lines 218-381
// (flashinfer::SingleDecodeWithKVCacheKernel) plus its helpers compute_qk / update_local_state / sync_state
// (decode.cuh lines 44-193), as launched by SingleDecodeWithKVCacheDispatched (decode.cuh lines 674-760) from
// csrc/single_decode.cu (flashinfer.decode.single_decode_with_kv_cache, use_tensor_cores=False), instantiated for
//   DTypeQ = DTypeKV = DTypeO = half (fp16; the decode JIT has no fp32 dtype), HEAD_DIM = 64,
//   POS_ENCODING_MODE = PosEncodingMode::kNone (the Python default pos_encoding_mode NONE),
//   AttentionVariant = DefaultAttention<false, false, false, false> (no custom mask, window_left = -1 so no
//     sliding window, logits_soft_cap = 0 so no soft cap, no ALiBi), Params = the JIT-generated Params struct
//     (csrc/single_decode_customize_config.jinja with the additional params of gen_single_decode_module),
//   num_stages_smem = 2 (DISPATCH_COMPUTE_CAP_DECODE_NUM_STAGES_SMEM, compute capability >= 8),
//   vec_size = max(16 / sizeof(half), 64 / 32) = 8, bdx = 64 / 8 = 8,
//   GROUP_SIZE = num_qo_heads / num_kv_heads = 4 -> bdy = 4, num_threads = max(128, 8 * 4) = 128,
//   bdz = 128 / (8 * 4) = 4, tile_size_per_bdx = 1 (GROUP_SIZE != 1),
//   seq_len = 38 <= 256 -> no KV partition: kv_chunk_size = seq_len, one chunk.
// Helpers inlined from the same commit: math.cuh (log2e, inf, ptx_exp2, ptx_rcp, shfl_xor_sync), cp_async.cuh
// (commit_group, wait_group, pred_load_128b, pred_load), utils.cuh (ceil_div), vec_dtypes.cuh (FLASHINFER_INLINE,
// vec_cast<float, half>, vec_cast<half, float>, cast_from_impl, cast_load_impl, cast_store_impl,
// vec_t<half, 8>, vec_t<float, 8>), attention/state.cuh (state_t<8>), attention/variant_helper.cuh
// (AttentionVariantBase, REGISTER_* macros expanded), attention/variants.cuh (DefaultAttention).
// cooperative_groups, libcu++ numeric_limits, std::max and the CUDA vector types / intrinsics that the Lemma prelude
// does not declare get minimal declarations below. See NOTES.md for every change.
//
// Upstream launch (SingleDecodeWithKVCacheDispatched, seq_len <= 256 branch):
//   nblks = dim3(1, num_kv_heads) = dim3(1, 2), nthrs = dim3(bdx, bdy, bdz) = dim3(8, 4, 4),
//   dynamic shared memory smem_size = max(2 * 2 * 4 * 1 * 4 * 64 * sizeof(half), 4 * 4 * 64 * sizeof(float))
//                                     + 2 * 4 * 4 * sizeof(float) = 8192 + 128 = 8320 bytes.
// The line below is upstream's launch exactly: grid dim3(1, 2), block dim3(8, 4, 4), 8320 bytes of dynamic shared
// memory. Lemma's launch grammar today is one-dimensional (`grid G block B`) and has no dynamic-shared-memory field,
// so the front end does not accept this line yet; it is written in the form a 3-D + smem extension would take
// rather than as a 1-D stand-in (a 1-D `grid 2 block 128` would be a DIFFERENT launch: threadIdx.x 0..127,
// threadIdx.y = threadIdx.z = blockIdx.y = 0).
//
// lemma: launch SingleDecodeWithKVCacheKernel grid dim3(1,2) block dim3(8,4,4) smem 8320

#include <cuda_fp16.h>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit,
// cooperative_groups, libcu++ or libstdc++ headers. Each one is a blocker: a library call or a CUDA built-in
// that the Lemma prelude does not declare.
// ---------------------------------------------------------------------------------------------------
#define __host__ __attribute__((host))
typedef __SIZE_TYPE__ size_t;
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
struct __attribute__((aligned(8))) float2 { float x, y; };
struct __attribute__((aligned(16))) int4 { int x, y, z, w; };
struct __attribute__((aligned(4))) half2 { half x, y; };
__device__ float4 make_float4(float x, float y, float z, float w);
__device__ float2 __half22float2(const half2 a);
__device__ half2 __float22half2_rn(const float2 a);
__device__ size_t __cvta_generic_to_shared(const void* ptr);
__device__ float max(float a, float b);
__device__ unsigned int min(unsigned int a, unsigned int b);

// <cooperative_groups.h>
namespace cooperative_groups {
class thread_block {
 public:
  __device__ void sync() const;
};
class grid_group {
 public:
  __device__ void sync() const;
};
__device__ thread_block this_thread_block();
__device__ grid_group this_grid();
}  // namespace cooperative_groups

// <cuda/std/limits> (libcu++)
namespace cuda {
namespace std {
template <class T>
class numeric_limits;
template <>
class numeric_limits<float> {
 public:
  __host__ __device__ static constexpr float infinity() noexcept { return __builtin_huge_valf(); }
  __host__ __device__ static constexpr float max() noexcept { return 3.40282347e+38F; }
};
}  // namespace std
}  // namespace cuda

// <algorithm> (libstdc++), used in a constant expression
namespace std {
template <typename _Tp>
constexpr const _Tp& max(const _Tp& __a, const _Tp& __b) {
  if (__a < __b) return __b;
  return __a;
}
}  // namespace std
// ---------------------------------------------------------------------------------------------------

// --- include/flashinfer/attention/decode.cuh line 38
namespace cg = cooperative_groups;

// --- include/flashinfer/vec_dtypes.cuh lines 36-40 (non-MSVC branch)
#define FLASHINFER_INLINE inline __attribute__((always_inline)) __device__

// --- include/flashinfer/math.cuh lines 33-43, 53-57, 209-213, 221-227
namespace math {

// log2(e)
constexpr float log2e_f = 1.44269504088896340736f;
constexpr float log2e = log2e_f;

// Masked-logit infinity. IEEE -inf (not a finite sentinel like the historical
// -5e4, which misclassified valid logits below it); softmax consumers clamp
// their exponent subtrahends to keep (-inf) - (-inf) from producing NaN.
constexpr float inf = cuda::std::numeric_limits<float>::infinity();

__forceinline__ __device__ float ptx_exp2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__forceinline__ __device__ float ptx_rcp(float x) {
  float y;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__forceinline__ __device__ float shfl_xor_sync(float x, int lane_mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(lane_mask));
  return y;
}

}  // namespace math

// --- include/flashinfer/cp_async.cuh lines 26-36, 44-48, 54-59, 98-136, 175-185
// (FLASHINFER_CP_ASYNC_ENABLED: CUDA >= 11, __CUDA_ARCH__ >= 800)
namespace cp_async {

enum class SharedMemFillMode {
  kFillZero,  // Fill zero to shared memory when predicate is false
  kNoFill     // Do not fill zero to shared memory when predicate is false
};

enum class PrefetchMode {
  kNoPrefetch,  // Do not fetch additional data from global memory to L2
  kPrefetch     // Fetch additional data from global memory to L2
};

__device__ __forceinline__ void commit_group() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// wait_group<n> for n = 2 * num_stages_smem - 1 = 3
__device__ __forceinline__ void wait_group_3() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(3));
}

// wait_group<n> for n = 0
__device__ __forceinline__ void wait_group_0() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(0));
}

// pred_load_128b<PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill, half>
__device__ __forceinline__ void pred_load_128b_kPrefetch_kNoFill(half* smem_ptr, const half* gmem_ptr,
                                                                 bool predicate) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "{\n"
      " .reg .pred p;\n"
      " setp.ne.b32 p, %0, 0;\n"
      " @p cp.async.cg.shared.global.L2::128B [%1], [%2], %3;\n"
      "}\n" ::"r"((int)predicate),
      "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
}

// pred_load_128b<PrefetchMode::kPrefetch, SharedMemFillMode::kFillZero, half>
__device__ __forceinline__ void pred_load_128b_kPrefetch_kFillZero(half* smem_ptr, const half* gmem_ptr,
                                                                   bool predicate) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  int src_in_bytes = predicate ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
               "l"(gmem_ptr), "n"(16), "r"(src_in_bytes));
}

// pred_load<128, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill, half>
__device__ __forceinline__ void pred_load_128_kPrefetch_kNoFill(half* smem_ptr, const half* gmem_ptr,
                                                                bool predicate) {
  pred_load_128b_kPrefetch_kNoFill(smem_ptr, gmem_ptr, predicate);
}

// pred_load<128, PrefetchMode::kPrefetch, SharedMemFillMode::kFillZero, half>
__device__ __forceinline__ void pred_load_128_kPrefetch_kFillZero(half* smem_ptr, const half* gmem_ptr,
                                                                  bool predicate) {
  pred_load_128b_kPrefetch_kFillZero(smem_ptr, gmem_ptr, predicate);
}

}  // namespace cp_async

// --- include/flashinfer/utils.cuh lines 344-347: ceil_div<uint32_t, uint32_t>
__forceinline__ __device__ __host__ constexpr uint32_t ceil_div(const uint32_t x, const uint32_t y) noexcept {
  return (x + y - 1) / y;
}

// --- include/flashinfer/vec_dtypes.cuh: vec_t<half, 8>, vec_t<float, 8> and their casts
struct vec_t_half_8;
struct vec_t_float_8;
FLASHINFER_INLINE void cast_from_impl(vec_t_float_8& dst, const vec_t_half_8& src);
FLASHINFER_INLINE void cast_from_impl(vec_t_half_8& dst, const vec_t_float_8& src);
FLASHINFER_INLINE void cast_load_impl(vec_t_float_8& dst, const half* src_ptr);
FLASHINFER_INLINE void cast_store_impl(half* dst_ptr, const vec_t_float_8& src);

// vec_dtypes.cuh lines 158-170: vec_cast<float, half>::cast<8>
struct vec_cast_float_half {
  FLASHINFER_INLINE static void cast(float* dst, const half* src) {
#pragma unroll
    for (size_t i = 0; i < 8 / 2; ++i) {
      ((float2*)dst)[i] = __half22float2(((half2*)src)[i]);
    }
  }
};

// vec_dtypes.cuh lines 173-185: vec_cast<half, float>::cast<8>
struct vec_cast_half_float {
  FLASHINFER_INLINE static void cast(half* dst, const float* src) {
#pragma unroll
    for (size_t i = 0; i < 8 / 2; ++i) {
      ((half2*)dst)[i] = __float22half2_rn(((float2*)src)[i]);
    }
  }
};

// vec_dtypes.cuh lines 1699-1767: vec_t<half, 8> (members the kernel uses)
struct vec_t_half_8 {
  int4 data[8 / 8];
  FLASHINFER_INLINE half& operator[](size_t i) { return ((half*)data)[i]; }
  FLASHINFER_INLINE const half& operator[](size_t i) const { return ((const half*)data)[i]; }
  FLASHINFER_INLINE half* ptr() { return reinterpret_cast<half*>(&data); }
  FLASHINFER_INLINE void load(const half* ptr) {
#pragma unroll
    for (size_t i = 0; i < 8 / 8; ++i) {
      data[i] = ((int4*)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(half* ptr) const {
#pragma unroll
    for (size_t i = 0; i < 8 / 8; ++i) {
      ((int4*)ptr)[i] = data[i];
    }
  }
  // cast_from<float>
  FLASHINFER_INLINE void cast_from(const vec_t_float_8& src) {
    cast_from_impl(*this, src);
  }
};

// vec_dtypes.cuh lines 2295-2364: vec_t<float, 8> (members the kernel uses)
struct vec_t_float_8 {
  float4 data[8 / 4];

  FLASHINFER_INLINE float& operator[](size_t i) { return ((float*)(data))[i]; }
  FLASHINFER_INLINE const float& operator[](size_t i) const { return ((const float*)(data))[i]; }
  FLASHINFER_INLINE float* ptr() { return reinterpret_cast<float*>(&data); }
  FLASHINFER_INLINE void fill(float val) {
#pragma unroll
    for (size_t i = 0; i < 8 / 4; ++i) {
      data[i] = make_float4(val, val, val, val);
    }
  }
  FLASHINFER_INLINE void load(const float* ptr) {
#pragma unroll
    for (size_t i = 0; i < 8 / 4; ++i) {
      data[i] = ((float4*)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(float* ptr) const {
#pragma unroll
    for (size_t i = 0; i < 8 / 4; ++i) {
      ((float4*)ptr)[i] = data[i];
    }
  }
  // cast_from<half>
  FLASHINFER_INLINE void cast_from(const vec_t_half_8& src) {
    cast_from_impl(*this, src);
  }
  // cast_load<half>
  FLASHINFER_INLINE void cast_load(const half* ptr) {
    cast_load_impl(*this, ptr);
  }
  // cast_store<half>
  FLASHINFER_INLINE void cast_store(half* ptr) const {
    cast_store_impl(ptr, *this);
  }
};

// vec_dtypes.cuh lines 748-753: cast_from_impl<half, float, 8>
FLASHINFER_INLINE void cast_from_impl(vec_t_float_8& dst, const vec_t_half_8& src) {
  vec_cast_float_half::cast(dst.ptr(), const_cast<vec_t_half_8*>(&src)->ptr());
}

// vec_dtypes.cuh lines 748-753: cast_from_impl<float, half, 8>
FLASHINFER_INLINE void cast_from_impl(vec_t_half_8& dst, const vec_t_float_8& src) {
  vec_cast_half_float::cast(dst.ptr(), const_cast<vec_t_float_8*>(&src)->ptr());
}

// vec_dtypes.cuh lines 755-765: cast_load_impl<half, float, 8> (src != tgt: else branch)
FLASHINFER_INLINE void cast_load_impl(vec_t_float_8& dst, const half* src_ptr) {
  vec_t_half_8 tmp;
  tmp.load(src_ptr);
  dst.cast_from(tmp);
}

// vec_dtypes.cuh lines 767-777: cast_store_impl<float, half, 8> (src != tgt: else branch)
FLASHINFER_INLINE void cast_store_impl(half* dst_ptr, const vec_t_float_8& src) {
  vec_t_half_8 tmp;
  tmp.cast_from(src);
  tmp.store(dst_ptr);
}

// --- include/flashinfer/attention/state.cuh lines 24-64: state_t<8> (members the kernel uses)
struct state_t_8 {
  /* the weighted sum of v: exp(pre-softmax logit - m) * v / d  */
  vec_t_float_8 o;
  /* maximum value of pre-softmax logits */
  float m;
  /* sum of exp(pre-softmax logits - m) */
  float d;

  __device__ __forceinline__ void init() {
    o.fill(0.f);
    m = -math::inf;
    d = 1.f;
  }

  __device__ __forceinline__ state_t_8() { init(); }

  __device__ __forceinline__ void merge(const vec_t_float_8& other_o, float other_m,
                                        float other_d) {
    float m_prev = m, d_prev = d;
    m = max(m_prev, other_m);
    // max() drops the NaN from merging two empty states ((-inf) - (-inf)).
    float f1 = math::ptx_exp2(max(m_prev - m, -math::inf));
    float f2 = math::ptx_exp2(max(other_m - m, -math::inf));
    d = d_prev * f1 + other_d * f2;
#pragma unroll
    for (size_t i = 0; i < 8; ++i) {
      o[i] = o[i] * f1 + other_o[i] * f2;
    }
  }
};

// --- csrc/single_decode_customize_config.jinja lines 27-49, rendered by gen_single_decode_module
// (additional_params_decl: float* maybe_alibi_slopes; double logits_soft_cap; double sm_scale;
//  double rope_rcp_scale; double rope_rcp_theta;)
struct Params {
  using DTypeQ = half;
  using DTypeKV = half;
  using DTypeO = half;
  using IdType = int32_t;
  half* q;
  half* k;
  half* v;
  half* o;
  float* lse;
  float* maybe_alibi_slopes;
  double logits_soft_cap;
  double sm_scale;
  double rope_rcp_scale;
  double rope_rcp_theta;
  uint32_t kv_len;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t q_stride_n;
  uint32_t q_stride_h;
  uint32_t kv_stride_n;
  uint32_t kv_stride_h;
  int32_t window_left;
  uint32_t kv_chunk_size;

  __host__ __device__ __forceinline__ uint32_t get_qo_len(uint32_t batch_idx) const { return 1; }

  __host__ __device__ __forceinline__ uint32_t get_kv_len(uint32_t batch_idx) const {
    return kv_len;
  }
};

// --- include/flashinfer/attention/variant_helper.cuh lines 79-97 (members the kernel uses;
// REGISTER_OUTPUT_TRANSFORM expanded for Params, T = float, T_M = float)
struct AttentionVariantBase {
  constexpr static bool use_softmax = true;

  __device__ __forceinline__ float OutputTransform(const Params& params, float output, uint32_t batch_idx,
                                                   uint32_t qo_idx, uint32_t qo_head_idx, float& m,
                                                   float& d, float scale) {
    float d_rcp = (m != -math::inf) ? math::ptx_rcp(d) : 0.f;
    float v_scale_val = get_v_scale(params);
    return output * d_rcp * v_scale_val;
  }

  // Helper to get v_scale from params, returns 1.0f if not present
  __device__ __forceinline__ static float get_v_scale(const Params& params) {
    return 1.0f;
  }
};

// --- include/flashinfer/attention/variants.cuh lines 30-91: DefaultAttention<false, false, false, false>
// (REGISTER_LOGITS_TRANSFORM / REGISTER_LOGITS_MASK expanded for Params, T = float)
struct DefaultAttention_false_false_false_false : AttentionVariantBase {
  static constexpr bool use_softmax = true;

  uint8_t* custom_mask_ptr;
  uint32_t qo_len, kv_len;
  uint32_t window_left;
  float sm_scale_log2;
  float soft_cap_pre_tanh_scale;

  // Create closure
  __device__ __host__ DefaultAttention_false_false_false_false(const Params& params, uint32_t batch_idx,
                                                               uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    sm_scale_log2 = params.sm_scale * math::log2e;
    window_left = (params.window_left >= 0) ? params.window_left : kv_len;
  }

  __device__ __forceinline__ float LogitsTransform(const Params& params, float logits, uint32_t batch_idx,
                                                   uint32_t qo_idx, uint32_t kv_idx,
                                                   uint32_t qo_head_idx, uint32_t kv_head_idx) {
    return logits;
  }

  __device__ __forceinline__ bool LogitsMask(const Params& params, uint32_t batch_idx,
                                             uint32_t qo_idx, uint32_t kv_idx,
                                             uint32_t qo_head_idx, uint32_t kv_head_idx) {
    bool mask = true;
    return mask;
  }
};

// --- include/flashinfer/attention/decode.cuh lines 44-118
// compute_qk<PosEncodingMode::kNone, vec_size = 8, bdx = 8, tile_size = bdy * tile_size_per_bdx = 4,
//            DefaultAttention<false, false, false, false>, Params, half>
__device__ __forceinline__ void compute_qk(
    const Params& params, DefaultAttention_false_false_false_false variant, const uint32_t batch_idx,
    const half* smem, const vec_t_float_8& q_vec, const vec_t_float_8& freq, uint32_t kv_idx_base,
    uint32_t iter_base, uint32_t iter_bound, uint32_t qo_head_idx, uint32_t kv_head_idx, float* s,
    state_t_8& st, const uint32_t tx, const uint32_t ty, const uint32_t tz) {
  float m_prev = st.m;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    vec_t_float_8 k_vec;
    // do not apply rotary embedding
    k_vec.cast_load(smem + (j * 8 + tx) * 8);
    s[j] = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      s[j] += q_vec[i] * k_vec[i];
    }
#pragma unroll
    for (uint32_t offset = 8 / 2; offset > 0; offset /= 2) {
      s[j] += math::shfl_xor_sync(s[j], offset);
    }
    const uint32_t pos = kv_idx_base + tz * 4 + j;
    s[j] = variant.LogitsTransform(params, s[j], batch_idx, /*qo_idx=*/0, /*kv_idx=*/pos,
                                   qo_head_idx, kv_head_idx);
    s[j] *= variant.sm_scale_log2;

    bool mask = variant.LogitsMask(params, batch_idx, /*qo_idx=*/0, /*kv_idx=*/pos, qo_head_idx,
                                   kv_head_idx);
    s[j] = (iter_base + tz * 4 + j < iter_bound && mask) ? s[j] : -math::inf;
    st.m = max(st.m, s[j]);
  }

  // Per-row clamp: fully masked tiles (st.m == -inf) yield exp2(-inf) = 0, not NaN.
  const float m_scaled = max(st.m, -cuda::std::numeric_limits<float>::max());
  float o_scale = math::ptx_exp2(m_prev - m_scaled);
  st.d *= o_scale;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    s[j] = math::ptx_exp2(s[j] - m_scaled);
    st.d += s[j];
  }
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    st.o[i] = st.o[i] * o_scale;
  }
}

// --- include/flashinfer/attention/decode.cuh lines 120-146
// update_local_state<vec_size = 8, bdx = 8, tile_size = 4, half>
__device__ __forceinline__ void update_local_state(const half* smem, const float* s,
                                                   uint32_t compute_stage_idx,
                                                   state_t_8& st, uint32_t tx) {
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    vec_t_float_8 v_vec;
    v_vec.cast_load(smem + (j * 8 + tx) * 8);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      st.o[i] = st.o[i] + s[j] * v_vec[i];
    }
  }
}

// --- include/flashinfer/attention/decode.cuh lines 148-193
// sync_state<vec_size = 8, bdx = 8, bdy = 4, bdz = 4, DefaultAttention<false, false, false, false>>
// (bdz > 1 and use_softmax: both if constexpr taken)
__device__ __forceinline__ void sync_state(DefaultAttention_false_false_false_false variant, state_t_8& st,
                                           float* smem, float* smem_md, const uint32_t tx,
                                           const uint32_t ty, const uint32_t tz) {
  constexpr uint32_t head_dim = 8 * 8;
  auto block = cg::this_thread_block();
  st.o.store(smem + (tz * 4 + ty) * head_dim + tx * 8);
  if (tx == 0) {
    smem_md[(tz * 4 + ty) * 2] = st.m;
    smem_md[(tz * 4 + ty) * 2 + 1] = st.d;
  }
  block.sync();
  st.init();
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    float mz = smem_md[(j * 4 + ty) * 2], dz = smem_md[(j * 4 + ty) * 2 + 1];
    vec_t_float_8 oz;
    oz.load(smem + (j * 4 + ty) * head_dim + tx * 8);
    st.merge(oz, mz, dz);
  }
}

// --- include/flashinfer/attention/decode.cuh lines 218-381
// SingleDecodeWithKVCacheKernel<PosEncodingMode::kNone, num_stages_smem = 2, tile_size_per_bdx = 1,
//   vec_size = 8, bdx = 8, bdy = 4, bdz = 4, DefaultAttention<false, false, false, false>, Params>
__global__ void SingleDecodeWithKVCacheKernel(const half* q, const half* k, const half* v, half* ret) {
  // Params as the host fills it (csrc/single_decode.cu lines 77-95, decode.py, and
  // params.kv_chunk_size = ... in SingleDecodeWithKVCacheDispatched: = seq_len) for these shapes.
  Params params;
  params.lse = nullptr;
  params.maybe_alibi_slopes = nullptr;
  params.kv_len = 38;
  params.num_qo_heads = 8;
  params.num_kv_heads = 2;
  params.q_stride_n = 8 * 64;
  params.q_stride_h = 64;
  params.kv_stride_n = 2 * 64;
  params.kv_stride_h = 64;
  params.window_left = -1;
  params.kv_chunk_size = 0;
  params.logits_soft_cap = 0.0;
  params.sm_scale = 0.125;
  params.rope_rcp_scale = 1.0;
  params.rope_rcp_theta = 0.0001;
  params.kv_chunk_size = 38;

  const uint32_t q_stride_n = params.q_stride_n;
  const uint32_t q_stride_h = params.q_stride_h;
  const uint32_t kv_stride_n = params.kv_stride_n;
  const uint32_t kv_stride_h = params.kv_stride_h;
  uint32_t kv_chunk_size = params.kv_chunk_size;

  auto block = cg::this_thread_block();
  auto grid = cg::this_grid();

  constexpr uint32_t head_dim = 8 * 8;
  uint32_t kv_head_idx = blockIdx.y;
  uint32_t qo_head_idx = kv_head_idx * 4 + threadIdx.y;
  uint32_t kv_chunk_idx = blockIdx.x;
  uint32_t num_qo_heads = params.num_qo_heads;

  extern __shared__ uint8_t smem[];
  DefaultAttention_false_false_false_false variant(params, /*batch_idx=*/0, smem);
  const uint32_t seq_len = variant.kv_len;
  half* k_smem = (half*)smem;
  half* v_smem = (half*)(smem + 2 * 4 * 1 * 4 * head_dim *
                                    sizeof(half));
  // sync_state (bdz > 1) reuses the K+V buffer as float storage for st.o, which needs
  // bdz*bdy*head_dim*sizeof(float) bytes. When FP8+GQA shrinks the K+V buffer
  // (tile_size_per_bdx=1) below that, smem_md would overlap st.o and st.o would run past
  // the allocation (illegal smem write). Reserve max(K+V data, st.o float) for the region.
  constexpr uint32_t smem_kv_region =
      std::max(2 * 2 * 4 * 1 * 4 * head_dim * sizeof(half),
               4 * 4 * head_dim * sizeof(float));
  float* smem_md = (float*)(smem + smem_kv_region);

  uint32_t tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
  vec_t_float_8 q_vec;
  vec_t_float_8 freq;
  // do not apply rotary embedding to q matrix
  q_vec.cast_load(q + qo_head_idx * q_stride_h + tx * 8);
  block.sync();

  uint32_t chunk_start = kv_chunk_idx * kv_chunk_size;
  kv_chunk_size = min(kv_chunk_size, seq_len - chunk_start);
  uint32_t chunk_end = chunk_start + kv_chunk_size;

  // preload k tiles and v tiles
  uint32_t producer_kv_idx_base = chunk_start;
  constexpr uint32_t vec_bits = sizeof(half) * 8 * 8;
#pragma unroll
  for (uint32_t iter = 0; iter < 2; ++iter) {
    for (uint32_t j = 0; j < 1; ++j) {
      cp_async::pred_load_128_kPrefetch_kNoFill(
          k_smem + (((iter * 4 + tz) * 4 + ty) * 1 + j) * head_dim +
              tx * 8,
          k + (producer_kv_idx_base + (tz * 4 + ty) * 1 + j) * kv_stride_n +
              kv_head_idx * kv_stride_h + tx * 8,
          producer_kv_idx_base + (tz * 4 + ty) * 1 + j < chunk_end);
    }
    cp_async::commit_group();
    for (uint32_t j = 0; j < 1; ++j) {
      cp_async::pred_load_128_kPrefetch_kFillZero(
          v_smem + (((iter * 4 + tz) * 4 + ty) * 1 + j) * head_dim +
              tx * 8,
          v + (producer_kv_idx_base + (tz * 4 + ty) * 1 + j) * kv_stride_n +
              kv_head_idx * kv_stride_h + tx * 8,
          producer_kv_idx_base + (tz * 4 + ty) * 1 + j < chunk_end);
    }
    cp_async::commit_group();
    producer_kv_idx_base += 4 * 4 * 1;
  }

  // pipelining k/v tiles loading and state updating
  uint32_t consumer_kv_idx_base = chunk_start, stage_idx = 0;
  state_t_8 st_local;
  float s[4 * 1];

#pragma unroll 2
  for (uint32_t iter = 0; iter < ceil_div(kv_chunk_size, 1 * 4 * 4); ++iter) {
    // compute qk
    cp_async::wait_group_3();
    block.sync();
    compute_qk(
        params, variant, /*batch_idx=*/0,
        k_smem + (stage_idx * 4 + tz) * 4 * 1 * head_dim, q_vec, freq,
        consumer_kv_idx_base, iter * 4 * 1 * 4, kv_chunk_size, qo_head_idx,
        kv_head_idx, s, st_local, tx, ty, tz);
    block.sync();
    // load k
    for (uint32_t j = 0; j < 1; ++j) {
      cp_async::pred_load_128_kPrefetch_kNoFill(
          k_smem + (((stage_idx * 4 + tz) * 4 + ty) * 1 + j) * head_dim +
              tx * 8,
          k + (producer_kv_idx_base + (tz * 4 + ty) * 1 + j) * kv_stride_n +
              kv_head_idx * kv_stride_h + tx * 8,
          producer_kv_idx_base + (tz * 4 + ty) * 1 + j < chunk_end);
    }
    cp_async::commit_group();

    // update m/d/o state
    cp_async::wait_group_3();
    block.sync();
    update_local_state(
        v_smem + (stage_idx * 4 + tz) * 4 * 1 * head_dim, s, stage_idx,
        st_local, tx);
    block.sync();

    // load v
    for (uint32_t j = 0; j < 1; ++j) {
      cp_async::pred_load_128_kPrefetch_kFillZero(
          v_smem + (((stage_idx * 4 + tz) * 4 + ty) * 1 + j) * head_dim +
              tx * 8,
          v + (producer_kv_idx_base + (tz * 4 + ty) * 1 + j) * kv_stride_n +
              kv_head_idx * kv_stride_h + tx * 8,
          producer_kv_idx_base + (tz * 4 + ty) * 1 + j < chunk_end);
    }
    cp_async::commit_group();

    stage_idx = (stage_idx + 1) % 2;
    producer_kv_idx_base += 1 * 4 * 4;
    consumer_kv_idx_base += 1 * 4 * 4;
  }
  cp_async::wait_group_0();
  block.sync();

  // sync local state of all warps inside a threadblock
  sync_state(variant, st_local, reinterpret_cast<float*>(smem), smem_md,
             tx, ty, tz);
#pragma unroll
  for (size_t i = 0; i < 8; ++i) {
    st_local.o[i] = variant.OutputTransform(params, st_local.o[i], /*batch_idx=*/0, /*qo_idx=*/0,
                                            qo_head_idx, st_local.m, st_local.d, /*scale=*/1.0f);
  }

  if (tz == 0) {
    st_local.o.cast_store(ret + (kv_chunk_idx * num_qo_heads + qo_head_idx) * head_dim +
                          tx * 8);
  }
}
