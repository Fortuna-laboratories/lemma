// vLLM csrc/cache_kernels.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 265-333
// (reshape_and_cache_kernel), as launched by reshape_and_cache (lines 850-892), instantiated for
//   scalar_t = float, cache_t = float, kv_dt = Fp8KVCacheDataType::kAuto
//   (DISPATCH_BY_KV_CACHE_DTYPE with key.dtype = float32 and kv_cache_dtype = auto),
//   interleaved_v = false (the default of vllm._custom_ops.reshape_and_cache)
// Helpers inlined from csrc/cache_kernels.cu (CopyWithScaleOp, lines 250-262),
// csrc/quantization/vectorization.cuh (vec_n_t), csrc/quantization/vectorization_utils.cuh
// (DefaultVecOp, vectorize_with_alignment) and csrc/core/vec_dtypes/dtype_fp8.cuh
// (Fp8KVCacheDataType) at the same commit. See NOTES.md.
//
// lemma: shape key 2 2 8
// lemma: shape value 2 2 8
// lemma: shape key_cache 2 2 2 2 4
// lemma: shape value_cache 2 2 8 2
// lemma: shape slot_mapping 2
// lemma: shape k_scale 1
// lemma: shape v_scale 1
// lemma: update ret0 key_cache
// lemma: update ret1 value_cache
// lemma: launch reshape_and_cache grid 2 block 4

// Port scaffolding (NOTES.md, NVRTC): no host headers; int64_t and uintptr_t are typedefs.
typedef long long int64_t;
typedef unsigned long long uintptr_t;

// --- csrc/core/vec_dtypes/dtype_fp8.cuh lines 16-20
enum class Fp8KVCacheDataType {
  kAuto = 0,
  kFp8E4M3 = 1,
  kFp8E5M2 = 2,
};

// --- csrc/quantization/vectorization.cuh: vec_n_t<float, 4>
struct __align__(4 * sizeof(float)) vec_n_t_float_4 {
  float val[4];
};

// --- csrc/cache_kernels.cu lines 250-262: CopyWithScaleOp<float, float, Fp8KVCacheDataType::kAuto>
// Used to copy/convert one element
struct CopyWithScaleOp_float_float_kAuto {
  float scale;

  __device__ __forceinline__ void operator()(float& dst, const float src) const {
    dst = static_cast<float>(src);
  }
};

// --- csrc/quantization/vectorization_utils.cuh lines 6-17:
// DefaultVecOp<4, float, float, CopyWithScaleOp<float, float, kAuto>>
struct DefaultVecOp_4_float_float_CopyWithScaleOp {
  CopyWithScaleOp_float_float_kAuto scalar_op;

  __device__ __forceinline__ void operator()(
      vec_n_t_float_4& dst, const vec_n_t_float_4& src) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      scalar_op(dst.val[i], src.val[i]);
    }
  }
};

// --- csrc/quantization/vectorization_utils.cuh lines 19-105:
// vectorize_with_alignment<4, float, float, DefaultVecOp<...>, CopyWithScaleOp<...>&>
__device__ inline void vectorize_with_alignment(
    const float* in, float* out, int len, int tid, int stride,
    DefaultVecOp_4_float_float_CopyWithScaleOp&& vec_op,  // vec_n_t<InT,16> -> vec_n_t<OutT,16>
    CopyWithScaleOp_float_float_kAuto& scalar_op) {       // InT -> OutT
  constexpr int WIDTH = 4 * sizeof(float);       // eg: 16 B
  constexpr int OUT_WIDTH = 4 * sizeof(float);   // eg: 16 B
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
                 ((len & (4 - 1)) == 0);
  if (can_vec) {
    int num_vec = len / 4;

    using vin_t = vec_n_t_float_4;
    using vout_t = vec_n_t_float_4;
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
  if (((out_addr + prefix_elems * sizeof(float)) & (OUT_WIDTH - 1)) != 0) {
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

  int num_vec = len / 4;
  using vin_t = vec_n_t_float_4;
  using vout_t = vec_n_t_float_4;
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
  int tail_start = num_vec * 4;
  for (int i = tid + tail_start; i < len; i += stride) {
    scalar_op(out[i], in[i]);
  }
}

// --- csrc/quantization/vectorization_utils.cuh lines 106-115:
// vectorize_with_alignment<4, float, float, CopyWithScaleOp<...>&> (the overload with only a scalar_op)
__device__ __forceinline__ void vectorize_with_alignment(const float* in,
                                                         float* out, int len,
                                                         int tid, int stride,
                                                         CopyWithScaleOp_float_float_kAuto& scalar_op) {
  using Vec = DefaultVecOp_4_float_float_CopyWithScaleOp;
  vectorize_with_alignment(in, out, len, tid, stride, Vec{scalar_op},
                           scalar_op);
}

// --- csrc/cache_kernels.cu lines 265-333: reshape_and_cache_kernel<float, float, kAuto>
__global__ void reshape_and_cache(
    const float* __restrict__ key,    // [num_tokens, num_heads, head_size]
    const float* __restrict__ value,  // [num_tokens, num_heads, head_size]
    float* __restrict__ key_cache,     // [num_blocks, num_heads, head_size/x,
                                       // block_size, x]
    float* __restrict__ value_cache,   // [num_blocks, num_heads, head_size,
                                       // block_size]
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const float* k_scale, const float* v_scale) {
  const int key_stride = 16;
  const int value_stride = 16;
  const int num_heads = 2;
  const int head_size = 8;
  const int block_size = 2;
  const int x = 4;
  const bool interleaved_v = false;
  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) {
    return;
  }

  const int64_t block_idx = slot_idx / block_size;
  const int64_t block_offset = slot_idx % block_size;
  const int h_block_count = head_size / x;  // head_size//x

  const int h_block_idx = threadIdx.x;
  if (h_block_idx >= num_heads * h_block_count) {
    return;
  }

  const int head_idx = h_block_idx / h_block_count;
  const int h_block = h_block_idx % h_block_count;

  const float* __restrict__ key_src =
      key + token_idx * key_stride + head_idx * head_size + h_block * x;
  const int64_t src_value_start =
      token_idx * value_stride + head_idx * head_size + h_block * x;

  float* __restrict__ key_dst =
      key_cache + block_idx * num_heads * h_block_count * block_size * x +
      head_idx * h_block_count * block_size * x + h_block * block_size * x +
      block_offset * x;
  // V cache target: standard [.., head_size, block_size], or the interleaved
  // [.., block_size/x, head_size, x] the fused AITER writer/reader use.
  const int64_t v_head_base = block_idx * num_heads * head_size * block_size +
                              head_idx * head_size * block_size;
  int64_t tgt_value_start;
  int v_dim_stride;
  if (interleaved_v) {
    tgt_value_start = v_head_base + (block_offset / x) * (head_size * x) +
                      (h_block * x) * x + (block_offset % x);
    v_dim_stride = x;
  } else {
    tgt_value_start = v_head_base + h_block * x * block_size + block_offset;
    v_dim_stride = block_size;
  }

  constexpr int VEC_SIZE = (sizeof(float) == 2) ? 8 : 4;
  float k_scale_val = (Fp8KVCacheDataType::kAuto == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale;
  CopyWithScaleOp_float_float_kAuto k_op{k_scale_val};
  float v_scale_val = (Fp8KVCacheDataType::kAuto == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale;
  CopyWithScaleOp_float_float_kAuto v_op{v_scale_val};

  vectorize_with_alignment(key_src, key_dst, x, 0, 1, k_op);

  const float* __restrict__ value_src = value + src_value_start;
  float* __restrict__ value_dst = value_cache + tgt_value_start;
#pragma unroll
  for (int i = 0; i < x; i++) {
    v_op(value_dst[i * v_dim_stride], value_src[i]);
  }
}
