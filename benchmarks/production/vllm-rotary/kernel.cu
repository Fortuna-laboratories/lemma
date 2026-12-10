// vLLM csrc/pos_encoding_kernels.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 8-99
// (apply_token_rotary_embedding, apply_rotary_embedding, rotary_embedding_kernel), as launched by
// rotary_embedding (lines 103-203), instantiated for
//   scalar_t = float, cache_t = float, IS_NEOX = true   (rope_dim_offset = 0, inverse = false,
//   the defaults of vllm._custom_ops.rotary_embedding)
// VLLM_LDG inlined from csrc/core/cuda_compat.h (non-ROCm: __ldg). See NOTES.md.
//
// lemma: shape positions 2
// lemma: shape query 2 16
// lemma: shape key 2 8
// lemma: shape cos_sin_cache 4 8
// lemma: update ret0 query
// lemma: update ret1 key
// lemma: launch rotary_embedding grid 2 block 8

// Port scaffolding (NOTES.md, NVRTC): upstream takes int64_t from host headers (torch_utils.h),
// which NVRTC does not have.
typedef long long int64_t;

// --- pos_encoding_kernels.cu L8-L33: apply_token_rotary_embedding<float, float, true>
inline __device__ void apply_token_rotary_embedding(
    float* __restrict__ arr, const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr, int rot_offset, int embed_dim,
    const bool inverse) {
  int x_index, y_index;
  float cos_f, sin_f;
  x_index = rot_offset;
  y_index = embed_dim + rot_offset;
  cos_f = static_cast<float>(__ldg(cos_ptr + x_index));
  sin_f = static_cast<float>(__ldg(sin_ptr + x_index));
  if (inverse) {
    sin_f = -sin_f;
  }
  const float x_f = static_cast<float>(arr[x_index]);
  const float y_f = static_cast<float>(arr[y_index]);
  arr[x_index] = static_cast<float>(x_f * cos_f - y_f * sin_f);
  arr[y_index] = static_cast<float>(y_f * cos_f + x_f * sin_f);
}

// --- pos_encoding_kernels.cu L35-L74: apply_rotary_embedding<float, float, true>
inline __device__ void apply_rotary_embedding(
    float* __restrict__ query,  // [batch_size, seq_len, num_heads,
                                // head_size] or [num_tokens, num_heads,
                                // head_size]
    float* __restrict__ key,    // nullptr or
                                // [batch_size, seq_len, num_kv_heads,
                                // head_size] or [num_tokens, num_kv_heads,
                                // head_size]
    const float* cache_ptr, const int head_size, const int num_heads,
    const int num_kv_heads, const int rot_dim, const int token_idx,
    const int64_t query_stride, const int64_t key_stride,
    const int64_t head_stride, const int64_t rope_dim_offset,
    const bool inverse) {
  const int embed_dim = rot_dim / 2;
  const float* cos_ptr = cache_ptr;
  const float* sin_ptr = cache_ptr + embed_dim;

  const int nq = num_heads * embed_dim;
  for (int i = threadIdx.x; i < nq; i += blockDim.x) {
    const int head_idx = i / embed_dim;
    const int64_t token_head =
        token_idx * query_stride + head_idx * head_stride + rope_dim_offset;
    const int rot_offset = i % embed_dim;
    apply_token_rotary_embedding(
        query + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim, inverse);
  }

  if (key != nullptr) {
    const int nk = num_kv_heads * embed_dim;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) {
      const int head_idx = i / embed_dim;
      const int64_t token_head =
          token_idx * key_stride + head_idx * head_stride + rope_dim_offset;
      const int rot_offset = i % embed_dim;
      apply_token_rotary_embedding(
          key + token_head, cos_ptr, sin_ptr, rot_offset, embed_dim, inverse);
    }
  }
}

// --- pos_encoding_kernels.cu L76-L99: rotary_embedding_kernel<float, float, true>
__global__ void rotary_embedding(
    const int64_t* __restrict__ positions,  // [batch_size, seq_len] or
                                            // [num_tokens]
    float* __restrict__ query,           // [batch_size, seq_len, num_heads,
                                   // head_size] or [num_tokens, num_heads,
                                   // head_size]
    float* __restrict__ key,  // nullptr or
                                 // [batch_size, seq_len, num_kv_heads,
                                 // head_size] or [num_tokens, num_kv_heads,
                                 // head_size]
    const float* __restrict__ cos_sin_cache) {  // [max_position, rot_dim]
  const int rot_dim = 8;
  const int64_t query_stride = 16;
  const int64_t key_stride = 8;
  const int64_t head_stride = 8;
  const int num_heads = 2;
  const int num_kv_heads = 1;
  const int head_size = 8;
  const int64_t rope_dim_offset = 0;
  const bool inverse = false;
  const int token_idx = blockIdx.x;
  int64_t pos = positions[token_idx];
  const float* cache_ptr = cos_sin_cache + pos * rot_dim;

  apply_rotary_embedding(
      query, key, cache_ptr, head_size, num_heads, num_kv_heads, rot_dim,
      token_idx, query_stride, key_stride, head_stride, rope_dim_offset,
      inverse);
}
