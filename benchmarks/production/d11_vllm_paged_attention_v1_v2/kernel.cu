// vLLM csrc/libtorch_stable/attention/attention_kernels.cuh @ 258f8de91f99b40a4dfb234e55a09e9493c6ece8
//   lines 40-74   vllm::block_sum<NUM_WARPS>
//   lines 78-488  vllm::paged_attention_kernel<...> (the pinned range)
//   lines 490-519 vllm::paged_attention_v1_kernel<...> (the __global__ wrapper that the v1 launcher launches)
// plus the helpers it calls, inlined from the same commit:
//   csrc/libtorch_stable/attention/attention_utils.cuh  (qk_dot_, Qk_dot)
//   csrc/attention/attention_generic.cuh                (dot<T>)
//   csrc/attention/dtype_float32.cuh                    (mul, fma, sum, from_float, zero for float / float4)
//   csrc/cuda_compat.h                                  (WARP_SIZE, VLLM_SHFL_XOR_SYNC, VLLM_SHFL_SYNC)
// instantiated for what csrc/libtorch_stable/attention/paged_attention_v1.cu dispatches for an fp32 query with
// kv_cache_dtype = auto (DISPATCH_BY_KV_CACHE_DTYPE -> FN(float, float, Fp8KVCacheDataType::kAuto)):
//   scalar_t = cache_t = float, HEAD_SIZE = 32, BLOCK_SIZE = 8, NUM_THREADS = 128 (launcher default),
//   KV_DTYPE = Fp8KVCacheDataType::kAuto, IS_BLOCK_SPARSE = false (blocksparse_vert_stride = 0),
//   PARTITION_SIZE = 0 (v1: no partitioning).
// Derived constants: THREAD_GROUP_SIZE = 4, NUM_THREAD_GROUPS = 32, NUM_TOKENS_PER_THREAD_GROUP = 1,
//   NUM_WARPS = 4, VEC_SIZE = 1 (K_vec = Q_vec = float), NUM_ELEMS_PER_THREAD = 8, NUM_VECS_PER_THREAD = 8,
//   x = 4, V_VEC_SIZE = 4 (V_vec = L_vec = Float_L_vec = float4), NUM_V_VECS_PER_ROW = 2,
//   NUM_ROWS_PER_ITER = 16, NUM_ROWS_PER_THREAD = 2.
// See NOTES.md for every change made while flattening.
//
// Upstream launch (paged_attention_v1_launcher, num_seqs = 2, num_heads = 2, head_size = 32, max_seq_len = 37):
//   grid dim3(num_heads, num_seqs, 1) = dim3(2, 2, 1), block dim3(128),
//   dynamic shared memory max(DIVIDE_ROUND_UP(37, 8) * 8 * sizeof(float), (4 / 2) * 32 * sizeof(float))
//                        = max(160, 256) = 256 bytes.
// The launch grammar has a one-dimensional grid and block and no dynamic-shared-memory field: the line below
// gives the same number of blocks (2 * 2 = 4) and threads per block (128); the 3-D grid (the kernel reads
// blockIdx.x as the head, blockIdx.y as the sequence, gridDim.x as num_heads, gridDim.z as max_num_partitions)
// and the 256 bytes of `extern __shared__ char shared_mem[]` are recorded here only.
//
// lemma: launch paged_attention_v1_kernel grid 4 block 128

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit
// and libc headers. Each is a CUDA built-in or a libc constant the Lemma prelude does not declare.
// ---------------------------------------------------------------------------------------------------
typedef unsigned int uint32_t;   // <stdint.h>
typedef long long int64_t;       // <stdint.h>
#define FLT_MAX __FLT_MAX__      // <float.h>
__device__ float __shfl_xor_sync(unsigned int mask, float var, int laneMask);
__device__ float __shfl_sync(unsigned int mask, float var, int srcLane);
__device__ float __expf(float x);
__device__ float __fdividef(float x, float y);

// ---------------------------------------------------------------------------------------------------
// csrc/cuda_compat.h (non-ROCm branches)
// ---------------------------------------------------------------------------------------------------
#define WARP_SIZE 32

#define VLLM_SHFL_XOR_SYNC(var, lane_mask) \
  __shfl_xor_sync(uint32_t(-1), var, lane_mask)

#define VLLM_SHFL_SYNC(var, src_lane) __shfl_sync(uint32_t(-1), var, src_lane)

// ---------------------------------------------------------------------------------------------------
// csrc/libtorch_stable/attention/attention_kernels.cuh lines 34-36
// ---------------------------------------------------------------------------------------------------
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define DIVIDE_ROUND_UP(a, b) (((a) + (b) - 1) / (b))

namespace vllm {

// ---------------------------------------------------------------------------------------------------
// csrc/attention/dtype_float32.cuh (the float / float4 instances the kernel calls)
// ---------------------------------------------------------------------------------------------------

// Vector multiplication.
// template <> inline __device__ float mul<float, float>(float a, float b)   (mul<float, float, float>)
inline __device__ float mul_float_float_float(float a, float b) {
  return a * b;
}

// template <> inline __device__ float4 mul(float4 a, float4 b)   (mul<float4, float4, float4>)
inline __device__ float4 mul_float4_float4_float4(float4 a, float4 b) {
  float4 c;
  c.x = a.x * b.x;
  c.y = a.y * b.y;
  c.z = a.z * b.z;
  c.w = a.w * b.w;
  return c;
}

// Vector fused multiply-add.
inline __device__ float fma(float a, float b, float c) { return a * b + c; }

// Vector sum.
inline __device__ float sum(float v) {
  return v;
}

inline __device__ float sum(float4 v) {
  return v.x + v.y + v.z + v.w;
}

// From float to float.
inline __device__ void from_float(float& dst, float src) { dst = src; }

inline __device__ void from_float(float4& dst, float4 src) { dst = src; }

// Zero-out a variable.
inline __device__ void zero(float& dst) { dst = 0.f; }

// ---------------------------------------------------------------------------------------------------
// csrc/attention/attention_generic.cuh: template <typename T> dot(T a, T b), T = float4
// ---------------------------------------------------------------------------------------------------
inline __device__ float dot(float4 a, float4 b) {
  return sum(mul_float4_float4_float4(a, b));
}

// ---------------------------------------------------------------------------------------------------
// csrc/libtorch_stable/attention/attention_utils.cuh: qk_dot_<THREAD_GROUP_SIZE = 4, Vec = float, N = 8>,
// Qk_dot<float, 4>
// ---------------------------------------------------------------------------------------------------

// Q*K^T operation.
inline __device__ float qk_dot_(const float (&q)[8], const float (&k)[8]) {
  using A_vec = float;
  // Compute the parallel products for Q*K^T (treat vector lanes separately).
  A_vec qk_vec = mul_float_float_float(q[0], k[0]);
#pragma unroll
  for (int ii = 1; ii < 8; ++ii) {
    qk_vec = vllm::fma(q[ii], k[ii], qk_vec);
  }

  // Finalize the reduction across lanes.
  float qk = sum(qk_vec);
#pragma unroll
  for (int mask = 4 / 2; mask >= 1; mask /= 2) {
    qk += VLLM_SHFL_XOR_SYNC(qk, mask);
  }
  return qk;
}

struct Qk_dot_float_4 {
  static inline __device__ float dot(const float (&q)[8], const float (&k)[8]) {
    return qk_dot_(q, k);
  }
};

// ---------------------------------------------------------------------------------------------------
// csrc/libtorch_stable/attention/attention_kernels.cuh
// ---------------------------------------------------------------------------------------------------

// Utility function for attention softmax.
// (block_sum<NUM_WARPS = 4>)
inline __device__ float block_sum(float* red_smem, float sum) {
  // Decompose the thread index into warp / lane.
  int warp = threadIdx.x / WARP_SIZE;
  int lane = threadIdx.x % WARP_SIZE;

  // Compute the sum per warp.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2) {
    sum += VLLM_SHFL_XOR_SYNC(sum, mask);
  }

  // Warp leaders store the data to shared memory.
  if (lane == 0) {
    red_smem[warp] = sum;
  }

  // Make sure the data is in shared memory.
  __syncthreads();

  // The warps compute the final sums.
  if (lane < 4) {
    sum = red_smem[lane];
  }

  // Parallel reduction inside the warp.
#pragma unroll
  for (int mask = 4 / 2; mask >= 1; mask /= 2) {
    sum += VLLM_SHFL_XOR_SYNC(sum, mask);
  }

  // Broadcast to other threads.
  return VLLM_SHFL_SYNC(sum, 0);
}

// TODO(woosuk): Merge the last two dimensions of the grid.
// Grid: (num_heads, num_seqs, max_num_partitions).
// (scalar_t = float, cache_t = float, HEAD_SIZE = 32, BLOCK_SIZE = 8, NUM_THREADS = 128,
//  KV_DTYPE = Fp8KVCacheDataType::kAuto, IS_BLOCK_SPARSE = false, PARTITION_SIZE = 0)
__device__ void paged_attention_kernel(
    float* __restrict__ exp_sums,  // [num_seqs, num_heads, max_num_partitions]
    float* __restrict__ max_logits,  // [num_seqs, num_heads,
                                     // max_num_partitions]
    float* __restrict__ out,  // [num_seqs, num_heads, max_num_partitions,
                              // head_size]
    const float* __restrict__ q,       // [num_seqs, num_heads, head_size]
    const float* __restrict__ k_cache,  // [num_blocks, num_kv_heads,
                                        // head_size/x, block_size, x]
    const float* __restrict__ v_cache,  // [num_blocks, num_kv_heads,
                                        // head_size, block_size]
    const int num_kv_heads,               // [num_heads]
    const float scale,
    const int* __restrict__ block_tables,  // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens,      // [num_seqs]
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes,  // [num_heads]
    const int q_stride, const int kv_block_stride, const int kv_head_stride,
    const float* k_scale, const float* v_scale, const int tp_rank,
    const int blocksparse_local_blocks, const int blocksparse_vert_stride,
    const int blocksparse_block_size, const int blocksparse_head_sliding_step) {
  const int seq_idx = blockIdx.y;
  const int partition_idx = blockIdx.z;
  const int max_num_partitions = gridDim.z;
  constexpr bool USE_PARTITIONING = 0 > 0;
  const int seq_len = seq_lens[seq_idx];
  if (USE_PARTITIONING && partition_idx * 0 >= seq_len) {
    // No work to do. Terminate the thread block.
    return;
  }

  const int num_seq_blocks = DIVIDE_ROUND_UP(seq_len, 8);
  const int num_blocks_per_partition =
      USE_PARTITIONING ? 0 / 8 : num_seq_blocks;

  // [start_block_idx, end_block_idx) is the range of blocks to process.
  const int start_block_idx =
      USE_PARTITIONING ? partition_idx * num_blocks_per_partition : 0;
  const int end_block_idx =
      MIN(start_block_idx + num_blocks_per_partition, num_seq_blocks);
  const int num_blocks = end_block_idx - start_block_idx;

  // [start_token_idx, end_token_idx) is the range of tokens to process.
  const int start_token_idx = start_block_idx * 8;
  const int end_token_idx =
      MIN(start_token_idx + num_blocks * 8, seq_len);
  const int num_tokens = end_token_idx - start_token_idx;

  constexpr int THREAD_GROUP_SIZE = MAX(WARP_SIZE / 8, 1);
  constexpr int NUM_THREAD_GROUPS =
      128 / THREAD_GROUP_SIZE;  // Note: This assumes THREAD_GROUP_SIZE
                                // divides NUM_THREADS
  constexpr int NUM_TOKENS_PER_THREAD_GROUP =
      DIVIDE_ROUND_UP(8, WARP_SIZE);
  constexpr int NUM_WARPS = 128 / WARP_SIZE;
  const int thread_idx = threadIdx.x;
  const int warp_idx = thread_idx / WARP_SIZE;
  const int lane = thread_idx % WARP_SIZE;

  const int head_idx = blockIdx.x;
  const int num_heads = gridDim.x;
  const int num_queries_per_kv = num_heads / num_kv_heads;
  const int kv_head_idx = head_idx / num_queries_per_kv;
  const float alibi_slope =
      alibi_slopes == nullptr ? 0.f : alibi_slopes[head_idx];

  // A vector type to store a part of a key or a query.
  // The vector size is configured in such a way that the threads in a thread
  // group fetch or compute 16 bytes at a time. For example, if the size of a
  // thread group is 4 and the data type is half, then the vector size is 16 /
  // (4 * sizeof(half)) == 2.
  constexpr int VEC_SIZE = MAX(16 / (THREAD_GROUP_SIZE * sizeof(float)), 1);
  using K_vec = float;
  using Q_vec = float;
  using Quant_vec = float;

  constexpr int NUM_ELEMS_PER_THREAD = 32 / THREAD_GROUP_SIZE;
  constexpr int NUM_VECS_PER_THREAD = NUM_ELEMS_PER_THREAD / VEC_SIZE;

  const int thread_group_idx = thread_idx / THREAD_GROUP_SIZE;
  const int thread_group_offset = thread_idx % THREAD_GROUP_SIZE;

  // Load the query to registers.
  // Each thread in a thread group has a different part of the query.
  // For example, if the thread group size is 4, then the first thread in
  // the group has 0, 4, 8, ... th vectors of the query, and the second thread
  // has 1, 5, 9, ... th vectors of the query, and so on. NOTE(woosuk): Because
  // q is split from a qkv tensor, it may not be contiguous.
  const float* q_ptr = q + seq_idx * q_stride + head_idx * 32;
  __shared__ Q_vec q_vecs[THREAD_GROUP_SIZE][NUM_VECS_PER_THREAD];
#pragma unroll
  for (int i = thread_group_idx; i < NUM_VECS_PER_THREAD;
       i += NUM_THREAD_GROUPS) {
    const int vec_idx = thread_group_offset + i * THREAD_GROUP_SIZE;
    q_vecs[thread_group_offset][i] =
        *reinterpret_cast<const Q_vec*>(q_ptr + vec_idx * VEC_SIZE);
  }
  __syncthreads();  // TODO(naed90): possible speedup if this is replaced with a
                    // memory wall right before we use q_vecs

  // Memory planning.
  extern __shared__ char shared_mem[];
  // NOTE(woosuk): We use FP32 for the softmax logits for better accuracy.
  float* logits = reinterpret_cast<float*>(shared_mem);
  // Workspace for reduction.
  __shared__ float red_smem[2 * NUM_WARPS];

  // x == THREAD_GROUP_SIZE * VEC_SIZE
  // Each thread group fetches x elements from the key at a time.
  constexpr int x = 16 / sizeof(float);
  float qk_max = -FLT_MAX;

  // Iterate over the key blocks.
  // Each warp fetches a block of keys for each iteration.
  // Each thread group in a warp fetches a key from the block, and computes
  // dot product with the query.
  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;

  // blocksparse specific vars
  int bs_block_offset;
  int q_bs_block_id;

  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
    // NOTE(woosuk): The block number is stored in int32. However, we cast it to
    // int64 because int32 can lead to overflow when this variable is multiplied
    // by large numbers (e.g., kv_block_stride).
    // For blocksparse attention: skip computation on blocks that are not
    // attended
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);

    // Load a key to registers.
    // Each thread in a thread group has a different part of the key.
    // For example, if the thread group size is 4, then the first thread in
    // the group has 0, 4, 8, ... th vectors of the key, and the second thread
    // has 1, 5, 9, ... th vectors of the key, and so on.
    for (int i = 0; i < NUM_TOKENS_PER_THREAD_GROUP; i++) {
      const int physical_block_offset =
          (thread_group_idx + i * WARP_SIZE) % 8;
      const int token_idx = block_idx * 8 + physical_block_offset;
      K_vec k_vecs[NUM_VECS_PER_THREAD];

#pragma unroll
      for (int j = 0; j < NUM_VECS_PER_THREAD; j++) {
        const float* k_ptr =
            k_cache + physical_block_number * kv_block_stride +
            kv_head_idx * kv_head_stride + physical_block_offset * x;
        const int vec_idx = thread_group_offset + j * THREAD_GROUP_SIZE;
        const int offset1 = (vec_idx * VEC_SIZE) / x;
        const int offset2 = (vec_idx * VEC_SIZE) % x;

        k_vecs[j] = *reinterpret_cast<const K_vec*>(
            k_ptr + offset1 * 8 * x + offset2);
      }

      // Compute dot product.
      // This includes a reduction across the threads in the same thread group.
      float qk = scale * Qk_dot_float_4::dot(
                             q_vecs[thread_group_offset], k_vecs);
      // Add the ALiBi bias if slopes are given.
      qk += (alibi_slope != 0) ? alibi_slope * (token_idx - seq_len + 1) : 0;

      if (thread_group_offset == 0) {
        // Store the partial reductions to shared memory.
        // NOTE(woosuk): It is required to zero out the masked logits.
        const bool mask = token_idx >= seq_len;
        logits[token_idx - start_token_idx] = mask ? 0.f : qk;
        // Update the max value.
        qk_max = mask ? qk_max : fmaxf(qk_max, qk);
      }
    }
  }

  // Perform reduction across the threads in the same warp to get the
  // max qk value for each "warp" (not across the thread block yet).
  // The 0-th thread of each thread group already has its max qk value.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= THREAD_GROUP_SIZE; mask /= 2) {
    qk_max = fmaxf(qk_max, VLLM_SHFL_XOR_SYNC(qk_max, mask));
  }
  if (lane == 0) {
    red_smem[warp_idx] = qk_max;
  }
  __syncthreads();

  // TODO(woosuk): Refactor this part.
  // Get the max qk value for the sequence.
  qk_max = lane < NUM_WARPS ? red_smem[lane] : -FLT_MAX;
#pragma unroll
  for (int mask = NUM_WARPS / 2; mask >= 1; mask /= 2) {
    qk_max = fmaxf(qk_max, VLLM_SHFL_XOR_SYNC(qk_max, mask));
  }
  // Broadcast the max qk value to all threads.
  qk_max = VLLM_SHFL_SYNC(qk_max, 0);

  // Get the sum of the exp values.
  float exp_sum = 0.f;
  for (int i = thread_idx; i < num_tokens; i += 128) {
    float val = __expf(logits[i] - qk_max);
    logits[i] = val;
    exp_sum += val;
  }
  exp_sum = block_sum(&red_smem[NUM_WARPS], exp_sum);

  // Compute softmax.
  const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
  for (int i = thread_idx; i < num_tokens; i += 128) {
    logits[i] *= inv_sum;
  }
  __syncthreads();

  // If partitioning is enabled, store the max logit and exp_sum.
  if (USE_PARTITIONING && thread_idx == 0) {
    float* max_logits_ptr = max_logits +
                            seq_idx * num_heads * max_num_partitions +
                            head_idx * max_num_partitions + partition_idx;
    *max_logits_ptr = qk_max;
    float* exp_sums_ptr = exp_sums + seq_idx * num_heads * max_num_partitions +
                          head_idx * max_num_partitions + partition_idx;
    *exp_sums_ptr = exp_sum;
  }

  // Each thread will fetch 16 bytes from the value cache at a time.
  constexpr int V_VEC_SIZE = MIN(16 / sizeof(float), 8);
  using V_vec = float4;
  using L_vec = float4;
  using V_quant_vec = float4;
  using Float_L_vec = float4;

  constexpr int NUM_V_VECS_PER_ROW = 8 / V_VEC_SIZE;
  constexpr int NUM_ROWS_PER_ITER = WARP_SIZE / NUM_V_VECS_PER_ROW;
  constexpr int NUM_ROWS_PER_THREAD =
      DIVIDE_ROUND_UP(32, NUM_ROWS_PER_ITER);

  // NOTE(woosuk): We use FP32 for the accumulator for better accuracy.
  float accs[NUM_ROWS_PER_THREAD];
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    accs[i] = 0.f;
  }

  float zero_value;
  zero(zero_value);
  for (int block_idx = start_block_idx + warp_idx; block_idx < end_block_idx;
       block_idx += NUM_WARPS) {
    // NOTE(woosuk): The block number is stored in int32. However, we cast it to
    // int64 because int32 can lead to overflow when this variable is multiplied
    // by large numbers (e.g., kv_block_stride).
    // For blocksparse attention: skip computation on blocks that are not
    // attended
    const int64_t physical_block_number =
        static_cast<int64_t>(block_table[block_idx]);
    const int physical_block_offset = (lane % NUM_V_VECS_PER_ROW) * V_VEC_SIZE;
    const int token_idx = block_idx * 8 + physical_block_offset;
    L_vec logits_vec;
    from_float(logits_vec, *reinterpret_cast<Float_L_vec*>(logits + token_idx -
                                                           start_token_idx));

    const float* v_ptr = v_cache + physical_block_number * kv_block_stride +
                         kv_head_idx * kv_head_stride;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < 32) {
        const int offset = row_idx * 8 + physical_block_offset;
        V_vec v_vec;

        v_vec = *reinterpret_cast<const V_vec*>(v_ptr + offset);
        if (block_idx == num_seq_blocks - 1) {
          // NOTE(woosuk): When v_vec contains the tokens that are out of the
          // context, we should explicitly zero out the values since they may
          // contain NaNs. See
          // https://github.com/vllm-project/vllm/issues/641#issuecomment-1682544472
          float* v_vec_ptr = reinterpret_cast<float*>(&v_vec);
#pragma unroll
          for (int j = 0; j < V_VEC_SIZE; j++) {
            v_vec_ptr[j] = token_idx + j < seq_len ? v_vec_ptr[j] : zero_value;
          }
        }
        accs[i] += dot(logits_vec, v_vec);
      }
    }
  }

  // Perform reduction within each warp.
#pragma unroll
  for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
    float acc = accs[i];
#pragma unroll
    for (int mask = NUM_V_VECS_PER_ROW / 2; mask >= 1; mask /= 2) {
      acc += VLLM_SHFL_XOR_SYNC(acc, mask);
    }
    accs[i] = acc;
  }

  // NOTE(woosuk): A barrier is required because the shared memory space for
  // logits is reused for the output.
  __syncthreads();

  // Perform reduction across warps.
  float* out_smem = reinterpret_cast<float*>(shared_mem);
#pragma unroll
  for (int i = NUM_WARPS; i > 1; i /= 2) {
    int mid = i / 2;
    // Upper warps write to shared memory.
    if (warp_idx >= mid && warp_idx < i) {
      float* dst = &out_smem[(warp_idx - mid) * 32];
#pragma unroll
      for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
        const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
        if (row_idx < 32 && lane % NUM_V_VECS_PER_ROW == 0) {
          dst[row_idx] = accs[i];
        }
      }
    }
    __syncthreads();

    // Lower warps update the output.
    if (warp_idx < mid) {
      const float* src = &out_smem[warp_idx * 32];
#pragma unroll
      for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
        const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
        if (row_idx < 32 && lane % NUM_V_VECS_PER_ROW == 0) {
          accs[i] += src[row_idx];
        }
      }
    }
    __syncthreads();
  }

  // Write the final output.
  if (warp_idx == 0) {
    float* out_ptr =
        out + seq_idx * num_heads * max_num_partitions * 32 +
        head_idx * max_num_partitions * 32 + partition_idx * 32;
#pragma unroll
    for (int i = 0; i < NUM_ROWS_PER_THREAD; i++) {
      const int row_idx = lane / NUM_V_VECS_PER_ROW + i * NUM_ROWS_PER_ITER;
      if (row_idx < 32 && lane % NUM_V_VECS_PER_ROW == 0) {
        from_float(*(out_ptr + row_idx), accs[i]);
      }
    }
  }
}

// Grid: (num_heads, num_seqs, 1).
// (scalar_t = float, cache_t = float, HEAD_SIZE = 32, BLOCK_SIZE = 8, NUM_THREADS = 128,
//  KV_DTYPE = Fp8KVCacheDataType::kAuto, IS_BLOCK_SPARSE = false)
// Parameters renamed to the buffers of the spec: out -> ret, k_cache -> key_cache, v_cache -> value_cache.
// Runtime scalars (and the null / unused pointers alibi_slopes, k_scale, v_scale) are const locals with
// the values the v1 launcher passes for these shapes (see NOTES.md).
__global__ void paged_attention_v1_kernel(
    float* __restrict__ ret,               // [num_seqs, num_heads, head_size]
    const float* __restrict__ q,           // [num_seqs, num_heads, head_size]
    const float* __restrict__ key_cache,   // [num_blocks, num_kv_heads,
                                           // head_size/x, block_size, x]
    const float* __restrict__ value_cache, // [num_blocks, num_kv_heads,
                                           // head_size, block_size]
    const int* __restrict__ block_tables,  // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ seq_lens) {    // [num_seqs]
  const int num_kv_heads = 1;
  const float scale = 0.176776695f;
  const int max_num_blocks_per_seq = 5;
  const float* __restrict__ alibi_slopes = nullptr;
  const int q_stride = 64;
  const int kv_block_stride = 256;
  const int kv_head_stride = 256;
  const float* k_scale = nullptr;
  const float* v_scale = nullptr;
  const int tp_rank = 0;
  const int blocksparse_local_blocks = 0;
  const int blocksparse_vert_stride = 0;
  const int blocksparse_block_size = 64;
  const int blocksparse_head_sliding_step = 0;
  paged_attention_kernel(
      /* exp_sums */ nullptr, /* max_logits */ nullptr, ret, q, key_cache,
      value_cache, num_kv_heads, scale, block_tables, seq_lens,
      max_num_blocks_per_seq, alibi_slopes, q_stride, kv_block_stride,
      kv_head_stride, k_scale, v_scale, tp_rank, blocksparse_local_blocks,
      blocksparse_vert_stride, blocksparse_block_size,
      blocksparse_head_sliding_step);
}

}  // namespace vllm
