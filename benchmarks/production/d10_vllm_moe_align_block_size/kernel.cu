// vLLM csrc/moe/moe_align_sum_kernels.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 119-402
// (get_local_expert_id, _moe_align_block_size, _count_and_sort_expert_tokens,
// moe_align_block_size_kernel, count_and_sort_expert_tokens_kernel), as launched by the host function
// moe_align_block_size (lines 670-791 of the same file) on its non-small-batch path
// (small_batch_expert_mode = (numel < 1024) && (num_experts <= 64) is false because num_experts = 65).
// Instantiated for scalar_t = int32_t (VLLM_STABLE_DISPATCH_INTEGRAL_AND_UNSIGNED_TYPES, topk_ids int32),
// no expert_map (has_expert_map = false; the host passes an empty int32 tensor), scatter_idx = nullptr,
// CUDA (not ROCm): WARP_SIZE = 32. Shapes: topk_ids [4, 2] (numel = 8), num_experts = 65,
// block_size = 16, sorted_token_ids.size(0) = max_num_tokens_padded = min(8 + 65 * 15, 8 * 16) = 128
// (vllm/model_executor/layers/fused_moe/moe_align_block_size.py), max_num_m_blocks = 8.
// The small-batch kernel (_moe_align_block_size_small_batch_expert, lines 232-336) lies in the pinned
// range but is not launched in this configuration, so it is not part of this file.
// See NOTES.md for every change.
//
// Upstream launches (host function moe_align_block_size):
//   padded_num_experts = 96, experts_per_warp = 32, threads = 1024,
//   align_kernel<<<2, 1024, num_warps * experts_per_warp * sizeof(int32_t) = 3 * 32 * 4 = 384 B dynamic smem>>>
//   sort_kernel<<<dim3(1, actual_blocks = ceil(8 / 256) = 1), block_threads = 256, 0>>>
// The launch grammar has a 1-D grid and no dynamic shared memory size: the first line omits the
// 384 bytes of dynamic shared memory, the second writes the grid dim3(1, 1) as 1 (the kernel reads
// blockIdx.y and gridDim.y).
//
// lemma: shape topk_ids 4 2
// lemma: shape ret0 128
// lemma: shape ret1 8
// lemma: shape ret2 1
// lemma: shape cumsum_buffer 66
// lemma: launch moe_align_block_size_kernel grid 2 block 1024
// lemma: launch count_and_sort_expert_tokens_kernel grid 1 block 256

#include <cstdint>
#include <cstddef>

// --- csrc/core/cuda_compat.h (not USE_ROCM)
#define WARP_SIZE 32

// --- csrc/moe/moe_align_sum_kernels.cu line 17
#define CEILDIV(x, y) (((x) + (y) - 1) / (y))

// --- minimal declaration of cub::BlockScan<int32_t, 1024> (CUB, external library; not inlined)
namespace cub {
template <typename T, int BLOCK_DIM_X>
class BlockScan {
 public:
  struct TempStorage {
    T storage[BLOCK_DIM_X];
  };
  __device__ BlockScan(TempStorage& temp_storage);
  __device__ void ExclusiveSum(T input, T& output);
};
}  // namespace cub

// --- lines 118-131: get_local_expert_id<int32_t>
__device__ __forceinline__ int get_local_expert_id(
    size_t idx, const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_map, int32_t num_experts,
    bool has_expert_map) {
  int expert_id = topk_ids[idx];
  if (expert_id >= num_experts || expert_id < 0) {
    return -1;
  }
  if (has_expert_map) {
    expert_id = expert_map[expert_id];
  }
  return expert_id;
}

// --- lines 133-230: _moe_align_block_size<int32_t>
__device__ void _moe_align_block_size(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map, int32_t num_experts,
    int32_t padded_num_experts, int32_t experts_per_warp, int32_t block_size,
    size_t numel, int32_t* __restrict__ cumsum, int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks, int32_t model_offset, int32_t inactive_expert_id,
    int32_t topk_num, int32_t* token_mask, bool has_expert_map) {
  extern __shared__ int32_t shared_counts[];

  // Compute input buffer offsets. Typically these will all be 0, except when
  // using Multi LoRA.
  int sorted_token_ids_offset = max_num_tokens_padded * model_offset;
  int expert_ids_offset = max_num_m_blocks * model_offset;
  int cumsum_offset = (num_experts + 1) * model_offset;

  // Use separate threadblocks to fill sorted_token_ids.
  // This is safe since the current kernel does not use sorted_token_ids.
  if (blockIdx.x % 2) {
    // Initialize sorted_token_ids with numel
    for (size_t it = threadIdx.x; it < max_num_tokens_padded;
         it += blockDim.x) {
      sorted_token_ids[sorted_token_ids_offset + it] = numel;
    }
    return;
  }

  const int warp_id = threadIdx.x / WARP_SIZE;
  const int my_expert_start = warp_id * experts_per_warp;

  for (int i = 0; i < experts_per_warp; ++i) {
    if (my_expert_start + i < padded_num_experts) {
      shared_counts[warp_id * experts_per_warp + i] = 0;
    }
  }

  __syncthreads();

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  for (size_t i = tid; i < numel; i += stride) {
    if (int expert_id = get_local_expert_id(i, topk_ids, expert_map,
                                            num_experts, has_expert_map);
        expert_id != -1) {
      int warp_idx = expert_id / experts_per_warp;
      int expert_offset = expert_id % experts_per_warp;
      int mask = token_mask == nullptr ? 1 : token_mask[i / topk_num];
      atomicAdd(&shared_counts[warp_idx * experts_per_warp + expert_offset],
                mask);
    }
  }

  __syncthreads();

  // Compute prefix sum over token counts per expert
  using BlockScan = cub::BlockScan<int32_t, 1024>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  int expert_count = 0;
  int expert_id = threadIdx.x;
  if (expert_id < num_experts) {
    int warp_idx = expert_id / experts_per_warp;
    int expert_offset = expert_id % experts_per_warp;
    expert_count = shared_counts[warp_idx * experts_per_warp + expert_offset];
    expert_count = CEILDIV(expert_count, block_size) * block_size;
  }

  int cumsum_val;
  BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val);
  if (expert_id <= num_experts) {
    cumsum[cumsum_offset + expert_id] = cumsum_val;
  }

  if (expert_id == num_experts) {
    total_tokens_post_pad[model_offset] = cumsum_val;
  }

  __syncthreads();

  if (threadIdx.x < num_experts) {
    for (int i = cumsum[cumsum_offset + threadIdx.x];
         i < cumsum[cumsum_offset + threadIdx.x + 1]; i += block_size) {
      expert_ids[expert_ids_offset + i / block_size] = threadIdx.x;
    }
  }

  // Fill remaining expert_ids with -1
  const size_t fill_start_idx =
      cumsum[cumsum_offset + num_experts] / block_size + threadIdx.x;
  for (size_t i = fill_start_idx; i < max_num_m_blocks; i += blockDim.x) {
    expert_ids[expert_ids_offset + i] = inactive_expert_id;
  }
}

// --- lines 337-365: _count_and_sort_expert_tokens<int32_t>
__device__ void _count_and_sort_expert_tokens(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids, int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map, size_t numel, int32_t num_experts,
    int32_t max_num_tokens_padded, int32_t* __restrict__ token_mask,
    int32_t model_offset, int32_t topk_num, bool has_expert_map,
    int32_t* scatter_idx = nullptr) {
  const size_t tid = blockIdx.y * blockDim.x + threadIdx.x;
  const size_t stride = blockDim.x * gridDim.y;

  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, expert_map, num_experts,
                                        has_expert_map);
    bool valid =
        expert_id != -1 && (token_mask == nullptr || token_mask[i / topk_num]);
    if (scatter_idx != nullptr) {
      scatter_idx[i] = valid ? static_cast<int32_t>(i) : -1;
    }
    if (expert_id != -1) {
      if (token_mask == nullptr || token_mask[i / topk_num]) {
        int32_t rank_post_pad = atomicAdd(
            &cumsum_buffer[(model_offset * (num_experts + 1)) + expert_id], 1);
        sorted_token_ids[max_num_tokens_padded * model_offset + rank_post_pad] =
            i;
      }
    }
  }
}

// --- lines 367-381: moe_align_block_size_kernel<int32_t>
// parameters renamed: sorted_token_ids -> ret0, expert_ids -> ret1, total_tokens_post_pad -> ret2,
// cumsum -> cumsum_buffer (the cumsum_buffer tensor of the host); scalar parameters become const locals.
__global__ void moe_align_block_size_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ ret0, int32_t* __restrict__ ret1,
    int32_t* __restrict__ ret2,
    int32_t* __restrict__ expert_map, int32_t* __restrict__ cumsum_buffer) {
  const int32_t num_experts = 65;
  const int32_t padded_num_experts = 96;
  const int32_t experts_per_warp = 32;
  const int32_t block_size = 16;
  const size_t numel = 8;
  const int32_t max_num_tokens_padded = 128;
  const int32_t topk_num = 2;
  const bool has_expert_map = false;
  _moe_align_block_size(
      topk_ids, ret0, ret1, ret2, expert_map,
      num_experts, padded_num_experts, experts_per_warp, block_size, numel,
      cumsum_buffer, max_num_tokens_padded, CEILDIV(max_num_tokens_padded, block_size),
      0, -1, topk_num, nullptr, has_expert_map);
}

// --- lines 383-394: count_and_sort_expert_tokens_kernel<int32_t>
// parameter renamed: sorted_token_ids -> ret0; scalar parameters become const locals;
// scatter_idx (nullptr from the host, no scatter_idx requested) becomes a const local nullptr.
__global__ void count_and_sort_expert_tokens_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ ret0, int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map) {
  const size_t numel = 8;
  const int32_t num_experts = 65;
  const int32_t max_num_tokens_padded = 128;
  const int32_t topk_num = 2;
  const bool has_expert_map = false;
  int32_t* const scatter_idx = nullptr;
  _count_and_sort_expert_tokens(
      topk_ids, ret0, cumsum_buffer, expert_map, numel, num_experts,
      max_num_tokens_padded, nullptr, 0, topk_num, has_expert_map, scatter_idx);
}
