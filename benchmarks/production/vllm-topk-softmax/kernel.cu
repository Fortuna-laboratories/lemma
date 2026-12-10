// vLLM csrc/moe/topk_softmax_kernels.cu @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 361-729
// (vllm::moe::topkGating), as launched by topk_softmax -> dispatch_topk_launch<float, SCORING_SOFTMAX>
// -> topkGatingKernelLauncher<int, float, SCORING_SOFTMAX> (case 8: LAUNCH_TOPK(8, 4, 16))
// -> topkGatingLauncherHelper<8, 4, 32, 16, int, float, SCORING_SOFTMAX, false>, instantiated for
//   VPT = 4, NUM_EXPERTS = 8, WARPS_PER_CTA = 4, BYTES_PER_LDG = 16, WARP_SIZE_PARAM = 32, IndType = int,
//   InputType = float, SF = SCORING_SOFTMAX, FULL_WARP_SELECT = false, PADDED = false,
//   device code for sm_80 (__CUDA_ARCH__ = 800: no PDL block; VLLM_TOPK_HAS_WARP_REDUX = 1 but the
//   FULL_WARP_SELECT branch is not instantiated),
//   num_rows = 65 tokens, k = 2, renormalize = true, finished = bias = is_padding = nullptr,
//   start_expert = 0, end_expert = num_cols = row_stride = 8, routed_scaling_factor = 1.0.
// Helpers inlined from the same file (AlignedArray) and csrc/core/cuda_compat.h (VLLM_SHFL_XOR_SYNC_WIDTH)
// at the same commit. See NOTES.md.
//
// Upstream launch: num_warps = (65 + 16 - 1) / 16 = 5, num_blocks = (5 + 4 - 1) / 4 = 2,
// block_dim = dim3(32, 4), no dynamic shared memory (cudaLaunchKernelEx; the launch grammar states a
// 1-D block only, so 32 * 4 = 128 is written below).
//
// lemma: shape input 65 8
// lemma: shape ret0 65 2
// lemma: shape ret1 65 2
// lemma: shape ret2 65 2
// lemma: launch topkGating grid 2 block 128

// Port scaffolding (NOTES.md, NVRTC): no host headers. Fixed-width integers are typedefs; FLT_MAX is the
// <float.h> value (NVRTC defines no FLT_MAX, and <cuda/std/cfloat> defines nothing under NVRTC).
typedef long long int64_t;
typedef unsigned int uint32_t;
#define FLT_MAX 3.40282346638528859811704183484516925e+38F

// --- csrc/moe/topk_softmax_kernels.cu lines 47-57: AlignedArray<float, 4> (Alignment = sizeof(float) * 4)
struct alignas(sizeof(float) * 4) AlignedArray_float_4 {
    float data[4];
};

// --- csrc/moe/topk_softmax_kernels.cu lines 361-729: topkGating<4, 8, 4, 16, 32, int, float, SCORING_SOFTMAX,
// false, false>
__launch_bounds__(4 * 32) __global__
    void topkGating(const float* input, float* ret0, int* ret1, int* ret2)
{
    const bool* finished = nullptr;
    const int num_rows = 65;
    const int k = 2;
    const int start_expert = 0;
    const int end_expert = 8;
    const bool renormalize = true;
    const float* bias = nullptr;
    const double routed_scaling_factor = 1.0;
    const bool* is_padding = nullptr;
    const int num_cols = 8;
    const int64_t row_stride = 8;

    // Number of bytes each thread pulls in per load
    static constexpr int ELTS_PER_LDG = 16 / sizeof(float);
    static constexpr int ELTS_PER_ROW = 8;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / 4;
    static constexpr int LDG_PER_THREAD = 4 / ELTS_PER_LDG;

    // We have NUM_EXPERTS elements per row. We specialize for small #experts
    static constexpr int ELTS_PER_WARP = 32 * 4;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA = 4 * ROWS_PER_WARP;

    // ===================== From this point, we finally start computing run-time variables. ========================

    // Compute CTA and warp rows. We pack multiple rows into a single warp, and a block contains WARPS_PER_CTA warps.
    // This, each block processes a chunk of rows. We start by computing the start row for each block.
    const int cta_base_row = blockIdx.x * ROWS_PER_CTA;

    // Now, using the base row per thread block, we compute the base row per warp.
    const int warp_base_row = cta_base_row + threadIdx.y * ROWS_PER_WARP;

    // The threads in a warp are split into sub-groups that will work on a row.
    // We compute row offset for each thread sub-group
    const int thread_row_in_warp = threadIdx.x / THREADS_PER_ROW;
    const int thread_row = warp_base_row + thread_row_in_warp;

    // Threads with indices out of bounds should early exit here.
    if (thread_row >= num_rows)
    {
        return;
    }
    const bool row_is_active = finished ? !finished[thread_row] : true;

    // We finally start setting up the read pointers for each thread. First, each thread jumps to the start of the
    // row it will read.
    const int ncols = false ? num_cols : 8;
    const float* thread_row_ptr = input + (false ? thread_row * row_stride : thread_row * ELTS_PER_ROW);

    // Now, we compute the group each thread belong to in order to determine the first column to start loads.
    const int thread_group_idx = threadIdx.x % THREADS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const float* thread_read_ptr = thread_row_ptr + first_elt_read_by_thread;

    // Finally, we pull in the data from global mem
    float row_chunk[4];

    // NOTE(zhuhaoran): dispatch different input types loading, BF16/FP16 convert to float
    {
        using VecType = AlignedArray_float_4;
        VecType* row_chunk_vec_ptr = reinterpret_cast<VecType*>(&row_chunk);
        const VecType* vec_thread_read_ptr = reinterpret_cast<const VecType*>(thread_read_ptr);
#pragma unroll
        for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
            row_chunk_vec_ptr[ii] = vec_thread_read_ptr[ii * THREADS_PER_ROW];
        }
    }

    {
      // First, we perform a max reduce within the thread.
      float thread_max = row_chunk[0];
#pragma unroll
      for (int ii = 1; ii < 4; ++ii) {
        thread_max = max(thread_max, row_chunk[ii]);
      }

// Now, we find the max within the thread group and distribute among the threads. We use a butterfly reduce.
#pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
      {
        thread_max = max(thread_max, __shfl_xor_sync(uint32_t(-1), thread_max, mask, THREADS_PER_ROW));
      }

      // From this point, thread max in all the threads have the max within the row.
      // Now, we subtract the max from each element in the thread and take the exp. We also compute the thread local sum.
      float row_sum = 0;
#pragma unroll
      for (int ii = 0; ii < 4; ++ii)
      {
        row_chunk[ii] = expf(row_chunk[ii] - thread_max);
        row_sum += row_chunk[ii];
      }

// Now, we perform the sum reduce within each thread group. Similar to the max reduce, we use a bufferfly pattern.
#pragma unroll
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
      {
        row_sum += __shfl_xor_sync(uint32_t(-1), row_sum, mask, THREADS_PER_ROW);
      }

      // From this point, all threads have the max and the sum for their rows in the thread_max and thread_sum variables
      // respectively. Finally, we can scale the rows for the softmax. Technically, for top-k gating we don't need to
      // compute the entire softmax row. We can likely look at the maxes and only compute for the top-k values in the row.
      // However, this kernel will likely not be a bottle neck and it seems better to closer match torch and find the
      // argmax after computing the softmax.
      const float reciprocal_row_sum = 1.f / row_sum;

#pragma unroll
      for (int ii = 0; ii < 4; ++ii)
      {
        row_chunk[ii] = row_chunk[ii] * reciprocal_row_sum;
      }
    }

    // Fix: clamp NaN/Inf values to 0 to prevent duplicate expert IDs.
    // NaN gating (from degenerate hidden states in CUDA graph padding) causes
    // softmax to produce all-NaN, which makes the argmax loop always pick
    // expert 0 for every top-k slot, producing duplicate expert IDs that
    // crash FlashInfer's three-step MoE sort.
    // With 0s, the argmax uses index tie-breaking to pick [0,1,2,...,k-1].
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
      if (isnan(row_chunk[ii]) || isinf(row_chunk[ii])) {
        row_chunk[ii] = 0.f;
      }
    }

    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    // If bias is not null, use biased value for selection
    float row_chunk_for_choice[4];
    // Apply correction bias
    if (bias != nullptr) {
#pragma unroll
      for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
          const int expert = first_elt_read_by_thread + ldg * COLS_PER_GROUP_LDG + ii;
          // A masked column must lose even to a negatively biased expert.
          float bias_val = expert < ncols ? bias[expert] : -FLT_MAX;
          row_chunk_for_choice[ldg * ELTS_PER_LDG + ii] = row_chunk[ldg * ELTS_PER_LDG + ii] + bias_val;
        }
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < 4; ++ii) {
        row_chunk_for_choice[ii] = row_chunk[ii];
      }
    }

    // Now, row_chunk contains the softmax / sigmoid of the row chunk. Now, I want to find the topk elements in each row, along
    // with the max index.
    int start_col = first_elt_read_by_thread;

    float selected_sum = 0.f;
    for (int k_idx = 0; k_idx < k; ++k_idx)
    {
        // First, each thread does the local argmax
        float max_val_for_choice = row_chunk_for_choice[0];
        float max_val = row_chunk[0];
        int expert = start_col;
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD; ++ldg, col += COLS_PER_GROUP_LDG)
        {
#pragma unroll
            for (int ii = 0; ii < ELTS_PER_LDG; ++ii)
            {
                float val_for_choice = row_chunk_for_choice[ldg * ELTS_PER_LDG + ii];
                float val = row_chunk[ldg * ELTS_PER_LDG + ii];

                // No check on the experts here since columns with the smallest index are processed first and only
                // updated if > (not >=)
                if (val_for_choice > max_val_for_choice)
                {
                    max_val_for_choice = val_for_choice;
                    max_val = val;
                    expert = col + ii;
                }
            }
        }

// Now, we perform the argmax reduce. We use the butterfly pattern so threads reach consensus about the max.
// This will be useful for K > 1 so that the threads can agree on "who" had the max value. That thread can
// then blank out their max with -inf and the warp can run more iterations...
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2)
        {
            float other_max_for_choice = __shfl_xor_sync(uint32_t(-1), max_val_for_choice, mask, THREADS_PER_ROW);
            float other_max = __shfl_xor_sync(uint32_t(-1), max_val, mask, THREADS_PER_ROW);
            int other_expert = __shfl_xor_sync(uint32_t(-1), expert, mask, THREADS_PER_ROW);

            // We want lower indices to "win" in every thread so we break ties this way
            if (other_max_for_choice > max_val_for_choice || (other_max_for_choice == max_val_for_choice && other_expert < expert))
            {
                max_val_for_choice = other_max_for_choice;
                max_val = other_max;
                expert = other_expert;
            }
        }

        // Write the max for this k iteration to global memory.
        if (thread_group_idx == 0)
        {
            // Add a guard to ignore experts not included by this node
            const bool node_uses_expert = expert >= start_expert && expert < end_expert;
            const bool should_process_row = row_is_active && node_uses_expert;
            const bool is_pad_row = is_padding != nullptr && is_padding[thread_row];

            // The lead thread from each sub-group will write out the final results to global memory. (This will be a
            // single) thread per row of the input/output matrices.
            const int idx = k * thread_row + k_idx;
            ret0[idx] = max_val;
            ret1[idx] = is_pad_row ? static_cast<int>(-1)
                                       : (should_process_row ? (expert - start_expert) : ncols);
            ret2[idx] = k_idx * num_rows + thread_row;
            if (renormalize) {
                selected_sum += max_val;
            }
        }

        // Finally, we clear the value in the thread with the current max if there is another iteration to run.
        if (k_idx + 1 < k)
        {
            const int ldg_group_for_expert = expert / COLS_PER_GROUP_LDG;
            const int thread_to_clear_in_group = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;

            // Only the thread in the group which produced the max will reset the "winning" value to -inf.
            if (thread_group_idx == thread_to_clear_in_group)
            {
                const int offset_for_expert = expert % ELTS_PER_LDG;
                // Safe to set to any negative value since row_chunk values must be between 0 and 1.
                row_chunk_for_choice[ldg_group_for_expert * ELTS_PER_LDG + offset_for_expert] = -10000.f;
            }
        }
    }

    // Apply renormalization and routed scaling factor to final weights.
    if (thread_group_idx == 0) {
      float scale = static_cast<float>(routed_scaling_factor);
      if (renormalize) {
        const float denom = selected_sum > 0.f ? selected_sum : 1.f;
        scale /= denom;
      }
      for (int k_idx = 0; k_idx < k; ++k_idx) {
        const int idx = k * thread_row + k_idx;
        ret0[idx] = ret0[idx] * scale;
      }
    }
}
