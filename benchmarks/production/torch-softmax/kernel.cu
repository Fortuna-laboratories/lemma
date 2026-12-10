// PyTorch aten/src/ATen/native/cuda/PersistentSoftmax.cuh @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 73-218 (softmax_warp_forward), as launched by dispatch_softmax_forward (lines 310-377, from
// host_softmax in aten/src/ATen/native/cuda/SoftMax.cu lines 1344-1349), instantiated for
//   input_t = output_t = acc_t = float, log2_elements = 6 (softmax_elements = 64), is_log_softmax = false,
//   is_masked = false, WARP_SIZE_PARAM = 32 (CUDA, not USE_ROCM);
//   runtime arguments batch_size = 16, stride = 64, element_count = 64, mask = nullptr,
//   head_chunk_size = -1, is_transformer_mask = false.
// Helpers Add, Max, warp_reduce (PersistentSoftmax.cuh lines 19-50) and WARP_SHFL_XOR
// (aten/src/ATen/cuda/DeviceUtils.cuh lines 39-47, non-ROCm branch) inlined from the same commit.
// See NOTES.md.
//
// Upstream launch: blocks = (16 + 8 - 1) / 8 = 2, threads = dim3(32, 4, 1), no dynamic shared memory.
// The lemma launch line takes a 1-D block only, so the block is written as its 128 threads (blocker).
//
// lemma: shape src 16 64
// lemma: shape ret 16 64
// lemma: launch softmax_warp_forward grid 2 block 128

#include <cuda_fp16.h>
#include <cuda/std/limits>
namespace std { using namespace ::cuda::std; using ::exp; }

// --- aten/src/ATen/cuda/DeviceUtils.cuh lines 39-47: WARP_SHFL_XOR<float> (non-ROCm branch)
__device__ __forceinline__ float WARP_SHFL_XOR(float value, int laneMask, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_xor_sync(mask, value, laneMask, width);
}

// --- PersistentSoftmax.cuh lines 19-24: Add<float>
struct Add_float {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return a + b;
  }
};

// --- PersistentSoftmax.cuh lines 26-31: Max<float>
struct Max_float {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return a < b ? b : a;
  }
};

// --- PersistentSoftmax.cuh lines 39-50: warp_reduce<float, WARP_BATCH = 2, WARP_SIZE = 32, Max>
__device__ __forceinline__ void warp_reduce_Max(float* sum) {
    Max_float r;
    #pragma unroll
    for (int offset = 32 / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0;  i < 2;  ++i) {
            float b = WARP_SHFL_XOR(sum[i], offset, 32);
            sum[i] = r(sum[i], b);
        }
    }
}

// --- PersistentSoftmax.cuh lines 39-50: warp_reduce<float, WARP_BATCH = 2, WARP_SIZE = 32, Add>
__device__ __forceinline__ void warp_reduce_Add(float* sum) {
    Add_float r;
    #pragma unroll
    for (int offset = 32 / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0;  i < 2;  ++i) {
            float b = WARP_SHFL_XOR(sum[i], offset, 32);
            sum[i] = r(sum[i], b);
        }
    }
}

// --- PersistentSoftmax.cuh lines 73-218: softmax_warp_forward<float, float, float, 6, false, false, 32>
__global__ void softmax_warp_forward(float *ret, const float *src)
{
    const int batch_size = 16;
    const int stride = 64;
    const int element_count = 64;
    const bool *mask = nullptr;
    const int head_chunk_size = -1;
    const bool is_transformer_mask = false;
    // WARP_SIZE and WARP_BATCH must match the return values batches_per_warp and warp_size of method warp_softmax_forward_kernel.
    constexpr int next_power_of_two = 1 << 6;
    constexpr int WARP_SIZE = (next_power_of_two < 32) ? next_power_of_two : 32;
    constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;
    constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;

    int first_batch = (blockDim.y * blockIdx.x + threadIdx.y) * WARP_BATCH;

    // batch_size might not be a multiple of WARP_BATCH. Check how
    // many batches have to computed within this WARP.
    int local_batches = batch_size - first_batch;
    if (local_batches > WARP_BATCH)
        local_batches = WARP_BATCH;

    // there might be multiple batches per warp. compute the index within the batch
    int local_idx = threadIdx.x;
    int idx_offset = first_batch * stride + local_idx;

    src += idx_offset;
    ret += idx_offset;

    if (is_transformer_mask) {
        mask += ((first_batch * stride) / head_chunk_size) * stride + local_idx;
    } else {
        mask += idx_offset;
    }
    // The nested loops over WARP_BATCH and then WARP_ITERATIONS can be simplified to one loop,
    // but I think doing so would obfuscate the logic of the algorithm, thus I chose to keep
    // the nested loops.
    // This should have no impact on performance because the loops are unrolled anyway.

    // load data from global memory
    float elements[WARP_BATCH][WARP_ITERATIONS];
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            int element_index = local_idx + it * WARP_SIZE;
            if (element_index < batch_element_count) {
                elements[i][it] = src[i*element_count+it*WARP_SIZE];
            } else {
                elements[i][it] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    // compute max_value
    float max_value[WARP_BATCH];
    #pragma unroll
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
        bool is_meaningful_max = false;
        max_value[i] = elements[i][0];
        #pragma unroll
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            max_value[i] = max_value[i] > elements[i][it] ? max_value[i] : elements[i][it];
        }
    }
    warp_reduce_Max(max_value);

    float sum[WARP_BATCH] { 0.0f };
    #pragma unroll
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
        #pragma unroll
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            elements[i][it] = std::exp(elements[i][it] - max_value[i]);
            sum[i] += elements[i][it];
        }
    }
    warp_reduce_Add(sum);

    // store result
    #pragma unroll
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        if (i >= local_batches)
            break;
        #pragma unroll
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            int element_index = local_idx + it * WARP_SIZE;
            if (element_index < element_count) {
                if (sum[i] == 0) {
                    ret[i*element_count+it*WARP_SIZE] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    ret[i*element_count+it*WARP_SIZE] = elements[i][it] / sum[i];
                }
            } else {
                break;
            }
        }
    }
}
