// OpenFold openfold/utils/kernel/csrc/softmax_cuda_kernel.cu @ be2ec1841f16c966c65ae0e7599ebbadc725757d,
// lines 48-104 (attn_softmax_inplace_<T>), as launched by attn_softmax_inplace_forward_ (lines 107-129)
// for an fp32 tensor: T = float. Runtime arguments rows = 6, cols = 33.
// Helpers WarpAllReduceMax / WarpAllReduceSum (lines 33-45) copied verbatim from the same file.
// See NOTES.md for every change.
//
// Upstream launch: grid = (rows + 3) / 4 = 2, block = dim3(128), no dynamic shared memory.
//
// lemma: shape input 6 33
// lemma: shape ret 6 33
// lemma: update ret input
// lemma: launch attn_softmax_inplace_ grid 2 block 128

// #include <math_constants.h> replaced by the one definition the kernel uses, verbatim from the CUDA toolkit
// math_constants.h (see NOTES.md):
#define CUDART_INF_F            __int_as_float(0x7f800000U)

__inline__ __device__ float WarpAllReduceMax(float val) {
    for (int mask = 1; mask < 32; mask *= 2) {
        val = max(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__inline__ __device__ float WarpAllReduceSum(float val) {
    for (int mask = 1; mask < 32; mask *= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}


__global__ void attn_softmax_inplace_(
    float *input
) {
    const long long rows = 6;
    const int cols = 33;
    int threadidx_x = threadIdx.x / 32;
    int threadidx_y = threadIdx.x % 32;
    long long row_offset = (long long)(blockIdx.x * 4 + threadidx_x);
    int cols_per_thread = (cols + 31) / 32;
    int cols_this_thread = cols_per_thread;

    int last_y = (cols / cols_per_thread);

    if (threadidx_y == last_y) {
        cols_this_thread = cols - cols_per_thread * last_y;
    }
    else if (threadidx_y > last_y) {
        cols_this_thread = 0;
    }

    float buf[32];

    int lane_id = threadidx_y;

    if (row_offset < rows) {
        float *row_input = input + row_offset * cols;
        float *row_output = row_input;

        #pragma unroll
        for (int i = 0; i < cols_this_thread; i++) {
            int idx = lane_id * cols_per_thread + i;
            buf[i] = static_cast<float>(row_input[idx]);
        }

        float thread_max = -1 * CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < cols_this_thread; i++) {
            thread_max = max(thread_max, buf[i]);
        }

        float warp_max = WarpAllReduceMax(thread_max);

        float thread_sum = 0.f;
        #pragma unroll
        for (int i = 0; i < cols_this_thread; i++) {
            buf[i] = __expf(buf[i] - warp_max);
            thread_sum += buf[i];
        }

        float warp_sum = WarpAllReduceSum(thread_sum);
        #pragma unroll
        for (int i = 0; i < cols_this_thread; i++) {
            row_output[lane_id * cols_per_thread + i] =
                static_cast<float>(__fdividef(buf[i], warp_sum));
        }
    }
}
