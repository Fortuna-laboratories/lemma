// llama.cpp ggml/src/ggml-cuda/quantize.cu @ 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12,
// lines 104-153 (template kernel quantize_q8_1), instantiated as upstream dispatches it for the
// src1 of GGML_OP_MUL_MAT on the mmvq path (ggml_cuda_mul_mat_vec_q, mmvq.cu 1673-1680), src1
// fp32, one token, ne10 = 512, on an NVIDIA Ampere GPU (sm_86: no PDL, __reduce_add_sync):
//   quantize_q8_1<src_t = float>
//   <<<num_blocks = (block_num_x = 2, ne1 = 1, ne2*ne3 = 1), block_size = (256, 1, 1), 0, stream>>>
//   (quantize_row_q8_1_cuda, quantize.cu lines 651-673).
// Helpers inlined from the same commit: common.cuh (WARP_SIZE 46, GGML_CUDA_FULL_THREAD_MASK 130,
// ggml_cuda_pdl_sync 146-150, ggml_cuda_pdl_lc 152-156, GGML_CUDA_RESTRICT 158-163,
// ggml_cuda_get_physical_warp_size 427-433, ggml_cuda_shfl_xor 458-461, warp_reduce_sum_impl 527-565,
// warp_reduce_sum(int) 567-574, warp_reduce_max(float) 629-636, fastdiv 1132-1139),
// quantize.cuh (CUDA_QUANTIZE_BLOCK_SIZE 8), convert.cuh (ggml_cuda_cast 40-43, same-type branch),
// ggml-common.h (ggml_half, ggml_half2, GGML_COMMON_AGGR_U/S, GGML_EXTENSION, QK8_1, block_q8_1),
// vendors/cuda.h (ggml_cuda_thread_mask_t).
//
// Buffers: x_ptr = src1, 512 floats (spec input x_ptr [1, 512]); vy_ptr = 16 block_q8_1 (36 bytes
// each: half2 ds = (d, d*sum), int8 qs[32]). The spec outputs ret0 = d, ret1 = s (= ds.y),
// ret2 = qs are the fields of vy_ptr; Lemma cannot state that layout (blocker, see NOTES.md).
//
// lemma: launch quantize_q8_1 grid 2 block 256

#include <cuda_fp16.h>
#include <cstdint>

// --- minimal declarations for CUDA builtins / vector types clang needs (not upstream code; blockers) ---
#define __host__ __attribute__((host))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
struct __half2 { half x, y; };
typedef __half2 half2;
__device__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z);
__device__ unsigned int __umulhi(unsigned int x, unsigned int y);
__device__ float __shfl_xor_sync(unsigned int mask, float var, int laneMask, int width);
__device__ int __reduce_add_sync(unsigned int mask, int value);
__device__ half2 make_half2(half x, half y);
// --- end of declarations ---

// vendors/cuda.h
typedef uint32_t ggml_cuda_thread_mask_t;

// ggml-common.h (GGML_COMMON_DECL_CUDA)
typedef half  ggml_half;
typedef half2 ggml_half2;

#define GGML_COMMON_AGGR_U
#define GGML_COMMON_AGGR_S data
#define GGML_EXTENSION __extension__

#define QK8_1 32
typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d; // delta
            ggml_half s; // d * sum(qs[i])
        } GGML_COMMON_AGGR_S;
        ggml_half2 ds;
    } GGML_COMMON_AGGR_U;
    int8_t qs[QK8_1]; // quants
} block_q8_1;

// common.cuh
#define WARP_SIZE 32

constexpr ggml_cuda_thread_mask_t GGML_CUDA_FULL_THREAD_MASK = (ggml_cuda_thread_mask_t)0xffffffffffffffffULL;

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {
}

static __device__ __forceinline__ void ggml_cuda_pdl_lc() {
}

// PDL and __restrict__ need to be mutually exclusive, see https://github.com/ggml-org/llama.cpp/pull/24030
# define GGML_CUDA_RESTRICT __restrict__

static constexpr __device__ int ggml_cuda_get_physical_warp_size() {
    return 32;
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

// If only_lane0_is_used is set to true, then the performance can be better but only lane 0 is guaranteed to have the correct result.
template<typename T, int width, bool only_lane0_is_used = false>
static __device__ __forceinline__ T warp_reduce_sum_impl(T x) {
    {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x += ggml_cuda_shfl_xor(x, offset, width);
        }
        return x;
    }
}

template<int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
    return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    // expects fastdiv_values to contain <mp, L, divisor> in <x, y, z>
    // fastdiv_values.z is unused and optimized away by the compiler.
    // Compute high 32 bits of n * mp
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    // add n, apply bit shift
    return (hi + n) >> fastdiv_values.y;
}

// convert.cuh
template<typename dst_t, typename src_t>
 __host__ __device__ inline dst_t ggml_cuda_cast(src_t x) {
    {
        return x;
    }
}

// quantize.cuh
#define CUDA_QUANTIZE_BLOCK_SIZE     256

// quantize.cu
__launch_bounds__(CUDA_QUANTIZE_BLOCK_SIZE, 1)
static __global__ void quantize_q8_1(
        const float * x_ptr, void * vy_ptr) {
    const int64_t ne00 = 512;
    const int64_t s01 = 512;
    const int64_t s02 = 512;
    const int64_t s03 = 512;
    const int64_t ne0 = 512;
    const uint32_t ne1 = 1;
    const uint3 ne2 = make_uint3(1, 0, 1);
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT x  = x_ptr;
    void        * GGML_CUDA_RESTRICT vy = vy_ptr;
    const int64_t i0 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i0 >= ne0) {
        return;
    }

    const int64_t i3 = fastdiv(blockIdx.z, ne2);
    const int64_t i2 = blockIdx.z - i3*ne2.z;
    const int64_t i1 = blockIdx.y;

    const int64_t & i00 = i0;
    const int64_t & i01 = i1;
    const int64_t & i02 = i2;
    const int64_t & i03 = i3;

    const int64_t i_cont = ((i3*ne2.z + i2) * ne1 + i1) * ne0 + i0;

    block_q8_1 * y = (block_q8_1 *) vy;

    const int64_t ib  = i_cont / QK8_1; // block index
    const int64_t iqs = i_cont % QK8_1; // quant index

    ggml_cuda_pdl_sync();
    const float xi = i0 < ne00 ? ggml_cuda_cast<float>(x[i03*s03 + i02*s02 + i01*s01 + i00]) : 0.0f;
    float amax = fabsf(xi);

    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}
