// llama.cpp ggml/src/ggml-cuda/mmvq.cu @ 279ba5e94eafd82b0ef120dcfae8ba09af4ddc12,
// lines 722-993 (template kernel mul_mat_vec_q), instantiated as upstream dispatches it for
// GGML_OP_MUL_MAT with src0 = Q4_K, src1 one fp32 column (ne11 = 1), no fusion, no ids, on an
// NVIDIA Ampere GPU (sm_86: table MMVQ_PARAMETERS_GENERIC, __dp4a available, no PDL):
//   mul_mat_vec_q<type = GGML_TYPE_Q4_K, ncols_dst = 1, has_fusion = false, small_k = false,
//                 halve_iters = false>
//   <<<block_nums = (nrows_x = 2, 1, 1), block_dims = (warp_size = 32, nwarps = 4, 1), 0, stream>>>
//   (ggml_cuda_mul_mat_vec_q -> mul_mat_vec_q_switch_type -> mul_mat_vec_q_switch_ncols_dst<Q4_K>
//    case 1 -> launch(false_type, false_type) -> calc_launch_params / mul_mat_vec_q_switch_fusion,
//    mmvq.cu lines 1578-1709, 1235-1424, 1157-1199).
// The activation column was quantized to q8_1 by a previous launch (quantize_q8_1, quantize.cu);
// its output is the vy of this kernel. See NOTES.md for every change and the buffer layout.
// Helpers inlined from the same commit: vecdotq.cuh (vec_dot_q4_K_q8_1 lines 973-1021,
// vec_dot_q4_K_q8_1_impl_vmmq 508-531, VDR_Q4_K_Q8_1_MMVQ 505), common.cuh (ggml_cuda_dp4a 840-879,
// warp_reduce_sum(float) 576-579, warp_reduce_sum_impl 527-565, ggml_cuda_shfl_xor 458-461,
// ggml_cuda_pdl_sync 146-150, GGML_CUDA_RESTRICT 159-163, fastdiv/fastmodulo 1132-1144,
// ggml_cuda_mm_fusion_args_device 1583-1595, GGML_CUDA_FULL_THREAD_MASK 130, WARP_SIZE 46),
// ggml-common.h (QK_K, QR4_K, QI4_K, QK8_1, QR8_1, QI8_1, K_SCALE_SIZE, block_q4_K, block_q8_1),
// ggml.h (GGML_UNUSED_VARS for __CUDACC__, enum ggml_glu_op), mmvq.cu (vec_dot_q_cuda_t, enum
// mmvq_parameter_table_id).
//
// Buffers: vx_ptr = 16 block_q4_K (2 rows x 8 super-blocks, 144 bytes each: half2 dm, 12 bytes
// scales, 128 bytes qs); vy_ptr = 64 block_q8_1 (2048 columns / 32, 36 bytes each: half2 ds, 32
// int8 qs); ret = dst, 2 floats. Spec inputs x_dm, x_scales, x_qs are the fields of vx_ptr and
// y_d, y_qs those of vy_ptr (y_d = ds.x; ds.y is not read by this kernel).
// The launch grammar is 1-D: the upstream block (32, 4, 1) is written as block 128 (blocker).
//
// lemma: shape ret 2
// lemma: launch mul_mat_vec_q grid 2 block 128

#include <cuda_fp16.h>
#include <cstdint>

// --- minimal declarations for CUDA builtins / vector types clang needs (not upstream code; blockers) ---
#define __host__ __attribute__((host))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
struct __half2 { half x, y; };
typedef __half2 half2;
struct float2 { float x, y; };
__device__ uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z);
__device__ unsigned int __umulhi(unsigned int x, unsigned int y);
__device__ int __dp4a(int srcA, int srcB, int c);
__device__ float __shfl_xor_sync(unsigned long long mask, float var, int laneMask, int width);
__device__ float __low2float(const half2 a);
__device__ float2 __half22float2(const half2 a);
// --- end of declarations ---

// ggml.h
enum ggml_glu_op {
    GGML_GLU_OP_REGLU,
    GGML_GLU_OP_GEGLU,
    GGML_GLU_OP_SWIGLU,
    GGML_GLU_OP_SWIGLU_OAI,
    GGML_GLU_OP_GEGLU_ERF,
    GGML_GLU_OP_GEGLU_QUICK,
    GGML_GLU_OP_SWIGLU_CLAMP,

    GGML_GLU_OP_COUNT,
};

template<typename... Args>
__host__ __device__ constexpr inline void ggml_unused_vars_impl(Args&&...) noexcept {}
#define GGML_UNUSED_VARS(...) ggml_unused_vars_impl(__VA_ARGS__)

// ggml-common.h (GGML_COMMON_DECL_CUDA)
typedef half  ggml_half;
typedef half2 ggml_half2;

#define GGML_COMMON_AGGR_U
#define GGML_COMMON_AGGR_S data
#define GGML_EXTENSION __extension__

#define QK_K 256
#define K_SCALE_SIZE 12

#define QR8_1 1
#define QI8_1 (QK8_1 / (4 * QR8_1))
#define QI4_K (QK_K / (4*QR4_K))
#define QR4_K 2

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

typedef struct {
    GGML_EXTENSION union {
        struct {
            ggml_half d;    // super-block scale for quantized scales
            ggml_half dmin; // super-block scale for quantized mins
        } GGML_COMMON_AGGR_S;
        ggml_half2 dm;
    } GGML_COMMON_AGGR_U;
    uint8_t scales[K_SCALE_SIZE]; // scales and mins, quantized with 6 bits
    uint8_t qs[QK_K/2];           // 4--bit quants
} block_q4_K;

// common.cuh
#define WARP_SIZE 32
typedef uint32_t ggml_cuda_thread_mask_t;
constexpr ggml_cuda_thread_mask_t GGML_CUDA_FULL_THREAD_MASK = (ggml_cuda_thread_mask_t)0xffffffffffffffffULL;

static __device__ __forceinline__ void ggml_cuda_pdl_sync() {
}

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
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return warp_reduce_sum_impl<float, width, only_lane0_is_used>(x);
}

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
    return __dp4a(a, b, c);
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    // expects fastdiv_values to contain <mp, L, divisor> in <x, y, z>
    // fastdiv_values.z is unused and optimized away by the compiler.
    // Compute high 32 bits of n * mp
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    // add n, apply bit shift
    return (hi + n) >> fastdiv_values.y;
}

static __device__ __forceinline__ uint32_t fastmodulo(uint32_t n, const uint3 fastdiv_values) {
    // expects  fastdiv_values to contain <mp, L, divisor> in <x, y, z> (see init_fastdiv_values)
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z;
}

struct ggml_cuda_mm_fusion_args_device {
    const void * x_bias = nullptr;
    const void * gate = nullptr;
    const void * gate_bias = nullptr;
    const void * x_scale = nullptr;
    const void * gate_scale = nullptr;
    ggml_glu_op glu_op;
    float glu_limit = 0.0f;
    const void * shared_up = nullptr;
    const void * shared_gate = nullptr;
    float * shared_dst = nullptr;
    uint32_t shared_stride_col_dst = 0;
};

// vecdotq.cuh
#define VDR_Q4_K_Q8_1_MMVQ 2

// contiguous v/x values
static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int * __restrict__ v, const int * __restrict__ u, const uint8_t * __restrict__ sc,
    const uint8_t * __restrict__ m, const half2 & dm4, const float * __restrict__ d8) {

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4*i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4*i)) & 0x0F0F0F0F;

        const int dot1 = ggml_cuda_dp4a(v1i, u[2*i+1], ggml_cuda_dp4a(v0i, u[2*i+0], 0)); // SIMD dot product
        const int dot2 = ggml_cuda_dp4a(0x01010101, u[2*i+1], ggml_cuda_dp4a(0x01010101, u[2*i+0], 0)); // sum of u

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);  // multiply constant part of q4_K with sum of q8_1 values
    }

    const float2 dm4f = __half22float2(dm4);

    return dm4f.x*sumf_d - dm4f.y*sumf_m;
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q4_K * bq4_K = (const block_q4_K *) vbq + kbx;

    int    v[2];
    int    u[2*QR4_K];
    float d8[QR4_K];

    // iqs is in 0,2..30. bq8_offset = iqs/4 -> bq8_offset = 0, 2, 4, 6
    const int bq8_offset = QR4_K * ((iqs/2) / (QI8_1/2));

    // iqs = 0....3 -> bq8_offset = 0, want q4_offset = 0, 4, 8, 12
    // iqs = 4....7 -> bq8_offset = 2, want q4_offset = 32, 36, 40, 44
    // iqs = 8...11 -> bq8_offset = 4, want q4_offset = 64, 68, 72, 76
    // iqs = 12..15 -> bq8_offset = 6, want q4_offset = 96, 100, 104, 108

    const int * q4 = (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs/2)%4));
    v[0] = q4[0];
    v[1] = q4[4];

    // branchless so nvcc can hoist this out of the ncols_dst loop
    const uint16_t * scales = (const uint16_t *)bq4_K->scales;
    const int j  = bq8_offset/2;
    const int jm = j & 1;

    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];

    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);

    uint16_t aux[2];
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t * sc = (const uint8_t *)aux;
    const uint8_t * m  = sc + 2;

    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1 * bq8i = bq8_1 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);

        const int * q8 = (const int *)bq8i->qs + ((iqs/2)%4);
        u[2*i+0] = q8[0];
        u[2*i+1] = q8[4];
    }

    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

// mmvq.cu
typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

__launch_bounds__(4*32, 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, float * ret) {
    const int32_t * ids_ptr = nullptr;
    const ggml_cuda_mm_fusion_args_device fusion{};
    const uint32_t ncols_x = 2048;
    const uint3 nchannels_y = make_uint3(0, 0, 0);
    const uint32_t stride_row_x = 8;
    const uint32_t stride_col_y = 64;
    uint32_t stride_col_dst = 2;
    const uint3 channel_ratio = make_uint3(1, 0, 1);
    const uint32_t stride_channel_x = 16;
    const uint32_t stride_channel_y = 64;
    const uint32_t stride_channel_dst = 2;
    const uint3 sample_ratio = make_uint3(1, 0, 1);
    const uint32_t stride_sample_x = 16;
    const uint32_t stride_sample_y = 64;
    const uint32_t stride_sample_dst = 2;
    const uint32_t ids_stride = 0;

    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = ret;

    constexpr int qk  = QK_K;
    constexpr int qi  = QI4_K;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    constexpr mmvq_parameter_table_id table_id = MMVQ_PARAMETERS_GENERIC;
    constexpr int nwarps = 4;
    constexpr int rows_per_cuda_block = 1;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = vec_dot_q4_K_q8_1;

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = false && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    sample_dst = blockIdx.z;
    if (1 == 1 && ids) {
        const int32_t id = shared_expert ? 0 : ids[channel_dst];
        if (id < 0) {
            // a negative id skips the expert, its rows of the result are zero
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = id;
        channel_y = fastmodulo(channel_dst, nchannels_y);
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;


    [[maybe_unused]] float x_biases[1]    = { 0.0f };
    [[maybe_unused]] float gate_biases[1] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;

    // partial sum for each thread
    float tmp[1][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[1][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#pragma unroll
        for (int j = 0; j < 1; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][1][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(false && (nwarps-1 > 0)) ? nwarps-1 : 1][1][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < 1; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < 1; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}
