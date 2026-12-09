// SageAttention csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh @ eed55afe8c3213a2e32a7d6aec150fd79d6e49f5, lines 44-704
// (qk_int_sv_f8_attn_kernel), as launched by qk_int8_sv_f8_accum_f32_fuse_v_scale_attn
// (csrc/qattn/sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.cu), which sageattention/core.py
// sageattn_qk_int8_pv_fp8_cuda calls for pv_accum_dtype="fp32" with smooth_v=False. Instantiated for
//   CTA_Q = 128, CTA_K = 64, WARP_Q = 32, WARP_K = 64, head_dim = 64, DTypeQK = DataType::kInt8,
//   Q_GRAN = K_GRAN = QuantGranularity::kPerWarp (qk_quant_gran="per_warp"), DTypeSVAccum = float,
//   use_inst_buffer = false, DTypeOut = half, DenominatorAccumUnit = ComputeUnit::kCudaCore,
//   mask_mode = MaskMode::kNone (is_causal=False), return_lse = false, fuse_v_scale = true,
//   fuse_v_mean = false, use_pv_fp16_accu = false.
// Helpers inlined (instantiated) from the same commit: qattn/attn_utils.cuh (WARP_SIZE, S_FP8_OFFSET, div_ceil,
// MaskMode, DataType, QuantGranularity, ComputeUnit, get_warp_id, get_lane_id, get_warp_idx_q/k,
// load_global_to_share (with and without predicate), load_fp8_V_global_to_share, compute_int_qk,
// apply_out_of_bound_mask, update_mdo, RS_32_to_8, accumulate_d, normalize_d, compute_fp8_sv),
// permuted_smem.cuh (SwizzleMode, b128_t, smem_t), cp_async.cuh (commit_group, wait_group, load_128b,
// pred_load_128b), mma.cuh (MMAMode, ldmatrix_m8n8x4, mma_sync_m16n16k32_row_col_s8s8s32,
// mma_sync_m16n16k32_row_col_f8f8f32), math.cuh (log2e, ptx_exp2(float), ptx_rcp),
// numeric_conversion.cuh (floatx4_to_e4m3x4). See NOTES.md for every change.
//
// Upstream launch (sm89_qk_int8_sv_f8_accum_f32_fuse_v_scale_attn.cu lines 155-182) for query [1, 1, 256, 64],
// key [1, 1, 192, 64] (HND), value [1, 1, 64, 192] (fp8, transposed and permuted by per_channel_fp8):
//   grid = dim3(div_ceil(256, 128), 1, 1) = dim3(2, 1, 1), block = dim3(32, (128 / 32) * (64 / 64)) = dim3(32, 4),
//   dynamic shared memory smem_max = max(128 * 64 + 64 * 64 + 64 * 64, 128 * 64 * sizeof(half)) = 16384 bytes.
// The launch grammar has only one-dimensional grid/block and no dynamic-shared-memory field: the line below gives
// the same number of blocks (2) and threads per block (32 * 4 = 128); the 2-D block (threadIdx.x = lane,
// threadIdx.y = warp) and the 16384 bytes are recorded here only.
//
// lemma: launch qk_int_sv_f8_attn_kernel grid 2 block 128

#include <cuda_fp16.h>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit,
// libcu++ or libstdc++ headers. Each one is a blocker: a CUDA built-in or library facility that the Lemma
// prelude does not declare.
// ---------------------------------------------------------------------------------------------------
typedef __SIZE_TYPE__ size_t;
typedef signed char int8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
struct __attribute__((aligned(8))) float2 { float x, y; };
struct __attribute__((aligned(16))) uint4 { unsigned int x, y, z, w; };
struct __attribute__((aligned(4))) half2 { half x, y; };
__device__ half2 __float22half2_rn(const float2 a);
__device__ float __int2float_rz(int x);
__device__ float __shfl_xor_sync(unsigned mask, float var, int laneMask);
__device__ void __syncwarp();
__device__ size_t __cvta_generic_to_shared(const void* ptr);
__device__ float max(float a, float b);
__device__ unsigned int min(unsigned int a, unsigned int b);
namespace std {
template <class A, class B> struct is_same { static constexpr bool value = false; };
template <class A> struct is_same<A, A> { static constexpr bool value = true; };
}

// ---------------------------------------------------------------------------------------------------
// Upstream helpers, same commit, instantiated for the configuration above.
// ---------------------------------------------------------------------------------------------------

// ---- math.cuh lines 29-33, 43-47, 84-88
namespace math {

// log2(e)
constexpr float log2e = 1.44269504088896340736f;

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

}  // namespace math

// ---- cp_async.cuh lines 24-34, 46-61, 71-85, 98-139 (CP_ASYNC_ENABLED: CUDA >= 11, sm89)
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

// wait_group<0>
__device__ __forceinline__ void wait_group_0() {
  constexpr size_t n = 0;
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

// wait_group<1>
__device__ __forceinline__ void wait_group_1() {
  constexpr size_t n = 1;
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

// load_128b<PrefetchMode::kPrefetch, b128_t>
__device__ __forceinline__ void load_128b_kPrefetch(uint4* smem_ptr, const uint4* gmem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                 "l"(gmem_ptr), "n"(16), "r"(16));
  }
}

// pred_load_128b<PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill, b128_t>
__device__ __forceinline__ void pred_load_128b_kPrefetch_kNoFill(uint4* smem_ptr, const uint4* gmem_ptr, bool predicate) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  {
    {
      asm volatile(
          "{\n"
          " .reg .pred p;\n"
          " setp.ne.b32 p, %0, 0;\n"
          " @p cp.async.cg.shared.global.L2::128B [%1], [%2], %3;\n"
          "}\n" ::"r"((int)predicate),
          "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
    }
  }
}

}  // namespace cp_async

// ---- mma.cuh lines 26, 62-65, 93-103, 369-415, 629-655 (LDMATRIX_M8N8X4_ENABLED, MMA_S8S8S32_M16N8K32_ENABLED,
//      MMA_F8F8F32_M16N8K16_ENABLED: sm89, CUDA >= 12.4)
namespace mma {

enum class MMAMode {
  kInit = 0U,
  kInplaceUpdate = 1U,
};

// ldmatrix_m8n8x4<b128_t>
__device__ __forceinline__ void ldmatrix_m8n8x4(uint32_t* R, uint4* smem_ptr) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(R[0]), "=r"(R[1]), "=r"(R[2]), "=r"(R[3])
               : "r"(smem_int_ptr));
}

// mma_sync_m16n16k32_row_col_s8s8s32<MMAMode::kInplaceUpdate>
__device__ __forceinline__ void mma_sync_m16n16k32_row_col_s8s8s32_kInplaceUpdate(int32_t* C, uint32_t* A,
                                                                   uint32_t* B) {
  {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(C[0]), "r"(C[1]),
          "r"(C[2]), "r"(C[3]));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=r"(C[4]), "=r"(C[5]), "=r"(C[6]), "=r"(C[7])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "r"(C[4]), "r"(C[5]),
          "r"(C[6]), "r"(C[7]));
  }
}

// mma_sync_m16n16k32_row_col_s8s8s32<MMAMode::kInit>
__device__ __forceinline__ void mma_sync_m16n16k32_row_col_s8s8s32_kInit(int32_t* C, uint32_t* A,
                                                                   uint32_t* B) {
  {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=r"(C[0]), "=r"(C[1]), "=r"(C[2]), "=r"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(0), "r"(0),
          "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=r"(C[4]), "=r"(C[5]), "=r"(C[6]), "=r"(C[7])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "r"(0), "r"(0),
          "r"(0), "r"(0));
  }
}

// mma_sync_m16n16k32_row_col_f8f8f32<MMAMode::kInplaceUpdate> (the default template argument)
__device__ __forceinline__ void mma_sync_m16n16k32_row_col_f8f8f32(float* C, uint32_t* A,
                                                                   uint32_t* B) {
  {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=f"(C[0]), "=f"(C[1]), "=f"(C[2]), "=f"(C[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "f"(C[0]), "f"(C[1]),
          "f"(C[2]), "f"(C[3]));

    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,  %1,  %2,  %3},"
        "{%4,  %5,  %6,  %7},"
        "{%8,  %9},"
        "{%10, %11, %12, %13};\n"
        : "=f"(C[4]), "=f"(C[5]), "=f"(C[6]), "=f"(C[7])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[2]), "r"(B[3]), "f"(C[4]), "f"(C[5]),
          "f"(C[6]), "f"(C[7]));
  }
}

}  // namespace mma

// ---- numeric_conversion.cuh lines 46-61 (FP8_CAST_ENABLED: sm89, CUDA >= 12.4)
__device__ __forceinline__ void floatx4_to_e4m3x4(uint32_t *dest, float *source0, float *source1)
{
  asm volatile( \
      "{\n" \
      ".reg .b16 lo;\n" \
      ".reg .b16 hi;\n" \
      "cvt.rn.satfinite.e4m3x2.f32   lo, %2, %1;\n" \
      "cvt.rn.satfinite.e4m3x2.f32   hi, %4, %3;\n" \
      "mov.b32 %0, {lo, hi};\n" \
      "}" \
      : "=r"(dest[0]) : "f"(source0[0]), "f"(source0[1]), "f"(source1[0]), "f"(source1[1]));
}

// ---- permuted_smem.cuh lines 30-37, 52-195: smem_t<SwizzleMode::k64B, 4> and smem_t<SwizzleMode::k128B, 8>,
//      with the member templates the kernel uses instantiated (advance_offset_by_column<S> -> _S, ...)
enum class SwizzleMode {
  k32B, // for k32B mode, a line of shared memory must have 32B (16 half value)
  k64B, // for k64B mode, a line of shared memory must have 64B (32 half value)
  k128B, // 128B already spans all banks in shared memory. a line of shared memory can have multiple 128B.
};

// Use 128bit as the granularity to fetch/store data per thread to maximize memory bandwidth
using b128_t = uint4;

// smem_t<SwizzleMode::k64B, 4> (Q, K and V tiles: 64 int8 / fp8 per row)
struct smem_t_k64B_4 {
  // The base pointer.
  b128_t* base;
  // How many b128_t value a row contains
  // uint32_t stride;

  __device__ __forceinline__ smem_t_k64B_4() : base(nullptr) {}
  // smem_t(T* base) with T = int8_t
  __device__ __forceinline__ smem_t_k64B_4(int8_t* base) : base((b128_t*)base) {
  }

  static __device__ __forceinline__ uint32_t get_permuted_offset(const uint32_t &i, const uint32_t &j) {
    constexpr uint32_t stride = 4;
    {
      return i * stride + (j ^ ((i / 2) % 4));
    }
  }

  // advance_offset_by_column<4>(offset)
  static __device__ __forceinline__ uint32_t advance_offset_by_column_4(const uint32_t &offset) {
    constexpr uint32_t step_size = 4;
    {
      return offset + step_size;
    }
  }

  // advance_offset_by_column<2>(offset, step_idx)
  // ! use with care
  static __device__ __forceinline__ uint32_t advance_offset_by_column_2(const uint32_t &offset, const uint32_t &step_idx) {
    {
      {
        return (offset ^ 0x2) + (step_idx % 2 == 1) * 4;
      }
    }
  }

  // advance_offset_by_row<8>
  static __device__ __forceinline__ uint32_t advance_offset_by_row_8(const uint32_t &offset) {
    constexpr uint32_t stride = 4;
    constexpr uint32_t step_size = 8;
    {
      {
        // step_size % 8 == 0
        return offset + step_size * stride;
      }
    }
  }

  // advance_offset_by_row<16>
  static __device__ __forceinline__ uint32_t advance_offset_by_row_16(const uint32_t &offset) {
    constexpr uint32_t stride = 4;
    constexpr uint32_t step_size = 16;
    {
      {
        // step_size % 8 == 0
        return offset + step_size * stride;
      }
    }
  }

  __device__ __forceinline__ void ldmatrix_m8n8x4(const uint32_t &offset, uint32_t* R) const {
    b128_t* smem_ptr = base + offset;
    mma::ldmatrix_m8n8x4(R, smem_ptr);
  }

  // load_128b_async<cp_async::SharedMemFillMode::kNoFill, int8_t>
  __device__ __forceinline__ void load_128b_async(const uint32_t &offset, const int8_t* gptr, bool predicate) const {
    b128_t* smem_ptr = base + offset;
    cp_async::pred_load_128b_kPrefetch_kNoFill(
        smem_ptr, reinterpret_cast<const b128_t*>(gptr), predicate);
  }

  // load_128b_async<int8_t>
  __device__ __forceinline__ void load_128b_async(const uint32_t &offset, const int8_t* gptr) const {
    b128_t* smem_ptr = base + offset;
    cp_async::load_128b_kPrefetch(smem_ptr, reinterpret_cast<const b128_t*>(gptr));
  }
};

// smem_t<SwizzleMode::k128B, 8> (O tile: 64 half per row)
struct smem_t_k128B_8 {
  // The base pointer.
  b128_t* base;
  // How many b128_t value a row contains
  // uint32_t stride;

  __device__ __forceinline__ smem_t_k128B_8() : base(nullptr) {}
  // smem_t(T* base) with T = int8_t
  __device__ __forceinline__ smem_t_k128B_8(int8_t* base) : base((b128_t*)base) {
  }

  static __device__ __forceinline__ uint32_t get_permuted_offset(const uint32_t &i, const uint32_t &j) {
    constexpr uint32_t stride = 8;
    {
      return i * stride + (j ^ (i % 8));
    }
  }

  // advance_offset_by_column<8>(offset)
  static __device__ __forceinline__ uint32_t advance_offset_by_column_8(const uint32_t &offset) {
    constexpr uint32_t step_size = 8;
    {
      return offset + step_size;
    }
  }

  // advance_offset_by_row<4>
  static __device__ __forceinline__ uint32_t advance_offset_by_row_4(const uint32_t &offset) {
    constexpr uint32_t stride = 8;
    constexpr uint32_t step_size = 4;
    {
      {
        return (offset ^ 0x4) + step_size * stride;
      }
    }
  }

  // store_128b<half>
  __device__ __forceinline__ void store_128b(const uint32_t &offset, half* gptr) const {
    *reinterpret_cast<b128_t*>(gptr) = *(base + offset);
  }
};

// ---- qattn/attn_utils.cuh lines 28-81
#define WARP_SIZE 32

#define S_FP8_OFFSET 8.807f
#define S_FP8_OFFSET_EXP 6680.8477f
#define S_FP8_OFFSET_EXP_INV 0.0022326917f

#define div_ceil(M, N) (((M) + (N)-1) / (N))

enum class MaskMode {
    kNone = 0,
    kCausal = 1,
};

enum class DataType {
    kHalf,
    kInt8,
    kInt4,
    kE4M3,
    kE5M2,
};

enum class QuantGranularity {
    kPerTensor = 0,
    kPerBlock = 1,
    kPerWarp = 2,
    kPerThread = 3,
};

enum class ComputeUnit {
  kTensorCore,
  kCudaCore,
};

__device__ __forceinline__ uint32_t get_warp_id()
{
  return threadIdx.y;
}

__device__ __forceinline__ uint32_t get_lane_id()
{
  return threadIdx.x;
}

// get_warp_idx_q<num_warps_q = 4, num_warps_k = 1>
__device__ __forceinline__ uint32_t get_warp_idx_q()
{
  constexpr uint32_t num_warps_k = 1;
  return get_warp_id() / num_warps_k;
}

// get_warp_idx_k<num_warps_q = 4, num_warps_k = 1>
__device__ __forceinline__ uint32_t get_warp_idx_k()
{
  constexpr uint32_t num_warps_k = 1;
  return get_warp_id() % num_warps_k;
}

// ---- attn_utils.cuh lines 83-110: load_global_to_share<4, 8, 1, 2, SwizzleMode::k64B, 4, 64, int8_t> (K, no predicate)
__device__ __forceinline__ void load_global_to_share_K(int8_t **lane_ptr, uint32_t &smem_offset,
                                                    const uint32_t &gmem_stride,
                                                    const smem_t_k64B_4 &smem)
{
  typedef int8_t T;
  constexpr uint32_t global_to_shared_line_lanes = 4;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_per_iter = 8;
  constexpr uint32_t smem_iters_row = 1;
  constexpr uint32_t smem_iters_col = 2;
  constexpr uint32_t stride = 4;
  constexpr uint32_t CTA = 64;

  constexpr uint32_t pack_size = std::is_same<T, half>::value ? 8 : 16;

#pragma unroll
  for (uint32_t i = 0; i < smem_iters_col; i++)
  {
#pragma unroll
    for (uint32_t j = 0; j < smem_iters_row; j++)
    {
      smem.load_128b_async(smem_offset, *lane_ptr);
      *lane_ptr += (global_to_shared_line_lanes * pack_size);
      smem_offset = smem.advance_offset_by_column_4(smem_offset);
    }

    smem_offset = smem.advance_offset_by_row_8(smem_offset - (smem_iters_row * global_to_shared_line_lanes));
    *lane_ptr += ((global_to_shared_copy_lines_per_warp_per_iter * gmem_stride) - (smem_iters_row * global_to_shared_line_lanes * pack_size));
  }
  smem_offset -= (smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter * stride);
  *lane_ptr += (CTA - smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter) * gmem_stride;
}

// ---- attn_utils.cuh lines 112-141: load_global_to_share<4, 8, 1, 4, SwizzleMode::k64B, 4, 128, int8_t> (Q, with predicate)
__device__ __forceinline__ void load_global_to_share_Q(int8_t **lane_ptr, uint32_t &smem_offset,
                                                    const uint32_t &gmem_stride,
                                                    const smem_t_k64B_4 &smem, uint32_t base_idx, uint32_t max_len)
{
  typedef int8_t T;
  constexpr uint32_t global_to_shared_line_lanes = 4;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_per_iter = 8;
  constexpr uint32_t smem_iters_row = 1;
  constexpr uint32_t smem_iters_col = 4;
  constexpr uint32_t stride = 4;
  constexpr uint32_t CTA = 128;

  constexpr uint32_t pack_size = std::is_same<T, half>::value ? 8 : 16;

#pragma unroll
  for (uint32_t i = 0; i < smem_iters_col; i++)
  {
#pragma unroll
    for (uint32_t j = 0; j < smem_iters_row; j++)
    {
      smem.load_128b_async(smem_offset, *lane_ptr, base_idx < max_len);
      *lane_ptr += (global_to_shared_line_lanes * pack_size);
      smem_offset = smem.advance_offset_by_column_4(smem_offset);
    }

    smem_offset = smem.advance_offset_by_row_8(smem_offset - (smem_iters_row * global_to_shared_line_lanes));
    *lane_ptr += ((global_to_shared_copy_lines_per_warp_per_iter * gmem_stride) - (smem_iters_row * global_to_shared_line_lanes * pack_size));
    base_idx += global_to_shared_copy_lines_per_warp_per_iter;
  }
  smem_offset -= (smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter * stride);
  *lane_ptr += (CTA - smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter) * gmem_stride;
}

// ---- attn_utils.cuh lines 112-141: load_global_to_share<4, 8, 1, 2, SwizzleMode::k64B, 4, 64, int8_t> (K, with predicate)
__device__ __forceinline__ void load_global_to_share_K(int8_t **lane_ptr, uint32_t &smem_offset,
                                                    const uint32_t &gmem_stride,
                                                    const smem_t_k64B_4 &smem, uint32_t base_idx, uint32_t max_len)
{
  typedef int8_t T;
  constexpr uint32_t global_to_shared_line_lanes = 4;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_per_iter = 8;
  constexpr uint32_t smem_iters_row = 1;
  constexpr uint32_t smem_iters_col = 2;
  constexpr uint32_t stride = 4;
  constexpr uint32_t CTA = 64;

  constexpr uint32_t pack_size = std::is_same<T, half>::value ? 8 : 16;

#pragma unroll
  for (uint32_t i = 0; i < smem_iters_col; i++)
  {
#pragma unroll
    for (uint32_t j = 0; j < smem_iters_row; j++)
    {
      smem.load_128b_async(smem_offset, *lane_ptr, base_idx < max_len);
      *lane_ptr += (global_to_shared_line_lanes * pack_size);
      smem_offset = smem.advance_offset_by_column_4(smem_offset);
    }

    smem_offset = smem.advance_offset_by_row_8(smem_offset - (smem_iters_row * global_to_shared_line_lanes));
    *lane_ptr += ((global_to_shared_copy_lines_per_warp_per_iter * gmem_stride) - (smem_iters_row * global_to_shared_line_lanes * pack_size));
    base_idx += global_to_shared_copy_lines_per_warp_per_iter;
  }
  smem_offset -= (smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter * stride);
  *lane_ptr += (CTA - smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter) * gmem_stride;
}

// ---- attn_utils.cuh lines 143-170: load_fp8_V_global_to_share<4, 8, 1, 2, SwizzleMode::k64B, 4, 64>
__device__ __forceinline__ void load_fp8_V_global_to_share(int8_t **lane_ptr, uint32_t &smem_offset,
                                                    const uint32_t &gmem_stride,
                                                    const smem_t_k64B_4 &smem)
{
  constexpr uint32_t global_to_shared_line_lanes = 4;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_per_iter = 8;
  constexpr uint32_t smem_iters_row = 1;
  constexpr uint32_t smem_iters_col = 2;
  constexpr uint32_t stride = 4;
  constexpr uint32_t CTA = 64;

  constexpr uint32_t pack_size_fp8 = 16;

#pragma unroll
  for (uint32_t i = 0; i < smem_iters_col; i++)
  {
#pragma unroll
    for (uint32_t j = 0; j < smem_iters_row; j++)
    {
      smem.load_128b_async(smem_offset, *lane_ptr);
      *lane_ptr += (global_to_shared_line_lanes * pack_size_fp8);
      smem_offset = smem.advance_offset_by_column_4(smem_offset);
    }

    smem_offset = smem.advance_offset_by_row_8(smem_offset - (smem_iters_row * global_to_shared_line_lanes));
    *lane_ptr += ((global_to_shared_copy_lines_per_warp_per_iter * gmem_stride) - (smem_iters_row * global_to_shared_line_lanes * pack_size_fp8));
  }
  smem_offset -= (smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter * stride);
  // for QK: *lane_ptr += (CTA - smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter) * gmem_stride;
  *lane_ptr += CTA; // ! prevent underflow
  *lane_ptr -= (smem_iters_col * global_to_shared_copy_lines_per_warp_per_iter) * gmem_stride;
}

// ---- attn_utils.cuh lines 172-259: compute_int_qk<4, 1, 2, 4, 2, SwizzleMode::k64B, 4, DataType::kInt8>
__device__ __forceinline__ void compute_int_qk(const smem_t_k64B_4 &smem_Q, const smem_t_k64B_4 &smem_K, int32_t RS[][4][8], uint32_t &offset_Q, uint32_t &offset_K)
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_k = 4;
  constexpr uint32_t num_tiles_qk_inner = 2;
  constexpr uint32_t stride = 4;

  uint32_t RQ[num_tiles_q][4];
  uint32_t RK[4];

  // the first iteration, mma mode is kInit
#pragma unroll
  for (uint32_t iter = 0; iter < 1; iter++)
  {
    // load RQ
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
      smem_Q.ldmatrix_m8n8x4(offset_Q, RQ[fq]);
      offset_Q = smem_Q.advance_offset_by_row_16(offset_Q);
    }
    // ! using permutation invariance
    offset_Q = smem_Q.advance_offset_by_column_2(offset_Q - (num_tiles_q * 16 * stride), iter);

#pragma unroll
    for (uint32_t fk = 0; fk < num_tiles_k; fk++)
    {
      // load RK
      smem_K.ldmatrix_m8n8x4(offset_K, RK);
      offset_K = smem_K.advance_offset_by_row_16(offset_K);

      // mma
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
      {
        {
          mma::mma_sync_m16n16k32_row_col_s8s8s32_kInit(RS[fq][fk], RQ[fq], RK);
        }
      }
    }
    offset_K = smem_K.advance_offset_by_column_2(offset_K - (num_tiles_k * 16 * stride), iter);
  }

  // following iteration, mma mode is kInplace
#pragma unroll
  for (uint32_t iter = 1; iter < num_tiles_qk_inner; iter++)
  {
    // load RQ
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
      smem_Q.ldmatrix_m8n8x4(offset_Q, RQ[fq]);
      offset_Q = smem_Q.advance_offset_by_row_16(offset_Q);
    }
    offset_Q = smem_Q.advance_offset_by_column_2(offset_Q - (num_tiles_q * 16 * stride), iter);

#pragma unroll
    for (uint32_t fk = 0; fk < num_tiles_k; fk++)
    {
      // load RK
      smem_K.ldmatrix_m8n8x4(offset_K, RK);
      offset_K = smem_K.advance_offset_by_row_16(offset_K);

      // mma
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
      {
        {
          mma::mma_sync_m16n16k32_row_col_s8s8s32_kInplaceUpdate(RS[fq][fk], RQ[fq], RK);
        }
      }
    }
    offset_K = smem_K.advance_offset_by_column_2(offset_K - (num_tiles_k * 16 * stride), iter);
  }

  offset_Q -= (2 * num_tiles_qk_inner);
  offset_K -= (2 * num_tiles_qk_inner);
}

// ---- attn_utils.cuh lines 325-351: apply_out_of_bound_mask<2, 4, float>
__device__ __forceinline__ void apply_out_of_bound_mask(const uint32_t &K_idx_lane_base, float RS[][4][8], const uint32_t &kv_len)
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_k = 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fk = 0; fk < num_tiles_k; fk++)
    {
#pragma unroll
      for (uint32_t k = 0; k < 8; k++)
      {
        const uint32_t kv_idx = K_idx_lane_base + fk * 16 + 8 * (k / 4) + k % 2;
        const bool out_of_boundary = (kv_idx >= kv_len);

        {
          RS[fq][fk][k] = (out_of_boundary ? -5000000.0f : RS[fq][fk][k]);
        }
      }
    }
  }
}

// ---- attn_utils.cuh lines 353-458: update_mdo<2, 4, 4, use_half_o_scale = false, exp_offset = true, fuse_scale = false, float>
__device__ __forceinline__ void update_mdo(float RS[][4][8], float RO[][4][8], float m[][2], float d[][2], const float &sm_scale)
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_k = 4;
  constexpr uint32_t num_tiles_v = 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t k = 0; k < 2; k++)
    {
      // assign the smallest value possible
      float m_prev = m[fq][k];
      float m_temp = -5000000.0f;
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
        float m_local = max(max(RS[fq][fk][k * 2 + 0], RS[fq][fk][k * 2 + 1]),
                                max(RS[fq][fk][k * 2 + 4], RS[fq][fk][k * 2 + 5]));
        m_temp = max(m_temp, m_local);
      }

      {
        {
          m_temp = fmaf(m_temp, sm_scale, -S_FP8_OFFSET);
        }
      }

      // exchange element with the 4 threads in the row
      m_temp = max(m_temp, __shfl_xor_sync(0xffffffff, m_temp, 0x1)); // 0 exchange with 1, 2 exchange with 3
      m_temp = max(m_temp, __shfl_xor_sync(0xffffffff, m_temp, 0x2)); // 0 exchange with 2, 1 exchange with 3

      m[fq][k] = max(m[fq][k], m_temp);

      float o_scale = math::ptx_exp2(m_prev - m[fq][k]);

      // update denominator
      d[fq][k] *= o_scale;

      half2 o_scale2;

      // update RO
#pragma unroll
      for (uint32_t fv = 0; fv < num_tiles_v; fv++)
      {
        {
          RO[fq][fv][k * 2 + 0] *= o_scale;
          RO[fq][fv][k * 2 + 1] *= o_scale;
          RO[fq][fv][k * 2 + 4] *= o_scale;
          RO[fq][fv][k * 2 + 5] *= o_scale;
        }
      }

      // raise RS to exponent
      float negative_m = -m[fq][k];
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
        {
          RS[fq][fk][k * 2 + 0] = math::ptx_exp2(fmaf(RS[fq][fk][k * 2 + 0], sm_scale, negative_m));
          RS[fq][fk][k * 2 + 1] = math::ptx_exp2(fmaf(RS[fq][fk][k * 2 + 1], sm_scale, negative_m));
          RS[fq][fk][k * 2 + 4] = math::ptx_exp2(fmaf(RS[fq][fk][k * 2 + 4], sm_scale, negative_m));
          RS[fq][fk][k * 2 + 5] = math::ptx_exp2(fmaf(RS[fq][fk][k * 2 + 5], sm_scale, negative_m));
        }
      }
    }
  }
}

// ---- attn_utils.cuh lines 478-493: RS_32_to_8<2, 4>
__device__ __forceinline__ void RS_32_to_8(float RS[][4][8], uint32_t RS_8[][4 / 2][4])
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_k = 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fk = 0; fk < num_tiles_k / 2; fk++)
    {
      floatx4_to_e4m3x4(RS_8[fq][fk], RS[fq][fk * 2 + 0], RS[fq][fk * 2 + 0] + 4);
      floatx4_to_e4m3x4(RS_8[fq][fk] + 1, RS[fq][fk * 2 + 0] + 2, RS[fq][fk * 2 + 0] + 6);
      floatx4_to_e4m3x4(RS_8[fq][fk] + 2, RS[fq][fk * 2 + 1], RS[fq][fk * 2 + 1] + 4);
      floatx4_to_e4m3x4(RS_8[fq][fk] + 3, RS[fq][fk * 2 + 1] + 2, RS[fq][fk * 2 + 1] + 6);
    }
  }
}

// ---- attn_utils.cuh lines 529-556: accumulate_d<2, 4, ComputeUnit::kCudaCore, float>
__device__ __forceinline__ void accumulate_d(float RS[][4][8], float d[][2])
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_k = 4;
  // for compute unit cuda core, RS is float
  // for compute unit tensor core, RS is packed half

#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fk = 0; fk < num_tiles_k; fk++)
    {
      {
        // partial accumulate with cuda core
        d[fq][0] += RS[fq][fk][0] + RS[fq][fk][1] + RS[fq][fk][4] + RS[fq][fk][5];
        d[fq][1] += RS[fq][fk][2] + RS[fq][fk][3] + RS[fq][fk][6] + RS[fq][fk][7];
      }
    }
  }
}

// ---- attn_utils.cuh lines 721-775: normalize_d<2, 4, ComputeUnit::kCudaCore, float, float>
__device__ __forceinline__ void normalize_d(float RO[][4][8], float m[][2], float d[][2])
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_v = 4;
  {
    // accumulate_d performs partial accumulation with cuda core
    // aggregate d
#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
#pragma unroll
      for (uint32_t k = 0; k < 2; k++)
      {
        d[fq][k] += __shfl_xor_sync(0xffffffff, d[fq][k], 0x1); // sum 0 and 1, 2 and 3
        d[fq][k] += __shfl_xor_sync(0xffffffff, d[fq][k], 0x2); // sum 0 and 2, 1 and 3
      }
    }
  }

  // divide O by d
  float d_rcp[num_tiles_q][2];
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t k = 0; k < 2; k++)
    {
      // TODO: check m to prevent nan
      d_rcp[fq][k] = math::ptx_rcp(d[fq][k]);
    }
  }

#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
#pragma unroll
      for (uint32_t k = 0; k < 8; k++)
      {
        {
          RO[fq][fv][k] *= d_rcp[fq][(k % 4) / 2];
        }
      }
    }
  }
}

// ---- attn_utils.cuh lines 777-811: compute_fp8_sv<4, 1, 2, 4, 4, SwizzleMode::k64B, 4, float>
__device__ __forceinline__ void compute_fp8_sv(const smem_t_k64B_4 &smem_V, uint32_t RS_f8[][4 / 2][4], float RO[][4][8], float d[][2])
{
  constexpr uint32_t num_tiles_q = 2;
  constexpr uint32_t num_tiles_k = 4;
  constexpr uint32_t num_tiles_v = 4;
  uint32_t smem_V_row_base = get_lane_id() % 8 + (get_lane_id() / 16) * 8;
  // uint32_t smem_V_col_base = get_warp_idx_k<num_warps_q, num_warps_k>() * ((16 * num_tiles_k) / 16) + (get_lane_id() / 8) % 2;
  uint32_t smem_V_col_base = (get_lane_id() / 8) % 2;
#pragma unroll
  for (uint32_t fk = 0; fk < num_tiles_k / 2; fk++)
  {
    uint32_t offset_V = smem_V.get_permuted_offset(smem_V_row_base, smem_V_col_base + fk * 2);
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
      // load RV
      uint32_t RV[4];
      // uint32_t offset_V = (smem_V).get_permuted_offset(smem_V_row_base + fv * 16, smem_V_col_base + fk * 2);
      smem_V.ldmatrix_m8n8x4(offset_V, RV);
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
      {
        {
          mma::mma_sync_m16n16k32_row_col_f8f8f32(RO[fq][fv], RS_f8[fq][fk], RV);
        }
      }
      offset_V = smem_V.advance_offset_by_row_16(offset_V);
    }
  }
}

// ---- qk_int_sv_f8_cuda_sm89.cuh lines 30-42
#define PACK_SIZE_QK 16 // as if it is int8
#define PACK_SIZE_V 16  // fp8
#define PACK_SIZE_O 8   // fp16

// treat as if int8 tensor core
#define MMA_QK_M 16
#define MMA_QK_N 16
#define MMA_QK_K 32

// fp8 tensor core
#define MMA_SV_M 16
#define MMA_SV_N 16
#define MMA_SV_K 32

// ---- qk_int_sv_f8_cuda_sm89.cuh lines 44-704: the kernel, instantiated as above
__global__ void qk_int_sv_f8_attn_kernel(int8_t *__restrict__ query, int8_t *__restrict__ key, int8_t *__restrict__ value, half *__restrict__ ret,
                      float *__restrict__ query_scale, float *__restrict__ key_scale, float *__restrict__ value_scale)
{
  // ---- lemma flattening: template arguments of the chosen instantiation (rule 1) ----
  constexpr uint32_t CTA_Q = 128;
  constexpr uint32_t CTA_K = 64;
  constexpr uint32_t WARP_Q = 32;
  constexpr uint32_t WARP_K = 64;
  constexpr uint32_t head_dim = 64;
  constexpr DataType DTypeQK = DataType::kInt8;
  constexpr QuantGranularity K_GRAN = QuantGranularity::kPerWarp;
  typedef float DTypeSVAccum;
  typedef half DTypeOut;
  constexpr MaskMode mask_mode = MaskMode::kNone;
  // ---- lemma flattening: scalar runtime parameters, values for the chosen shapes (rule 3) ----
  const uint32_t qo_len = 256;
  const uint32_t kv_len = 192;
  const uint32_t num_kv_groups = 1;
  const uint32_t stride_bz_q = 16384;
  const uint32_t stride_seq_q = 64;
  const uint32_t stride_h_q = 16384;
  const uint32_t stride_bz_k = 12288;
  const uint32_t stride_seq_k = 64;
  const uint32_t stride_h_k = 12288;
  const uint32_t stride_bz_v = 12288;
  const uint32_t stride_h_v = 12288;
  const uint32_t stride_d_v = 192;
  const uint32_t stride_bz_o = 16384;
  const uint32_t stride_seq_o = 64;
  const uint32_t stride_h_o = 16384;
  float sm_scale = 0.125f;

  // compile time check

  constexpr uint32_t num_warps_q = CTA_Q / WARP_Q;
  constexpr uint32_t num_warps_k = CTA_K / WARP_K;
  constexpr uint32_t num_warps = num_warps_q * num_warps_k;
  constexpr uint32_t num_tiles_q = WARP_Q / MMA_QK_M;
  constexpr uint32_t num_tiles_k = WARP_K / MMA_QK_N;
  constexpr uint32_t num_tiles_qk_inner = (DTypeQK == DataType::kInt8) ? (head_dim / MMA_QK_K) : (head_dim / 2 / MMA_QK_K);
  constexpr uint32_t num_tiles_v = head_dim / MMA_SV_N;

  constexpr uint32_t QK_SMEM_STRIDE = (DTypeQK == DataType::kInt8) ? (head_dim) : (head_dim / 2);
  constexpr uint32_t O_SMEM_STRIDE = head_dim;
  //                       for fp16: head_dim
  constexpr uint32_t V_SMEM_STRIDE = CTA_K;

  extern __shared__ int8_t smem[];

  const uint32_t lane_id = get_lane_id();
  const uint32_t warp_id = get_warp_id();

  // maximize L2 hit rate
  const uint32_t batch_id = blockIdx.z;
  const uint32_t bx = blockIdx.x;
  const uint32_t num_qo_heads = gridDim.y;
  const uint32_t head_id = blockIdx.y;

  // transfer to base 2 instead of base e with better numerical efficiency
  sm_scale *= math::log2e;

  // RS holds the fragment of S
  int32_t RS[num_tiles_q][num_tiles_k][8];
  DTypeSVAccum RO[num_tiles_q][num_tiles_v][8];
  float m[num_tiles_q][2]; // max
  float d[num_tiles_q][2]; // denominator

  uint32_t q_scale_idx, k_scale_idx;

  {
    const uint32_t num_warp_block_q = gridDim.x * num_warps_q;
    q_scale_idx = batch_id * num_qo_heads * num_warp_block_q + head_id * num_warp_block_q + bx * num_warps_q + get_warp_idx_q();
  }

  {
    const uint32_t num_warp_block_k = div_ceil(kv_len, CTA_K) * (CTA_K / WARP_K);
    k_scale_idx = batch_id * (num_qo_heads / num_kv_groups) * num_warp_block_k + (head_id / num_kv_groups) * num_warp_block_k + get_warp_idx_k();
  }

  constexpr uint32_t k_scale_advance_offset = (K_GRAN == QuantGranularity::kPerBlock) ? 1 : (K_GRAN == QuantGranularity::kPerWarp) ? (CTA_K / WARP_K) : (CTA_K / WARP_K) * 4;

  // initialize o, m, d
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
      {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++)
        {        
          RO[fq][fv][k] = 0.0f;
        }
      }
    }
  }
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t k = 0; k < 2; k++)
    {
      m[fq][k] = -5000000.0f;
      d[fq][k] = 1.0f;
    }
  }

  constexpr uint32_t K_smem_idx_offset = CTA_Q;
  constexpr uint32_t V_smem_idx_offset = CTA_Q + CTA_K;

  constexpr SwizzleMode swizzle_mode_QK = (QK_SMEM_STRIDE == 32) ? SwizzleMode::k32B : (QK_SMEM_STRIDE == 64) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t_k64B_4 smem_Q(smem);
  smem_t_k64B_4 smem_K(smem + K_smem_idx_offset * QK_SMEM_STRIDE);
  //                                             for fp16: 32
  constexpr SwizzleMode swizzle_mode_V = (V_SMEM_STRIDE == 64) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t_k64B_4 smem_V(smem + V_smem_idx_offset * QK_SMEM_STRIDE);
  constexpr SwizzleMode swizzle_mode_O = (O_SMEM_STRIDE == 32) ? SwizzleMode::k64B : SwizzleMode::k128B;
  smem_t_k128B_8 smem_O(smem);

  constexpr uint32_t global_to_shared_line_lanes_QK = (QK_SMEM_STRIDE == 32) ? 2 : (QK_SMEM_STRIDE == 64) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_QK = (QK_SMEM_STRIDE == 32) ? 16 : (QK_SMEM_STRIDE == 64) ? 8 : 4;
  //                                                         for fp16: 32
  constexpr uint32_t global_to_shared_line_lanes_V = (V_SMEM_STRIDE == 64) ? 4 : 8;
  //                                                                  for fp16: 32
  constexpr uint32_t global_to_shared_copy_lines_per_warp_V = (V_SMEM_STRIDE == 64) ? 8 : 4;
  constexpr uint32_t global_to_shared_line_lanes_O = (O_SMEM_STRIDE == 32) ? 4 : 8;
  constexpr uint32_t global_to_shared_copy_lines_per_warp_O = (O_SMEM_STRIDE == 32) ? 8 : 4;

  constexpr uint32_t QK_smem_iters_row = QK_SMEM_STRIDE / (global_to_shared_line_lanes_QK * PACK_SIZE_QK);
  constexpr uint32_t Q_smem_iters_col = CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t K_smem_iters_col = CTA_K / (num_warps * global_to_shared_copy_lines_per_warp_QK);
  constexpr uint32_t V_smem_iters_row = V_SMEM_STRIDE / (global_to_shared_line_lanes_V * PACK_SIZE_V);
  //                          for fp16: CTA_K
  constexpr uint32_t V_smem_iters_col = head_dim / (num_warps * global_to_shared_copy_lines_per_warp_V);
  constexpr uint32_t O_smem_iters_row = O_SMEM_STRIDE / (global_to_shared_line_lanes_O * PACK_SIZE_O);
  constexpr uint32_t O_smem_iters_col = CTA_Q / (num_warps * global_to_shared_copy_lines_per_warp_O);

  int8_t *Q_lane_base_ptr = query + batch_id * stride_bz_q + head_id * stride_h_q + (bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) * stride_seq_q + (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  int8_t *K_lane_base_ptr = key + batch_id * stride_bz_k + (head_id / num_kv_groups) * stride_h_k + (CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK) * stride_seq_k + (lane_id % global_to_shared_line_lanes_QK) * PACK_SIZE_QK;
  //                                                                for fp16: CTA_K / num_warps * warp_id * stride_seq_v + lane_id / global_to_shared_line_lanes_V * stride_seq_v
  int8_t *V_lane_base_ptr = value + batch_id * stride_bz_v + (head_id / num_kv_groups) * stride_h_v + head_dim / num_warps * warp_id * stride_d_v + lane_id / global_to_shared_line_lanes_V * stride_d_v + (lane_id % global_to_shared_line_lanes_V) * PACK_SIZE_V;
  uint32_t Q_smem_offset_load = smem_Q.get_permuted_offset(warp_id * global_to_shared_copy_lines_per_warp_QK * Q_smem_iters_col + lane_id / global_to_shared_line_lanes_QK, lane_id % global_to_shared_line_lanes_QK);
  uint32_t K_smem_offset_load = smem_K.get_permuted_offset(warp_id * global_to_shared_copy_lines_per_warp_QK * K_smem_iters_col + lane_id / global_to_shared_line_lanes_QK, lane_id % global_to_shared_line_lanes_QK);
  uint32_t V_smem_offset_load = smem_V.get_permuted_offset(warp_id * global_to_shared_copy_lines_per_warp_V * V_smem_iters_col + lane_id / global_to_shared_line_lanes_V, lane_id % global_to_shared_line_lanes_V);

  uint32_t Q_smem_offset_mma = smem_Q.get_permuted_offset(get_warp_idx_q() * WARP_Q + lane_id % 16, lane_id / 16);
  uint32_t K_smem_offset_mma = smem_K.get_permuted_offset(get_warp_idx_k() * WARP_K + lane_id % 8 + (lane_id / 16) * 8, (lane_id / 8) % 2);
  // for fp 16:
  // uint32_t V_smem_offset_mma = smem_V.get_permuted_offset(get_warp_idx_k<num_warps_q, num_warps_k>() * WARP_K + lane_id % 16, lane_id / 16);
  uint32_t V_smem_offset_mma = smem_V.get_permuted_offset(lane_id % 8 + (lane_id / 16) * 8, get_warp_idx_k() * WARP_K / PACK_SIZE_V + (lane_id / 8) % 2);

  // for causal masking
  uint32_t Q_idx_lane_base = bx * CTA_Q + get_warp_idx_q() * WARP_Q + lane_id / 4;
  uint32_t K_idx_lane_base = get_warp_idx_k() * WARP_K + 2 * (lane_id % 4);

  // for loading
  uint32_t Q_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;
  uint32_t K_load_idx_lane_base = CTA_K / num_warps * warp_id + lane_id / global_to_shared_line_lanes_QK;

  const uint32_t num_iterations = div_ceil(
      mask_mode == MaskMode::kCausal
          ? min(kv_len, (bx + 1) * CTA_Q)
          : kv_len,
      CTA_K);

  // load Q with predicate
  load_global_to_share_Q(
    &Q_lane_base_ptr, Q_smem_offset_load, stride_seq_q, smem_Q, Q_load_idx_lane_base, qo_len);
  cp_async::commit_group();
  cp_async::wait_group_0();
  __syncthreads();

  // for num_tiles_qk_inner = 1, we load all Qs in register
  uint32_t RQ[num_tiles_q][4];

  // load K with predicate
  load_global_to_share_K(
    &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K, K_load_idx_lane_base, kv_len);
  cp_async::commit_group();

  float q_scale = query_scale[q_scale_idx];

  float original_sm_scale = sm_scale;
  float dequant_scale = q_scale * key_scale[k_scale_idx + 0 * k_scale_advance_offset];

  sm_scale = original_sm_scale * dequant_scale;

  // load V
  // ! we assume that V is padded. If not, there might be illegal memory access or nan issue.
  // for fp16: 
  // load_global_to_share                stride_seq_v
  load_fp8_V_global_to_share(
    &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
  cp_async::commit_group();

  K_load_idx_lane_base += CTA_K;

#pragma unroll
  for (uint32_t iter = 1; iter < num_iterations - 1; iter++)
  {
    // ensure K is ready
    cp_async::wait_group_1();
    __syncthreads();

    // compute QK^T
    {
      compute_int_qk(
        smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }
    float RS_f32[num_tiles_q][num_tiles_k][8];

#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++)
        {
          RS_f32[fq][fk][k] = __int2float_rz(RS[fq][fk][k]);
        }
      }
    }

    K_idx_lane_base += CTA_K;

    {
      update_mdo(RS_f32, RO, m, d, sm_scale);
    }

    {
      accumulate_d(RS_f32, d);
    }

    uint32_t RS_f8[num_tiles_q][num_tiles_k / 2][4];
    RS_32_to_8(RS_f32, RS_f8);

    __syncthreads();

    // load K without predicate
    load_global_to_share_K(
      &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K);
    cp_async::commit_group();

    dequant_scale = q_scale * key_scale[k_scale_idx + iter * k_scale_advance_offset];
    sm_scale = original_sm_scale * dequant_scale;
    
    // ensure V is ready
    cp_async::wait_group_1();
    __syncthreads();

    // for fp16:
    // compute_fp16_sv_permuted<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V, 4>(
    //   smem_V, RS_f16, RO, d, V_smem_offset_mma);
    {
      compute_fp8_sv(
        smem_V, RS_f8, RO, d);
    }
    __syncthreads();
    // load V
    // for fp16: 
    // load_global_to_share                stride_seq_v
    load_fp8_V_global_to_share(
      &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
    cp_async::commit_group();
  
    K_load_idx_lane_base += CTA_K;
  }

  // second last iter, apply causal mask
  if (num_iterations > 1)
  {
    // ensure K is ready
    cp_async::wait_group_1();
    __syncthreads();

    // compute QK^T
    {
      compute_int_qk(
        smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    float RS_f32[num_tiles_q][num_tiles_k][8];

#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++)
        {
          RS_f32[fq][fk][k] = __int2float_rz(RS[fq][fk][k]) * dequant_scale;
        }
      }
    }

    // apply_out_of_bound_mask<num_tiles_q, num_tiles_k>(K_idx_lane_base, RS_f32, kv_len);
    K_idx_lane_base += CTA_K;

    {
      update_mdo(RS_f32, RO, m, d, original_sm_scale);
    }

    {
      accumulate_d(RS_f32, d);
    }

    uint32_t RS_f8[num_tiles_q][num_tiles_k / 2][4];
    RS_32_to_8(RS_f32, RS_f8);

    __syncthreads();

    // load K with predicate
    load_global_to_share_K(
      &K_lane_base_ptr, K_smem_offset_load, stride_seq_k, smem_K, K_load_idx_lane_base, kv_len);
    cp_async::commit_group();

    dequant_scale = q_scale * key_scale[k_scale_idx + (num_iterations - 1) * k_scale_advance_offset];
    sm_scale = original_sm_scale * dequant_scale;

    // ensure V is ready
    cp_async::wait_group_1();
    __syncthreads();

    // for fp16:
    // compute_fp16_sv_permuted<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V, 4>(
    //   smem_V, RS_f16, RO, d, V_smem_offset_mma);
    {
      compute_fp8_sv(
        smem_V, RS_f8, RO, d);
    }

    __syncthreads();
    // load V
    // for fp16: 
    // load_global_to_share                stride_seq_v
    load_fp8_V_global_to_share(
      &V_lane_base_ptr, V_smem_offset_load, stride_d_v, smem_V);
    cp_async::commit_group();
    K_load_idx_lane_base += CTA_K;
  }

  // last iter, apply causal mask and out of bound mask
  {
    // ensure K is ready
    cp_async::wait_group_1();
    __syncthreads();

    // compute QK^T
    {
      compute_int_qk(
        smem_Q, smem_K, RS, Q_smem_offset_mma, K_smem_offset_mma);
    }

    float RS_f32[num_tiles_q][num_tiles_k][8];

#pragma unroll
    for (uint32_t fq = 0; fq < num_tiles_q; fq++)
    {
#pragma unroll
      for (uint32_t fk = 0; fk < num_tiles_k; fk++)
      {
#pragma unroll
        for (uint32_t k = 0; k < 8; k++)
        {
          RS_f32[fq][fk][k] = __int2float_rz(RS[fq][fk][k]) * dequant_scale;
        }
      }
    }

    apply_out_of_bound_mask(K_idx_lane_base, RS_f32, kv_len);
    K_idx_lane_base += CTA_K;

    {
      update_mdo(RS_f32, RO, m, d, original_sm_scale);
    }

    {
      accumulate_d(RS_f32, d);
    }

    uint32_t RS_f8[num_tiles_q][num_tiles_k / 2][4];
    RS_32_to_8(RS_f32, RS_f8);

    // ensure V is ready
    cp_async::wait_group_0();
    __syncthreads();

    // for fp16:
    // compute_fp16_sv_permuted<num_warps_q, num_warps_k, num_tiles_q, num_tiles_k, num_tiles_v, swizzle_mode_V, V_SMEM_STRIDE / PACK_SIZE_V, 4>(
    //   smem_V, RS_f16, RO, d, V_smem_offset_mma);
    {
      compute_fp8_sv(
        smem_V, RS_f8, RO, d);
    }

    __syncthreads();

  }

  // TODO: thread block sync mdo state for num_warps_k > 0. Then only one thread block needs to do the final saving.

  normalize_d(RO, m, d);

  // ! here we just implement the case for fp32 acumulation
  {
    float v_scale[4];
    float *V_scale_base_ptr = value_scale + batch_id * (num_qo_heads / num_kv_groups) * head_dim + (head_id / num_kv_groups) * head_dim + (lane_id % 4 ) * 2;
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
      ((float2*)v_scale)[0] = *((float2*)(V_scale_base_ptr + fv * 16));
      ((float2*)v_scale)[1] = *((float2*)(V_scale_base_ptr + fv * 16 + 8));
#pragma unroll
      for (uint32_t fq = 0; fq < num_tiles_q; fq++)
      {
        RO[fq][fv][0] *= v_scale[0];
        RO[fq][fv][1] *= v_scale[1];
        RO[fq][fv][2] *= v_scale[0];
        RO[fq][fv][3] *= v_scale[1];
        RO[fq][fv][4] *= v_scale[2];
        RO[fq][fv][5] *= v_scale[3];
        RO[fq][fv][6] *= v_scale[2];
        RO[fq][fv][7] *= v_scale[3];
      }
    }
  }

  // save the result to shared memory
  uint32_t smem_O_row_base = get_warp_idx_q() * WARP_Q + lane_id / 4;
#pragma unroll
  for (uint32_t fq = 0; fq < num_tiles_q; fq++)
  {
#pragma unroll
    for (uint32_t fv = 0; fv < num_tiles_v; fv++)
    {
      uint32_t offset_O = smem_O.get_permuted_offset(smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O));

      {
        // convert RO to half
        uint32_t RO_f16[4];
#pragma unroll
        for (uint32_t k = 0; k < 4; k++)
        {
          {
            ((half2*)RO_f16)[k] = __float22half2_rn(((float2*)RO[fq][fv])[k]);
          }
        }

        ((uint32_t*)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[0];
        ((uint32_t*)(smem_O.base + offset_O + 8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] = RO_f16[1];

        offset_O = smem_O.get_permuted_offset(smem_O_row_base + fq * MMA_QK_M, fv * (MMA_SV_N / PACK_SIZE_O) + 1);
        ((uint32_t*)(smem_O.base + offset_O))[lane_id % 4] = RO_f16[2];
        ((uint32_t*)(smem_O.base + offset_O + 8 * (O_SMEM_STRIDE / PACK_SIZE_O)))[lane_id % 4] = RO_f16[3];
      }
    }
  }

  // ! do we need to sync here?
  __syncwarp();

  // shared memory to global memory
  DTypeOut *O_lane_ptr = ret + batch_id * stride_bz_o + head_id * stride_h_o + (bx * CTA_Q + WARP_Q * get_warp_idx_q() + lane_id / global_to_shared_line_lanes_O) * stride_seq_o + lane_id % global_to_shared_line_lanes_O * PACK_SIZE_O;
  uint32_t offset_O = smem_O.get_permuted_offset(get_warp_idx_q() * WARP_Q + lane_id / global_to_shared_line_lanes_O, lane_id % global_to_shared_line_lanes_O);
  uint32_t O_load_idx_lane_base = bx * CTA_Q + CTA_Q / num_warps * warp_id + lane_id / global_to_shared_line_lanes_O;

#pragma unroll
  for (uint32_t i = 0; i < O_smem_iters_col; i++)
  {
#pragma unroll
    for (uint32_t j = 0; j < O_smem_iters_row; j++)
    {
      if (O_load_idx_lane_base < qo_len)
      {
        smem_O.store_128b(offset_O, O_lane_ptr);
      }
      O_lane_ptr += (global_to_shared_line_lanes_O * PACK_SIZE_O);
      offset_O = smem_O.advance_offset_by_column_8(offset_O);
    }

    offset_O = smem_O.advance_offset_by_row_4(offset_O - (O_smem_iters_row * global_to_shared_line_lanes_O));
    O_lane_ptr += ((global_to_shared_copy_lines_per_warp_O * stride_seq_o) - (O_smem_iters_row * global_to_shared_line_lanes_O * PACK_SIZE_O));
    O_load_idx_lane_base += global_to_shared_copy_lines_per_warp_O;
  }
}
