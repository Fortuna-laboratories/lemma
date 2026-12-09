// DeepGEMM @ 09e7d8e7edfb12b84042526bff814844b2c1dbbf (MIT)
//   deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh, lines 26-448
//     (dispatch_num_former_iters, sm90_fp8_gemm_1d2d_impl)
//   as JIT-instantiated and launched by csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp lines 29-135
//   (SM90FP8Gemm1D2DRuntime / sm90_fp8_gemm_1d2d), reached from csrc/apis/gemm.hpp fp8_fp4_gemm_nt
//   (arch_major == 9, fp32 scales, gran_n = 128 -> 1D2D kernel).
// Instantiation (the configuration csrc/jit_kernels/heuristics/sm90.hpp picks for M = 64, N = 32,
// K = 256 on an H100 SXM with 132 SMs, compiled_dims = "nk", bf16 output, no C):
//   sm90_fp8_gemm_1d2d_impl<kMajorSFB = cute::UMMA::Major::K,
//                           SHAPE_M = 0, SHAPE_N = 32, SHAPE_K = 256, kNumGroups = 1,
//                           BLOCK_M = 64, BLOCK_N = 16, BLOCK_K = 128,
//                           kSwizzleAMode = 128, kSwizzleBMode = 128, kSwizzleDMode = 32,
//                           kNumStages = 16, kNumTMAThreads = 128, kNumMathThreads = 128,
//                           kNumTMAMulticast = 1, kIsTMAMulticastOnA = false,
//                           kNumSMs = 132, kGemmType = GemmType::Normal, cd_dtype_t = cutlass::bfloat16_t>
// The template arguments are written as constexpr locals of the same names at the top of each body
// that used them (so every use stays verbatim); see NOTES.md for every change made while flattening.
//
// Buffers: the kernel takes A, B, D and SFA as TMA descriptors (cute::TmaDescriptor), built on the host
// by make_tma_a_desc / make_tma_b_desc / make_tma_cd_desc / make_tma_sf_desc; only SFB is a raw pointer.
// The descriptor parameters are renamed after the spec buffers they describe (tensor_map_a -> a,
// tensor_map_b -> b, tensor_map_d -> ret, tensor_map_sfa -> sfa). grouped_layout is nullptr for
// GemmType::Normal (no spec buffer).
//
// lemma: shape a 64 256
// lemma: shape sfa 2 64
// lemma: shape b 32 256
// lemma: shape sfb 1 2
// lemma: shape ret 64 32
// lemma: launch sm90_fp8_gemm_1d2d_impl grid 132 block 256
//
// Upstream launch (sm90_fp8_gemm_1d2d.hpp lines 117-125, heuristics/sm90.hpp): grid dim3(132, 1, 1)
// (num_sms: persistent kernel), block dim3(256, 1, 1) (128 TMA threads + 128 math threads),
// cluster dim3(1, 1, 1), dynamic shared memory 170248 bytes
// (= 2048 D + 16 stages * (8192 A + 2048 B + 256 SFA) + 8 SFB + 256 barrier reserve).
// The lemma launch line has no field for the dynamic shared memory size or the cluster shape.

#include <cstdint>
#include <cstddef>
#include <utility>
#include <cuda_bf16.h>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA
// toolkit, CUTLASS or CuTe headers. Each one is a blocker: a library call or a CUDA built-in that
// Lemma's prelude does not declare.
// ---------------------------------------------------------------------------------------------------
#define __host__ __attribute__((host))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __grid_constant__ __attribute__((grid_constant))
#define __align__(n) __attribute__((aligned(n)))
// cutlass/detail/helper_macros.hpp (NVCC branch)
#define CUTLASS_HOST_DEVICE __forceinline__ __device__ __host__
#define CUTLASS_DEVICE __forceinline__ __device__
#define CUTLASS_GLOBAL __global__

// CUDA built-ins / headers (cuda_fp8.h, vector_types.h, cuda_bf16.h, sm_32_intrinsics, device runtime)
struct __nv_fp8_e4m3 { unsigned char __x; };
struct __align__(8) float2 { float x, y; };
struct __align__(4) __nv_bfloat162 { __nv_bfloat16 x, y; };
typedef __nv_bfloat162 nv_bfloat162;
__device__ __nv_bfloat162 __float22bfloat162_rn(const float2 a);
__device__ unsigned int __shfl_sync(unsigned int mask, unsigned int var, int srcLane, int width = 32);
__device__ void __syncwarp(unsigned int mask = 0xffffffff);
__device__ size_t __cvta_generic_to_shared(const void* ptr);
__device__ unsigned int min(unsigned int a, unsigned int b);
__device__ void cudaGridDependencySynchronize();

namespace cutlass {
struct bfloat16_t { uint16_t storage; };
namespace arch {
// cutlass/arch/barrier.h
struct ClusterTransactionBarrier {
    uint64_t barrier_;
    __device__ void init(uint32_t arrive_count) const;
    __device__ void wait(uint32_t phase) const;
    __device__ void arrive() const;
    __device__ void arrive(uint32_t cta_id, uint32_t pred = true) const;
    __device__ void arrive_and_expect_tx(uint32_t transaction_bytes) const;
};
__device__ void fence_barrier_init();
struct NamedBarrier {
    __device__ static void sync(uint32_t num_threads, uint32_t barrier_id);
};
// cutlass/arch/reg_reconfig.h
template <uint32_t RegCount> __device__ void warpgroup_reg_alloc();
template <uint32_t RegCount> __device__ void warpgroup_reg_dealloc();
}  // namespace arch
}  // namespace cutlass

namespace cute {
// cute/arch/copy_sm90_desc.hpp: TmaDescriptor = CUtensorMap (128 bytes, 64-byte aligned)
struct __align__(64) TmaDescriptor { uint64_t opaque[16]; };
// cute/numeric/integral_constant.hpp
template <int v> struct Int { static constexpr int value = v; };
template <size_t... Is> struct index_sequence {};
template <size_t N> struct make_index_sequence;
template <> struct make_index_sequence<8> : index_sequence<0, 1, 2, 3, 4, 5, 6, 7> {};
// cute/arch/mma_sm100_desc.hpp
namespace UMMA { enum class Major : uint8_t { K = 0, MN = 1 }; }
// cute/arch/mma_sm90_desc.hpp
union GmmaDescriptor {
    __device__ GmmaDescriptor() noexcept : desc_(0) {}
    uint64_t desc_;
    uint32_t reg32_[2];
    uint16_t reg16_[4];
    struct {
        uint16_t start_address_ : 14, : 2;
        uint16_t leading_byte_offset_ : 14, : 2;
        uint16_t stride_byte_offset_ : 14, : 2;
        uint8_t : 1, base_offset_ : 3, : 4;
        uint8_t : 6, layout_type_ : 2;
    } bitfield;
    __device__ operator uint64_t() const noexcept { return desc_; }
};
namespace SM90 { namespace GMMA {
enum class ScaleOut { Zero = 0, One = 1 };
// cute/arch/mma_sm90_gmma.hpp: wraps `wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3` (inline PTX)
struct MMA_64x16x32_F32E4M3E4M3_SS_TN {
    __device__ static void fma(uint64_t const& desc_a, uint64_t const& desc_b,
                               float& d00, float& d01, float& d02, float& d03,
                               float& d04, float& d05, float& d06, float& d07,
                               ScaleOut const scale_D = ScaleOut::One);
};
}}  // namespace SM90::GMMA
// cute/arch/copy_sm90_tma.hpp, copy_sm100_tma.hpp
namespace TMA {
enum class CacheHintSm90 : uint64_t { EVICT_NORMAL = 0x1000000000000000 };
enum class CacheHintSm100 : uint64_t { EVICT_NORMAL = 0x1000000000000000 };
}
struct SM90_TMA_LOAD_2D {
    __device__ static void copy(void const* desc_ptr, uint64_t* mbar_ptr, uint64_t cache_hint,
                                void* smem_ptr, int32_t const& crd0, int32_t const& crd1);
};
struct SM90_TMA_LOAD_MULTICAST_2D {
    __device__ static void copy(void const* desc_ptr, uint64_t* mbar_ptr, uint16_t multicast_mask,
                                uint64_t cache_hint, void* smem_ptr, int32_t const& crd0, int32_t const& crd1);
};
struct SM100_TMA_2SM_LOAD_2D {
    __device__ static void copy(void const* desc_ptr, uint64_t* mbar_ptr, uint64_t cache_hint,
                                void* smem_ptr, int32_t const& crd0, int32_t const& crd1);
};
struct SM90_TMA_STORE_2D {
    __device__ static void copy(void const* desc_ptr, void const* smem_ptr, int32_t const& crd0, int32_t const& crd1);
};
__device__ void prefetch_tma_descriptor(TmaDescriptor const* desc_ptr);
template <int Count> __device__ void tma_store_wait();
__device__ void tma_store_fence();
__device__ void tma_store_arrive();
// cute/arch/cluster_sm90.hpp
__device__ bool elect_one_sync();
__device__ uint32_t block_rank_in_cluster();
__device__ void cluster_arrive_relaxed();
__device__ void cluster_wait();
}  // namespace cute

// ---------------------------------------------------------------------------------------------------
// DeepGEMM device helpers, same commit, bodies verbatim (instantiated)
// ---------------------------------------------------------------------------------------------------

// --- deep_gemm/include/deep_gemm/common/types.cuh lines 13-37
namespace deep_gemm {

enum class GemmType {
    Normal                              = 0,
    MGroupedContiguous                  = 1,
    MGroupedMasked                      = 2,
    KGroupedContiguous                  = 3,
    Batched                             = 4,
    MGroupedContiguousWithPsumLayout    = 5,
    KGroupedContiguousWithPsumLayout    = 6,
};

constexpr CUTLASS_HOST_DEVICE bool is_k_grouped_contiguous(const GemmType& gemm_type) {
    switch (gemm_type) {
        case GemmType::KGroupedContiguous:                  return true;
        case GemmType::KGroupedContiguousWithPsumLayout:    return true;
        default: return false;
    }
}

} // namespace deep_gemm

// --- deep_gemm/include/deep_gemm/common/math.cuh lines 20-43 (T = uint32_t, kDoCeilAlignment = true)
namespace deep_gemm::math {

CUTLASS_HOST_DEVICE uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

CUTLASS_HOST_DEVICE constexpr uint32_t constexpr_ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

CUTLASS_HOST_DEVICE uint32_t align(uint32_t a, uint32_t b) {
    constexpr bool kDoCeilAlignment = true;
    return (kDoCeilAlignment ? ceil_div(a, b) : (a / b)) * b;
}

CUTLASS_HOST_DEVICE constexpr uint32_t constexpr_align(uint32_t a, uint32_t b) {
    return constexpr_ceil_div(a, b) * b;
}

CUTLASS_HOST_DEVICE constexpr uint32_t constexpr_gcd(uint32_t a, uint32_t b) {
    return b == 0 ? a : constexpr_gcd(b, a % b);
}

} // namespace deep_gemm::math

// --- deep_gemm/include/deep_gemm/common/utils.cuh lines 11-22 (FuncT is a closure type: it cannot be
//     named, so the class template is kept and deduced as upstream does)
namespace deep_gemm::utils {

template <typename FuncT>
struct PatternVisitor {
    FuncT func;

    CUTLASS_HOST_DEVICE
    explicit PatternVisitor(FuncT&& func): func(std::forward<FuncT>(func)) {}

    CUTLASS_HOST_DEVICE
    auto operator [](const uint32_t& i) const {
        return func(i);
    }
};

} // namespace deep_gemm::utils

// --- deep_gemm/include/deep_gemm/ptx/utils.cuh lines 17-21, ptx/wgmma.cuh lines 7-23,
//     ptx/ld_st.cuh lines 45-54 (dtype_t = nv_bfloat162), 149-157
namespace deep_gemm::ptx {

CUTLASS_DEVICE uint32_t get_lane_idx() {
    uint32_t lane_id;
    asm ("mov.u32 %0, %%laneid;" : "=r"(lane_id));
    return lane_id;
}

CUTLASS_DEVICE void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

CUTLASS_DEVICE void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

CUTLASS_DEVICE void warpgroup_fence_operand(float& reg) {
    asm volatile("" : "+f"(reg) :: "memory");
}

// N = 0
CUTLASS_DEVICE void warpgroup_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(0) : "memory");
}

// dtype_t = nv_bfloat162
struct SM90_U32x2_STSM_N {
    CUTLASS_DEVICE static void
    copy(nv_bfloat162 src_0, nv_bfloat162 src_1, void* smem_dst) {
        const uint32_t src[2] = {*reinterpret_cast<uint32_t*>(&src_0), *reinterpret_cast<uint32_t*>(&src_1)};
        asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n"
                     :: "l"(__cvta_generic_to_shared(smem_dst)), "r"(src[0]), "r"(src[1]));
    }
};

CUTLASS_DEVICE float ld_shared(const float* ptr) {
    float ret;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(ret) : "l"(__cvta_generic_to_shared(ptr)));
    return ret;
}

CUTLASS_DEVICE void st_shared(const float* ptr, float val) {
    asm volatile("st.shared.f32 [%0], %1;" :: "l"(__cvta_generic_to_shared(ptr)), "f"(val));
}

} // namespace deep_gemm::ptx

// --- deep_gemm/include/deep_gemm/comm/barrier.cuh lines 25-30
namespace deep_gemm::comm {

CUTLASS_DEVICE void cluster_sync_with_relaxed_arrive() {
    // Perform cluster_sync with `barrier.cluster.arrive.relaxed`
    // This is slightly faster than `cute::cluster_sync` but has weaker memory ordering guarantee
    cute::cluster_arrive_relaxed();
    cute::cluster_wait();
}

} // namespace deep_gemm::comm

// --- deep_gemm/include/deep_gemm/mma/sm90.cuh lines 14-31 (FP8MMA<16, MMA_64x16x32_F32E4M3E4M3_SS_TN>,
//     the type FP8MMASelector<16>::type names), lines 195-209 (make_smem_desc<__nv_fp8_e4m3*>)
namespace deep_gemm::mma::sm90 {

struct FP8MMA {
    using MMA = cute::SM90::GMMA::MMA_64x16x32_F32E4M3E4M3_SS_TN;

    // Idx... = 0, 1, ..., 7
    CUTLASS_DEVICE static void call_fma_impl(uint64_t const& desc_a, uint64_t const& desc_b, float* d, bool scale_d, cute::index_sequence<0, 1, 2, 3, 4, 5, 6, 7>) {
        using namespace cute::SM90::GMMA;
        MMA::fma(desc_a, desc_b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], (scale_d ? ScaleOut::One : ScaleOut::Zero));
    }

    CUTLASS_DEVICE static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b, float* d, bool scale_d) {
        call_fma_impl(desc_a, desc_b, d, scale_d, cute::make_index_sequence<16 / 2>{});
    }

    static constexpr int M = 64;
    static constexpr int N = 16;
    static constexpr int K = 32;
    static constexpr int kNumAccum = M * N / 128;
};

CUTLASS_DEVICE cute::GmmaDescriptor
make_smem_desc(__nv_fp8_e4m3* smem_ptr, const int& layout_type,
               const uint32_t& leading_byte_offset = 0,
               const uint32_t& stride_byte_offset = 1024) {
    // NOTES: the default LBO and SBO are for K-major types
    cute::GmmaDescriptor desc;
    const auto uint_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    desc.bitfield.start_address_ = uint_ptr >> 4;
    desc.bitfield.layout_type_ = layout_type;
    desc.bitfield.leading_byte_offset_ = leading_byte_offset >> 4;
    desc.bitfield.stride_byte_offset_ = stride_byte_offset >> 4;
    desc.bitfield.base_offset_ = 0;
    return desc;
}

} // namespace deep_gemm::mma::sm90

// --- deep_gemm/include/deep_gemm/common/packing.cuh lines 8-12 and
//     deep_gemm/include/deep_gemm/common/tma_copy.cuh lines 12-104, instantiated for the three loads the
//     kernel issues: A <128, 64, 128, __nv_fp8_e4m3>, SFA <64, 128, 0, float>, B <128, 16, 128, __nv_fp8_e4m3>
//     (kIs3DTMA = false, kNumDimensions = 2, kCacheHint = EVICT_NORMAL, coord_ts = uint32_t;
//     __CUDA_ARCH__ = 900: the `>= 1000` branch dropped, the `>= 900` branch kept)
namespace deep_gemm {

// dtype_t = __nv_fp8_e4m3 (cute::is_same_v<__nv_fp8_e4m3, cutlass::float_e2m1_t> is false)
constexpr CUTLASS_HOST_DEVICE uint32_t get_smem_pack_factor__nv_fp8_e4m3() {
    // Packed FP4 stores two logical elements per byte in shared memory.
    return false ? 2 : 1;
}

// dtype_t = float (cute::is_same_v<float, cutlass::float_e2m1_t> is false)
constexpr CUTLASS_HOST_DEVICE uint32_t get_smem_pack_factor__float() {
    // Packed FP4 stores two logical elements per byte in shared memory.
    return false ? 2 : 1;
}

} // namespace deep_gemm

namespace deep_gemm::tma {

// <BLOCK_INNER = 128, kSwizzleMode = 128, kPackFactor = 1, dtype_t = __nv_fp8_e4m3>
constexpr uint32_t get_inner_block_atom_size__128_128_1__nv_fp8_e4m3() {
    constexpr uint32_t BLOCK_INNER = 128, kSwizzleMode = 128, kPackFactor = 1;
    using dtype_t = __nv_fp8_e4m3;
    return kSwizzleMode == 0 ? BLOCK_INNER / kPackFactor : kSwizzleMode / sizeof(dtype_t);
}

// <BLOCK_INNER = 64, kSwizzleMode = 0, kPackFactor = 1, dtype_t = float>
constexpr uint32_t get_inner_block_atom_size__64_0_1_float() {
    constexpr uint32_t BLOCK_INNER = 64, kSwizzleMode = 0, kPackFactor = 1;
    using dtype_t = float;
    return kSwizzleMode == 0 ? BLOCK_INNER / kPackFactor : kSwizzleMode / sizeof(dtype_t);
}

// LoadOps<2>
struct LoadOps_2 {
    using Load = cute::SM90_TMA_LOAD_2D;
    using Load2SM = cute::SM100_TMA_2SM_LOAD_2D;
    using LoadMulticast = cute::SM90_TMA_LOAD_MULTICAST_2D;
};

// copy_nd<BLOCK_INNER = 128, BLOCK_OUTER = 64, kSwizzleMode = 128, dtype_t = __nv_fp8_e4m3, kNumDimensions = 2>
CUTLASS_DEVICE void
copy_nd__128_64_128__nv_fp8_e4m3_2(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
        __nv_fp8_e4m3* smem_ptr, const uint32_t& num_tma_multicast,
        const uint32_t& inner_idx, const uint32_t& outer_coords) {
    constexpr uint32_t BLOCK_INNER = 128, BLOCK_OUTER = 64;
    constexpr uint64_t kCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
    using Ops = LoadOps_2;
    constexpr uint32_t kPackFactor = get_smem_pack_factor__nv_fp8_e4m3();
    // NOTES: for sub-byte packed types, the SMEM atom stride stays in
    //        bytes (`sizeof(dtype_t) == 1`), while the GMEM index and loop count run over logical elements
    constexpr uint32_t BLOCK_INNER_ATOM_STORAGE = get_inner_block_atom_size__128_128_1__nv_fp8_e4m3();
    constexpr uint32_t BLOCK_INNER_ATOM_LOGICAL = BLOCK_INNER_ATOM_STORAGE * kPackFactor;

    if (num_tma_multicast == 1) {
        #pragma unroll
        for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
            Ops::Load::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr), kCacheHint,
                            smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                            inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_coords);
        }
    } else {
            if (cute::block_rank_in_cluster() == 0) {
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                    Ops::LoadMulticast::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                             (1 << num_tma_multicast) - 1, kCacheHint,
                                             smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                             inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_coords);
                }
            }
    }
}

// copy_nd<BLOCK_INNER = 64, BLOCK_OUTER = 128, kSwizzleMode = 0, dtype_t = float, kNumDimensions = 2>
CUTLASS_DEVICE void
copy_nd__64_128_0_float_2(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
        float* smem_ptr, const uint32_t& num_tma_multicast,
        const uint32_t& inner_idx, const uint32_t& outer_coords) {
    constexpr uint32_t BLOCK_INNER = 64, BLOCK_OUTER = 128;
    constexpr uint64_t kCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
    using Ops = LoadOps_2;
    constexpr uint32_t kPackFactor = get_smem_pack_factor__float();
    // NOTES: for sub-byte packed types, the SMEM atom stride stays in
    //        bytes (`sizeof(dtype_t) == 1`), while the GMEM index and loop count run over logical elements
    constexpr uint32_t BLOCK_INNER_ATOM_STORAGE = get_inner_block_atom_size__64_0_1_float();
    constexpr uint32_t BLOCK_INNER_ATOM_LOGICAL = BLOCK_INNER_ATOM_STORAGE * kPackFactor;

    if (num_tma_multicast == 1) {
        #pragma unroll
        for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
            Ops::Load::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr), kCacheHint,
                            smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                            inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_coords);
        }
    } else {
            if (cute::block_rank_in_cluster() == 0) {
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                    Ops::LoadMulticast::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                             (1 << num_tma_multicast) - 1, kCacheHint,
                                             smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                             inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_coords);
                }
            }
    }
}

// copy_nd<BLOCK_INNER = 128, BLOCK_OUTER = 16, kSwizzleMode = 128, dtype_t = __nv_fp8_e4m3, kNumDimensions = 2>
CUTLASS_DEVICE void
copy_nd__128_16_128__nv_fp8_e4m3_2(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
        __nv_fp8_e4m3* smem_ptr, const uint32_t& num_tma_multicast,
        const uint32_t& inner_idx, const uint32_t& outer_coords) {
    constexpr uint32_t BLOCK_INNER = 128, BLOCK_OUTER = 16;
    constexpr uint64_t kCacheHint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
    using Ops = LoadOps_2;
    constexpr uint32_t kPackFactor = get_smem_pack_factor__nv_fp8_e4m3();
    // NOTES: for sub-byte packed types, the SMEM atom stride stays in
    //        bytes (`sizeof(dtype_t) == 1`), while the GMEM index and loop count run over logical elements
    constexpr uint32_t BLOCK_INNER_ATOM_STORAGE = get_inner_block_atom_size__128_128_1__nv_fp8_e4m3();
    constexpr uint32_t BLOCK_INNER_ATOM_LOGICAL = BLOCK_INNER_ATOM_STORAGE * kPackFactor;

    if (num_tma_multicast == 1) {
        #pragma unroll
        for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
            Ops::Load::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr), kCacheHint,
                            smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                            inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_coords);
        }
    } else {
            if (cute::block_rank_in_cluster() == 0) {
                #pragma unroll
                for (uint32_t i = 0; i < BLOCK_INNER / BLOCK_INNER_ATOM_LOGICAL; ++ i) {
                    Ops::LoadMulticast::copy(desc_ptr, reinterpret_cast<uint64_t*>(barrier_ptr),
                                             (1 << num_tma_multicast) - 1, kCacheHint,
                                             smem_ptr + i * BLOCK_OUTER * BLOCK_INNER_ATOM_STORAGE,
                                             inner_idx + i * BLOCK_INNER_ATOM_LOGICAL, outer_coords);
                }
            }
    }
}

// copy<BLOCK_INNER = 128, BLOCK_OUTER = 64, kSwizzleMode = 128, dtype_t = __nv_fp8_e4m3, kIs3DTMA = false>
CUTLASS_DEVICE void
copy__128_64_128__nv_fp8_e4m3_false(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
     __nv_fp8_e4m3* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
     const uint32_t& num_tma_multicast = 1, const uint32_t& batch_idx = 0) {
        copy_nd__128_64_128__nv_fp8_e4m3_2(desc_ptr, barrier_ptr, smem_ptr, num_tma_multicast, inner_idx, outer_idx);
}

// copy<BLOCK_INNER = 64, BLOCK_OUTER = 128, kSwizzleMode = 0, dtype_t = float, kIs3DTMA = false>
CUTLASS_DEVICE void
copy__64_128_0_float_false(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
     float* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
     const uint32_t& num_tma_multicast = 1, const uint32_t& batch_idx = 0) {
        copy_nd__64_128_0_float_2(desc_ptr, barrier_ptr, smem_ptr, num_tma_multicast, inner_idx, outer_idx);
}

// copy<BLOCK_INNER = 128, BLOCK_OUTER = 16, kSwizzleMode = 128, dtype_t = __nv_fp8_e4m3, kIs3DTMA = false>
CUTLASS_DEVICE void
copy__128_16_128__nv_fp8_e4m3_false(void const* desc_ptr, cutlass::arch::ClusterTransactionBarrier* barrier_ptr,
     __nv_fp8_e4m3* smem_ptr, const uint32_t& inner_idx, const uint32_t& outer_idx,
     const uint32_t& num_tma_multicast = 1, const uint32_t& batch_idx = 0) {
        copy_nd__128_16_128__nv_fp8_e4m3_2(desc_ptr, barrier_ptr, smem_ptr, num_tma_multicast, inner_idx, outer_idx);
}

} // namespace deep_gemm::tma

// --- deep_gemm/include/deep_gemm/scheduler/gemm.cuh lines 8-12 (IndexType), 30-321 (Scheduler), instantiated
//     for <GemmType::Normal, BLOCK_M = 64, BLOCK_N = 16, kNumGroups = 1, kNumMulticast = 1,
//     kIsMulticastOnA = false, kNumSMs = 132, kEnsureZeroPadding = true, kKAlignment = 128, kSFKSpan = 128,
//     kNum1DBlocksPerGroup = get_num_1d_blocks_per_group<...>() = 8>; `if constexpr` chains resolved to the
//     GemmType::Normal arms; get_next_k_group and get_aligned_effective_m_in_block (never called for Normal)
//     dropped; __CUDA_ARCH__ = 900.
namespace deep_gemm::sched {

enum class IndexType {
    MN,
    K,
    SF_K,
};

struct Scheduler {
    static constexpr GemmType kGemmType = GemmType::Normal;
    static constexpr uint32_t BLOCK_M = 64, BLOCK_N = 16;
    static constexpr uint32_t kNumGroups = 1;
    static constexpr uint32_t kNumMulticast = 1;
    static constexpr bool kIsMulticastOnA = false;
    static constexpr uint32_t kNumSMs = 132;
    static constexpr bool kEnsureZeroPadding = true;
    static constexpr uint32_t kKAlignment = 128u;
    static constexpr uint32_t kSFKSpan = 128u;
    static constexpr uint32_t kNum1DBlocksPerGroup = 8;

    int current_iter = -1;

    // Block configs
    uint32_t num_blocks;
    uint32_t num_m_blocks;
    uint32_t num_n_blocks;

    // For SM90 multicast checks
    uint32_t num_blocks_in_group;
    bool is_peer_cta_alive = true;

    // For grouped GEMM
    int* grouped_layout;
    uint32_t current_group_idx = 0;
    // Only used for masked layout
    uint32_t current_m_cumsum = 0;
    // Only used for contiguous psum layout
    uint32_t last_psum_m = 0, current_psum_m, current_m_block_cumsum = 0;
    // Only used for k-grouped layout
    // NOTES: `current_k_start` is the current group's physical K start offset
    // (always a multiple of `kKAlignment`), maintained by both psum and non-psum paths
    uint32_t current_shape_k, current_k_start = 0, current_sf_k_cumsum = 0;
    // Only used for `KGroupedContiguousWithPsumLayout`
    uint32_t current_k_end = 0;

    // ReSharper disable once CppPossiblyUninitializedMember
    CUTLASS_DEVICE explicit Scheduler(const uint32_t& shape_m, const uint32_t& shape_n,
                                       const uint32_t& shape_k, int* grouped_layout = nullptr) {
        num_m_blocks = math::ceil_div(shape_m, BLOCK_M);
        num_n_blocks = math::ceil_div(shape_n, BLOCK_N);
        current_shape_k = is_k_grouped_contiguous(kGemmType) ? 0 : shape_k;
            num_blocks = num_m_blocks * num_n_blocks;
    }

    CUTLASS_DEVICE void get_swizzled_block_idx(const uint32_t& block_idx, uint32_t& m_block_idx, uint32_t& n_block_idx) {
        // Swizzle for better L2 usages
        const auto primary_num_blocks = kIsMulticastOnA ? num_n_blocks : num_m_blocks;
        const auto secondary_num_blocks = kIsMulticastOnA ? num_m_blocks : num_n_blocks;
        const auto num_blocks_per_group = secondary_num_blocks * kNum1DBlocksPerGroup;
        const auto group_idx = block_idx / num_blocks_per_group;
        auto first_block_idx = group_idx * kNum1DBlocksPerGroup;
        auto in_group_idx = block_idx % num_blocks_per_group;
        num_blocks_in_group = min(kNum1DBlocksPerGroup, primary_num_blocks - first_block_idx);

        // Fix unaligned TMA multicast
        // NOTES: for SM90 only, as SM90 can dynamically disable TMA multicast
        // while SM100 uses 2-CTA, which can not be dynamically disabled
        if (kNumMulticast > 1 and num_blocks_in_group % 2 != 0) {
            if (in_group_idx < (num_blocks_in_group ^ 1) * secondary_num_blocks) {
                num_blocks_in_group = num_blocks_in_group ^ 1;
            } else {
                in_group_idx = in_group_idx - (num_blocks_in_group ^ 1) * secondary_num_blocks;
                first_block_idx += num_blocks_in_group ^ 1;
                num_blocks_in_group = 1;
            }
        }

        // Convert to final M/N block indices
        // `kIsMulticastOnA == true` leads to groups on N
            m_block_idx = first_block_idx + in_group_idx % num_blocks_in_group;
            n_block_idx = in_group_idx / num_blocks_in_group;
    }

    // every <kWithGroupOffset, kIndexType> instantiation (GemmType::Normal arm)
    CUTLASS_DEVICE uint32_t get_global_idx(const uint32_t shape_dim, const uint32_t block_size,
                                             const uint32_t& block_idx, const uint32_t& m_block_idx = 0) {
            return block_idx * block_size;
    }

    CUTLASS_DEVICE bool get_next_block(uint32_t& m_block_idx, uint32_t& n_block_idx) {
        const auto next_block_idx = (++ current_iter) * kNumSMs + blockIdx.x;

            if (next_block_idx >= num_blocks)
                return false;

            // For SM90 only
            // NOTES: we don't have to set `is_peer_cta_alive` for masked grouped GEMM, as it must be aligned
            is_peer_cta_alive = num_n_blocks % kNumMulticast == 0 or                  // Always aligned on N (constant bypass)
                                num_m_blocks % kNumMulticast == 0 or                  // Always aligned on M (constant bypass)
                                (next_block_idx ^ 1) < num_blocks;                    // Peer CTA in bound
            get_swizzled_block_idx(next_block_idx, m_block_idx, n_block_idx);
        return true;
    }

    // For SM90 only
    CUTLASS_DEVICE bool is_tma_multicast_valid(const uint32_t& m_block_idx) const {
        if (num_blocks_in_group == 1)
            return false;
            return true;
    }

    // For SM90 only
    // ReSharper disable once CppNotAllPathsReturnValue
    CUTLASS_DEVICE bool is_computation_valid(const uint32_t& m_block_idx, const uint32_t& m_offset) const {
            return true;
    }
};

} // namespace deep_gemm::sched

// ---------------------------------------------------------------------------------------------------
// deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh lines 24-448
// ---------------------------------------------------------------------------------------------------
namespace deep_gemm {

// <kNumFormerIters = 0, kGap = 2, kEnd = 0>; func_t is the closure type of the kernel's lambda (cannot
// be named, so it stays a template parameter); `if constexpr (0 + 2 <= 0)` is false and dropped
template <typename func_t>
CUTLASS_DEVICE void dispatch_num_former_iters(uint32_t num_former_iters, const func_t& func) {
    constexpr uint32_t kNumFormerIters = 0;
    if (num_former_iters == kNumFormerIters) {
        func(cute::Int<kNumFormerIters>{});
        return;
    }
}

CUTLASS_GLOBAL __launch_bounds__(128 + 128, 1) void
sm90_fp8_gemm_1d2d_impl(float* sfb, int* grouped_layout,
                        const __grid_constant__ cute::TmaDescriptor a,
                        const __grid_constant__ cute::TmaDescriptor b,
                        const __grid_constant__ cute::TmaDescriptor ret,
                        const __grid_constant__ cute::TmaDescriptor sfa) {
    // Template arguments of this instantiation
    constexpr cute::UMMA::Major kMajorSFB = cute::UMMA::Major::K;
    constexpr uint32_t SHAPE_M = 0, SHAPE_N = 32, SHAPE_K = 256;
    constexpr uint32_t kNumGroups = 1;
    constexpr uint32_t BLOCK_M = 64, BLOCK_N = 16, BLOCK_K = 128;
    constexpr uint32_t kSwizzleAMode = 128, kSwizzleBMode = 128, kSwizzleDMode = 32;
    constexpr uint32_t kNumStages = 16;
    constexpr uint32_t kNumTMAThreads = 128, kNumMathThreads = 128;
    constexpr uint32_t kNumTMAMulticast = 1;
    constexpr bool kIsTMAMulticastOnA = false;
    constexpr uint32_t kNumSMs = 132;
    constexpr GemmType kGemmType = GemmType::Normal;
    // Runtime arguments of this launch (M = 64, N = 32, K = 256)
    uint32_t shape_m = 64;
    uint32_t shape_n = 32;
    uint32_t shape_k = 256;

    // Types
    using WGMMA = mma::sm90::FP8MMA;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    // Overwrite shape constants if the compiler gives
    shape_m = SHAPE_M != 0 ? SHAPE_M : shape_m;
    shape_n = SHAPE_N != 0 ? SHAPE_N : shape_n;
    shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;

    // Shared memory
    static constexpr bool kMustUseUniformedScaleB = (BLOCK_K % BLOCK_N == 0);
    static constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(__nv_bfloat16)), 1024u);
    static constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * sizeof(__nv_fp8_e4m3);
    static constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = BLOCK_M * sizeof(float);
    static constexpr uint32_t ALIGNED_SMEM_SFA_SIZE_PER_STAGE = math::constexpr_align(SMEM_SFA_SIZE_PER_STAGE, 128u);
    const uint32_t shape_k_scales = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t shape_n_sfb = math::ceil_div(shape_n, BLOCK_K);
    const uint32_t smem_sfb_size = math::align(shape_k_scales * (kMustUseUniformedScaleB ? 1 : 2) * sizeof(float), sizeof(Barrier));

    // NOTES: Make sure we have enough shared memory for WGMMA padding
    static constexpr uint32_t WGMMA_A_SIZE_PER_STAGE = WGMMA::M * BLOCK_K * sizeof(__nv_fp8_e4m3);

    // Configs
    const uint32_t num_total_k_blocks = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&a);
        cute::prefetch_tma_descriptor(&b);
        cute::prefetch_tma_descriptor(&sfa);
        cute::prefetch_tma_descriptor(&ret);
    }
    __syncwarp();

    // Align to 1024 bytes for swizzle-128B
    extern __shared__ __align__(1024) uint8_t smem_buffer[];

    // Data on shared memory
    auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<__nv_fp8_e4m3*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    constexpr uint32_t SMEM_SF_OFFSET = SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + i * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);
    });
    auto smem_sfb = reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * ALIGNED_SMEM_SFA_SIZE_PER_STAGE);

    // Fill barriers
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(reinterpret_cast<uint8_t*>(smem_sfb) + smem_sfb_size);
    auto full_barriers     = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_barriers    = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });

    // Initialize barriers
    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        // NOTES: we always use `lane_idx` to arrive for the `lane_idx`-th CTA in the cluster,
        // even with TMA multicast disabled, we want to make the behavior aligned
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumTMAMulticast * kNumMathThreads / 32);
        }

        // Make initialized barrier visible in async proxy
        cutlass::arch::fence_barrier_init();
    }

    // Synchronize all threads to make barrier visible in normal memory model
    (kNumTMAMulticast > 1) ? comm::cluster_sync_with_relaxed_arrive() : __syncthreads();

    // Register reconfigurations
    constexpr uint32_t kNumTMARegisters = 40;
    constexpr uint32_t kNumMathRegisters = kNumMathThreads == 128 ? 248 : 232;

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Block scheduler
    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler(shape_m, shape_n, shape_k, grouped_layout);

    // Pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    if (warp_idx >= kNumMathThreads / 32) {
        // TMA warp-group for loading data
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

        // NOTES: only one thread (or warp) will be used
        // We use the third warp, as warp 0/1 may be doing WGMMA with `BLOCK_M == 32`
        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            // Persistently schedule over blocks
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                // Assign TMA multicast number into A and B
                // NOTES: there may be additional odd rows/columns or cases where multicast is not possible.
                const bool is_tma_multicast_valid = scheduler.is_tma_multicast_valid(m_block_idx);
                const uint32_t num_tma_multicast_a = (kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;
                const uint32_t num_tma_multicast_b = (not kIsTMAMulticastOnA and is_tma_multicast_valid) ? kNumTMAMulticast : 1;

                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait consumer release
                    empty_barriers[stage_idx]->wait(phase ^ 1);

                    // Issue TMA A
                    constexpr bool kIsBatchedMM = (kGemmType == GemmType::Batched);
                    const uint32_t batch_idx = (kIsBatchedMM ? scheduler.current_group_idx : 0);

                    constexpr bool kWithGroupOffsetA = kGemmType == GemmType::MGroupedMasked;
                    auto& full_barrier = *full_barriers[stage_idx];
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    tma::copy__128_64_128__nv_fp8_e4m3_false(&a, &full_barrier,
                             smem_a[stage_idx], k_idx, scheduler.get_global_idx(shape_m, BLOCK_M, m_block_idx),
                             num_tma_multicast_a, batch_idx);
                    tma::copy__64_128_0_float_false(&sfa, &full_barrier,
                             smem_sfa[stage_idx], m_block_idx * BLOCK_M, scheduler.get_global_idx(shape_k_scales, 1, k_block_idx),
                             num_tma_multicast_a);

                    // Issue TMA B
                    tma::copy__128_16_128__nv_fp8_e4m3_false(&b, &full_barrier,
                             smem_b[stage_idx], k_idx, scheduler.get_global_idx(shape_n, BLOCK_N, n_block_idx, m_block_idx),
                             num_tma_multicast_b, batch_idx);
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE);
                }
            }
        }
    } else {
        // Math warp-groups for WGMMA
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        // NOTES: use `__shfl_sync` to encourage NVCC to use unified registers
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        const auto r_0 = warp_idx * 16 + lane_idx / 4, r_1 = r_0 + 8;

        auto a_desc = mma::sm90::make_smem_desc(smem_a[0] + math_wg_idx * WGMMA::M * BLOCK_K, 1);
        auto b_desc = mma::sm90::make_smem_desc(smem_b[0], 1);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        // Persistently schedule over blocks
        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            // Decide the number of scales B to load
            do { if (not (shape_n % 8 == 0)) asm("trap;"); } while (0);
            uint32_t num_former_iters = BLOCK_N / 8, num_full_iters = num_former_iters;
            uint32_t num_sfb = shape_k_scales * (num_former_iters >= num_full_iters ? 1 : 2);

            // Load B scales with math warp-groups
            // NOTES: except the first warp, we want to overlap loading B scales with TMA stores between tasks
            if (threadIdx.x >= 32) {
                auto previous_group_offset = scheduler.get_global_idx(shape_n_sfb * shape_k_scales, 0, 0, m_block_idx);
                const uint32_t stride_n_sfb = kMajorSFB == cute::UMMA::Major::MN ? 1 : shape_k_scales;
                const uint32_t stride_k_sfb = kMajorSFB == cute::UMMA::Major::MN ? shape_n_sfb : 1;
                auto local_sfb = sfb + previous_group_offset + ((n_block_idx * BLOCK_N) / BLOCK_K) * stride_n_sfb;

                #pragma unroll
                for (uint32_t i = threadIdx.x - 32; i < num_sfb; i += kNumMathThreads - 32)
                    ptx::st_shared(smem_sfb + i, i < shape_k_scales ? local_sfb[i * stride_k_sfb] : local_sfb[(i - shape_k_scales) * stride_k_sfb + stride_n_sfb]);
            }
            cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);

            // Accumulation for WGMMA or CUDA promotion
            constexpr uint32_t WAVE_BLOCK_M = BLOCK_M <= WGMMA::M ? BLOCK_M : WGMMA::M * 2;
            float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};

            // Pick threads whose WGMMA results are to be stored in shared memory
            constexpr uint32_t kNumWGMMAStoreThreads = WAVE_BLOCK_M * (128 / WGMMA::M);
            const bool do_wgmma_store = BLOCK_M >= WGMMA::M or warp_idx < kNumWGMMAStoreThreads / 32;

            // Empty barrier arrival
            auto empty_barrier_arrive = [&]() {
                    lane_idx == 0 ? empty_barriers[stage_idx]->arrive() : void();
            };

            // Skip useless computations
            if (scheduler.is_computation_valid(m_block_idx, math_wg_idx * WGMMA::M)) {
                // The compiler must know the dynamic variable `num_former_iters`'s real value
                constexpr bool kShouldOptimize = BLOCK_K / math::constexpr_gcd(BLOCK_K, BLOCK_N) <= 4 and not kMustUseUniformedScaleB;
                constexpr uint32_t kGap = math::constexpr_gcd(BLOCK_K, BLOCK_N) / 8;
                constexpr uint32_t kEnd = kShouldOptimize ? BLOCK_K / 8 : 0;

                // Dispatch `num_former_iters` and launch MMAs
                dispatch_num_former_iters(kShouldOptimize ? num_former_iters : 0, [&](auto _) {
                    #pragma unroll 8
                    for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                        const auto a_desc_base_lo = a_desc_lo + stage_idx * (SMEM_A_SIZE_PER_STAGE / 16);
                        const auto b_desc_base_lo = b_desc_lo + stage_idx * (SMEM_B_SIZE_PER_STAGE / 16);

                        // Read B scales
                        float scale_b_0 = ptx::ld_shared(smem_sfb + k_block_idx), scale_b_1;

                        // Wait TMA arrivals
                        full_barriers[stage_idx]->wait(phase);

                        // TODO: remove some useless computation for unaligned Ms
                        #pragma unroll
                        for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                            auto m_offset = local_idx * WAVE_BLOCK_M;

                            // Read A scales
                            // NOTES: all shared memory read must be prior to `warpgroup_arrive` to avoid next scheduled block polluting the results
                            auto scale_a_0 = do_wgmma_store ? ptx::ld_shared(smem_sfa[stage_idx] + r_0 + m_offset) : 0;
                            auto scale_a_1 = do_wgmma_store ? ptx::ld_shared(smem_sfa[stage_idx] + r_1 + m_offset) : 0;

                            // Commit WGMMA instructions
                            #pragma unroll
                            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                                ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                a_desc.reg32_[0] = a_desc_base_lo + (m_offset * BLOCK_K + k * WGMMA::K) / 16;
                                b_desc.reg32_[0] = b_desc_base_lo + k * WGMMA::K / 16;
                                WGMMA::wgmma(a_desc, b_desc, accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i)
                                ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_wait();

                            // Notify barrier arrival at the last warpgroup wave
                            if (local_idx == BLOCK_M / WAVE_BLOCK_M - 1)
                                empty_barrier_arrive();

                            // Skip promotion for the unfilled parts
                            if (not do_wgmma_store)
                                continue;

                            // Promote with scales
                            // NOTES: making it as predicates is very important for performance, comparing to two loops
                            float scale_0_0 = scale_a_0 * scale_b_0, scale_1_0 = scale_a_1 * scale_b_0;
                            float scale_0_1, scale_1_1;

                            auto shifted_accum = final_accum + WGMMA::kNumAccum * local_idx;
                            #pragma unroll
                            for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                                // NOTES: for unrolled `num_former_iters` cases, we expect the compiler to automatically make it a constant
                                const bool predicate = kMustUseUniformedScaleB or i < num_former_iters;
                                shifted_accum[i * 4 + 0] += (predicate ? scale_0_0 : scale_0_1) * accum[i * 4 + 0];
                                shifted_accum[i * 4 + 1] += (predicate ? scale_0_0 : scale_0_1) * accum[i * 4 + 1];
                                shifted_accum[i * 4 + 2] += (predicate ? scale_1_0 : scale_1_1) * accum[i * 4 + 2];
                                shifted_accum[i * 4 + 3] += (predicate ? scale_1_0 : scale_1_1) * accum[i * 4 + 3];
                            }
                        }
                    }
                });
            } else {
                #pragma unroll
                for (uint32_t k_block_idx = 0; k_block_idx < num_total_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);
                    empty_barrier_arrive();
                }
            }

            // TMA checks
            constexpr uint32_t kNumElemBytes = sizeof(nv_bfloat16);
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleDMode == 0 ? BLOCK_N : (kSwizzleDMode / kNumElemBytes);
            constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;

            // Skip WGMMA store for the unfilled parts
            if (not do_wgmma_store)
                continue;

            // Wait last TMA store to be finished
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N)
                cute::tma_store_wait<0>();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

            // Write back to shared memory using STSM and issue TMA stores
            #pragma unroll
            for (uint32_t local_idx = 0; local_idx < BLOCK_M / WAVE_BLOCK_M; ++ local_idx) {
                auto m_offset = local_idx * WAVE_BLOCK_M;
                auto shifted_accum = final_accum + WGMMA::kNumAccum * local_idx;
                #pragma unroll
                for (auto i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    // Swizzle or padding into the correct address
                    uint8_t* smem_ptr = nullptr;
                        // Calculate the swizzling atom offset and in-atom offset
                        constexpr uint32_t kNumBankGroupBytes = 16;
                        auto atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);

                        // Calculate the index of the bank group to be written in the atom
                        auto bank_group_index = in_atom_offset + lane_idx * (kSwizzleDMode / kNumBankGroupBytes);

                        // Reshape the atom in another view and swizzle
                        //  - original: `(BLOCK_M, kSwizzleDMode / kNumBankGroupBytes)`
                        //  - new: `(BLOCK_M * kSwizzleDMode / kNumBankGroupBytes / 8, 8)`
                        constexpr bool kHasShortcut = (kSwizzleDMode / kNumBankGroupBytes) == 8;
                        auto row = kHasShortcut ? (in_atom_offset / 8 + lane_idx) : (bank_group_index / 8);
                        auto col = kHasShortcut ? (in_atom_offset) : (bank_group_index % 8);
                        col ^= row % (kSwizzleDMode / 16);

                        // Add back into the base pointer
                        // NOTES: think twice before modifying this, as changes may affect the number of instructions
                        smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +                // Base pointer
                            warp_idx * (WGMMA_M_PER_WARP * kSwizzleDMode) +            // Warp offset
                            m_offset * kSwizzleDMode +                                 // Wave offset
                            atom_offset * BLOCK_M * kSwizzleDMode +                    // Swizzle atom offset (constants)
                            row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes; // In-atom offset

                    // NOTES: only 16 lanes' addresses are used
                    ptx::SM90_U32x2_STSM_N::copy(
                        __float22bfloat162_rn({shifted_accum[i * 4 + 0], shifted_accum[i * 4 + 1]}),
                        __float22bfloat162_rn({shifted_accum[i * 4 + 2], shifted_accum[i * 4 + 3]}),
                        smem_ptr
                    );
                }
            }
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);

            // Use TMA store to write back to global memory
            // TODO: compatible with FP32 output
            constexpr bool kWithGroupOffsetD = kGemmType == GemmType::MGroupedMasked;
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
                auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                auto smem_ptr = smem_d + in_block_n_offset * BLOCK_M;
                auto n_idx = n_block_idx * BLOCK_N + in_block_n_offset;
                auto m_idx = scheduler.get_global_idx(shape_m, BLOCK_M, m_block_idx);
                    cute::SM90_TMA_STORE_2D::copy(&ret, smem_ptr, n_idx, m_idx);
                cute::tma_store_arrive();
            }
            __syncwarp();
        }
    }
}

};  // namespace deep_gemm
