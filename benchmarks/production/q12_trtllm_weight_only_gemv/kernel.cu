// TensorRT-LLM @ 748dc201e891f71017d3a6ba942eb47631d55f9b
//   cpp/tensorrt_llm/kernels/weightOnlyBatchedGemv/kernel.h lines 29-133 (weight_only::kernel), launched by
//   exec_kernel (same file, lines 135-159) through dispatcher / check_alpha / check_pointer / select_gs
//   (kernelDispatcher.h) from kernel_launcher (kernelLauncher.h lines 228-297).
//   Helpers, verbatim from the same commit:
//     details.h   lines 27-32 (FP16DetailsA), 41-44 (Int8DetailsW), 51-70 (ColumnMajor), 128-145 (KernelDetails)
//     converter.h lines 30-31 (I2FConverter primary declaration), 57-79 (I2FConverter<AType, WElemBits, false>)
//     utility.h   lines 29-36 (ConverterWrapper), 38-63 (MathWrapper, MathWrapper<FP16DetailsA>),
//                 102-331 (apply_scale, dequantize, pack_to_vec2, mma, warp_reduce_sum, epilogue, fill,
//                 GMemIterator)
//
// Instantiation (kernel_launcher, arch in the SM100 family -> isSM100Family branch, line 290:
//   EXEC(KernelType::FP16Int8PerChannel, FP16DetailsA, Int8DetailsW, ColumnMajor, false);
//   select_gs<isGroupwise = false> -> groupsize 0 -> check_pointer<Details, 0> -> check_alpha<.., false,false,false>
//   -> apply_alpha_in_advance false -> dispatcher<Details, 0, false, false, false, false>, EnableZero false,
//   params.m == 2 -> DISPATCHER_FOR_M(2, 2, 8, 128)):
//   kernel<Details = KernelDetails<FP16DetailsA, Int8DetailsW, ColumnMajor, false, 64>, CtaM = 2, CtaN = 8,
//          Threads = 128, GroupSize = 0, EnableActScale = false, EnableZero = false, EnableBias = false,
//          ApplyAlphaInAdvance = false, TypeA = half>
//   Params as weightOnlyKernelTest.cpp builds them for a per-channel kernel: act_scale = zeros = bias = nullptr,
//   alpha = 1.f; m = 2, n = 16, k = 2048.
//
// Upstream launch (exec_kernel): grid dim3(m / CtaM = 1, n / (CtaN * kInterleave) = 2), block dim3(128),
// no dynamic shared memory. The `// lemma: launch` grammar has a 1-D grid only: the line below states the
// x extent (1), not the y extent (2) the kernel reads from blockIdx.y (see NOTES.md, blocker).
//
// lemma: shape act 2 2048
// lemma: shape weight 16 2048
// lemma: shape scales 16
// lemma: shape ret 2 16
// lemma: launch kernel grid 1 block 128
//
// The CUTLASS NumericArrayConverter and the fp16 vector intrinsics stay calls, with minimal declarations
// below (not upstream code; blockers). See NOTES.md for every change.

#include <cstdint>
#include <type_traits>
#include <cuda_fp16.h>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (not upstream code; blockers): cuda_fp16.h half2 intrinsics, CUTLASS library types
// ---------------------------------------------------------------------------------------------------
struct __half2 { half x, y; };                                     // cuda_fp16.h vector type
typedef __half2 half2;
__device__ half2 __half2half2(const half a);                       // cuda_fp16.h intrinsic
__device__ half2 __hfma2(const half2 a, const half2 b, const half2 c);  // cuda_fp16.h intrinsic
__device__ half2 __hmul2(const half2 a, const half2 b);            // cuda_fp16.h intrinsic
__device__ float __shfl_xor_sync(unsigned mask, float var, int laneMask, int width = 32);  // CUDA intrinsic

namespace cutlass {
// cutlass::half_t (half.h) is a struct holding one __half; cutlass::bfloat16_t (bfloat16.h) one __nv_bfloat16.
using half_t = __half;
using bfloat16_t = __nv_bfloat16;
// cutlass::int4b_t (integer_subbyte.h): named only by the std::conditional_t in converter.h.
struct int4b_t;
// cutlass::Array<T, N> (array.h): storage only.
template <typename T, int N, bool RegisterSized = true>
class Array {
 public:
  T storage[N];
};
enum class FloatRoundStyle { round_indeterminate, round_toward_zero, round_to_nearest };
// cutlass::NumericArrayConverter (numeric_conversion.h): only the members converter.h uses.
template <typename T, typename S, int N, FloatRoundStyle Round = FloatRoundStyle::round_to_nearest>
struct NumericArrayConverter {
  using result_type = Array<T, N>;
  using source_type = Array<S, N>;
  __device__ static result_type convert(source_type const& s);
};
}  // namespace cutlass
// --- end of declarations ---

// --- details.h lines 27-32
struct FP16DetailsA
{
    using Type = half;
    using Type2 = half2;
    static constexpr int kElemBits = 16;
};

// --- details.h lines 41-44
struct Int8DetailsW
{
    static constexpr int kElemBits = 8;
};

// --- details.h lines 51-70
template <typename TypeDetailsA, typename TypeDetailsW, int TileSizeK>
struct ColumnMajor
{
    using DetailsA = TypeDetailsA;
    using DetailsW = TypeDetailsW;
    using AccessTypeA = float4;
    using AccessTypeW = int;
    static constexpr int kAccessSize = 128;
    static constexpr int kStepK = kAccessSize / TypeDetailsA::kElemBits;
    static constexpr int kTileSize = TileSizeK;
    static constexpr int kInterleave = 1;

    struct Mapper
    {
        __device__ __forceinline__ int operator()(int i)
        {
            return i;
        }
    };
};

// --- details.h lines 128-145
template <typename TypeDetailsA_, typename TypeDetailsW_, template <typename, typename, int> class LayoutDetails_,
    bool UseInterleavedConverter, int TileSizeK>
struct KernelDetails
{
    using TypeDetailsA = TypeDetailsA_;
    using TypeDetailsW = TypeDetailsW_;
    using LayoutDetails = LayoutDetails_<TypeDetailsA, TypeDetailsW, TileSizeK>;
    using AccessTypeA = typename LayoutDetails::AccessTypeA;
    using AccessTypeW = typename LayoutDetails::AccessTypeW;
    static constexpr int kWarpSize = 32;
    static constexpr int kStepK = LayoutDetails::kStepK;
    static constexpr int kAccessNumA = kStepK * TypeDetailsA::kElemBits / (sizeof(AccessTypeA) * 8);
    static constexpr int kAccessNumW = kStepK * TypeDetailsW::kElemBits / (sizeof(AccessTypeW) * 8);
    static constexpr int kInterleave = LayoutDetails::kInterleave;
    static constexpr int kThreadsPerInterleavedTile = LayoutDetails::kTileSize / kStepK;
    static constexpr int kElemsPerByteW = 8 / TypeDetailsW::kElemBits;
    static constexpr bool kUseInterleavedConverter = UseInterleavedConverter;
};

// --- converter.h lines 30-31
template <typename AType, int WElemBits, bool Interleave>
struct I2FConverter;

// --- converter.h lines 57-79
template <typename AType, int WElemBits>
struct I2FConverter<AType, WElemBits, false>
{
    static_assert(std::is_same_v<AType, half> || std::is_same_v<AType, __nv_bfloat16>);
    static_assert(WElemBits == 4 || WElemBits == 8);
    using CutlassAType = std::conditional_t<std::is_same_v<AType, half>, cutlass::half_t, cutlass::bfloat16_t>;
    using CutlassWType = std::conditional_t<WElemBits == 4, cutlass::int4b_t, int8_t>;
    static constexpr int kConvertCount = 32 / WElemBits;
    using Converter = cutlass::NumericArrayConverter<CutlassAType, CutlassWType, kConvertCount>;
    using CvtSrcType = typename Converter::source_type;
    using CvtResType = typename Converter::result_type;

    template <int N>
    __device__ __forceinline__ static void convert(void* src, void* dst)
    {
        static_assert(N % kConvertCount == 0);
#pragma unroll
        for (int ii = 0; ii < N / kConvertCount; ++ii)
        {
            reinterpret_cast<CvtResType*>(dst)[ii] = Converter::convert(reinterpret_cast<CvtSrcType*>(src)[ii]);
        }
    }
};

// --- utility.h lines 29-36
template <typename Details>
struct ConverterWrapper
{
    using TypeDetailsA = typename Details::TypeDetailsA;
    using TypeDetailsW = typename Details::TypeDetailsW;
    static constexpr bool kUseInterleavedConverter = Details::kUseInterleavedConverter;
    using Converter = I2FConverter<typename TypeDetailsA::Type, TypeDetailsW::kElemBits, kUseInterleavedConverter>;
};

// --- utility.h lines 38-63
template <typename DetailsA>
struct MathWrapper
{
};

template <>
struct MathWrapper<FP16DetailsA>
{
    using Type = typename FP16DetailsA::Type;
    using Type2 = typename FP16DetailsA::Type2;

    __device__ __forceinline__ static Type2 to_vec2(Type const& v)
    {
        return __half2half2(v);
    }

    __device__ __forceinline__ static Type2 fma2(Type2 const& a, Type2 const& b, Type2 const& c)
    {
        return __hfma2(a, b, c);
    }

    __device__ __forceinline__ static Type2 mul2(Type2 const& a, Type2 const& b)
    {
        return __hmul2(a, b);
    }
};

// --- utility.h lines 102-331
template <typename Details, int M, int K, bool Enable>
__device__ __forceinline__ void apply_scale(void* act, void* act_scale)
{
    using Type2 = typename MathWrapper<typename Details::TypeDetailsA>::Type2;
    static_assert(K % 2 == 0);
    [[maybe_unused]] static constexpr int VecK = K / 2;
    if constexpr (Enable)
    {
        Type2* pa = reinterpret_cast<Type2*>(act);
        Type2* pb = reinterpret_cast<Type2*>(act_scale);
#pragma unroll
        for (int m = 0; m < M; ++m)
        {
#pragma unroll
            for (int k = 0; k < VecK; ++k)
            {
                pa[m * VecK + k] = MathWrapper<typename Details::TypeDetailsA>::mul2(pa[m * VecK + k], pb[k]);
            }
        }
    }
}

template <typename Details, int N, int K, bool EnableZero, bool ApplyAlphaInAdvance>
__device__ __forceinline__ void dequantize(void* w, void* quantized_w, void* scales, void* zeros, float alpha)
{
    using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
    using Type2 = typename MathWrapper<typename Details::TypeDetailsA>::Type2;
    using Converter = typename ConverterWrapper<Details>::Converter;
    static_assert(K % 2 == 0);
    static constexpr int VecK = K / 2;
#pragma unroll
    for (int n = 0; n < N; ++n)
    {
        Converter::convert<K>(reinterpret_cast<uint8_t*>(quantized_w) + n * K / Details::kElemsPerByteW,
            reinterpret_cast<Type*>(w) + n * K);

        if constexpr (EnableZero || ApplyAlphaInAdvance)
        {
            Type2 vec_scale, vec_zero;
            if constexpr (ApplyAlphaInAdvance)
            {
                Type scales_ = static_cast<float>(reinterpret_cast<half*>(scales)[n]) * alpha;
                vec_scale = MathWrapper<typename Details::TypeDetailsA>::to_vec2(scales_);
                vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(static_cast<Type>(0.f));
                if constexpr (EnableZero)
                {
                    vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(
                        static_cast<float>(reinterpret_cast<half*>(zeros)[n]) * alpha);
                }
            }
            else
            {
                vec_scale = MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(scales)[n]);
                vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(static_cast<Type>(0.f));
                if constexpr (EnableZero)
                {
                    vec_zero = MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(zeros)[n]);
                }
            }

#pragma unroll
            for (int k = 0; k < VecK; ++k)
            {
                reinterpret_cast<Type2*>(w)[n * VecK + k] = MathWrapper<typename Details::TypeDetailsA>::fma2(
                    reinterpret_cast<Type2*>(w)[n * VecK + k], vec_scale, vec_zero);
            }
        }
    }
}

template <typename Details, int K>
__device__ __forceinline__ void pack_to_vec2(void* dst, void* src, int n)
{
    using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
    typename Details::LayoutDetails::Mapper mapper;
    int n0 = n & ~0x1, n1 = n & 0x1;
    for (int k = 0; k < K; ++k)
    {
        int physical_idx = mapper(k);
        reinterpret_cast<Type*>(dst)[n0 * K + k * 2 + n1] = reinterpret_cast<Type*>(src)[physical_idx];
    }
}

template <typename Details, int M, int N, int K, bool EnableZero, bool ApplyAlphaInAdvance>
__device__ __forceinline__ void mma(void* acc, void* w_pack2, void* act, void* scale)
{
    using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
    using Type2 = typename MathWrapper<typename Details::TypeDetailsA>::Type2;
    static_assert(N % 2 == 0);
    static constexpr int VecN = N / 2;
#pragma unroll
    for (int m = 0; m < M; ++m)
    {
#pragma unroll
        for (int n = 0; n < VecN; ++n)
        {
            if constexpr (EnableZero || ApplyAlphaInAdvance)
            {
#pragma unroll
                for (int k = 0; k < K; ++k)
                {
                    reinterpret_cast<Type2*>(acc)[m * VecN + n] = MathWrapper<typename Details::TypeDetailsA>::fma2(
                        reinterpret_cast<Type2*>(w_pack2)[n * K + k],
                        MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(act)[m * K + k]),
                        reinterpret_cast<Type2*>(acc)[m * VecN + n]);
                }
            }
            else
            {
                Type2 local_acc{};
#pragma unroll
                for (int k = 0; k < K; ++k)
                {
                    local_acc = MathWrapper<typename Details::TypeDetailsA>::fma2(
                        reinterpret_cast<Type2*>(w_pack2)[n * K + k],
                        MathWrapper<typename Details::TypeDetailsA>::to_vec2(reinterpret_cast<Type*>(act)[m * K + k]),
                        local_acc);
                }
                reinterpret_cast<Type2*>(acc)[m * VecN + n] = MathWrapper<typename Details::TypeDetailsA>::fma2(
                    local_acc, reinterpret_cast<Type2*>(scale)[n], reinterpret_cast<Type2*>(acc)[m * VecN + n]);
            }
        }
    }
}

template <int Interleave, int ThreadsPerInterleavedTile, typename T>
__device__ __forceinline__ T warp_reduce_sum(T& val)
{
    val += __shfl_xor_sync(~0, val, 16);
    val += __shfl_xor_sync(~0, val, 8);
    if (Interleave != 2 && Interleave != 4)
        val += __shfl_xor_sync(~0, val, 4);
    if (Interleave != 4)
        val += __shfl_xor_sync(~0, val, 2);
    val += __shfl_xor_sync(~0, val, 1);
    return val;
}

template <typename Details, int CtaM, int CtaN, int Threads, bool EnableBias, bool ApplyAlphaInAdvance>
__device__ __forceinline__ void epilogue(void* out, int stride, void* tile_acc, void* bias, float alpha)
{
    using Type = typename MathWrapper<typename Details::TypeDetailsA>::Type;
    static constexpr int Interleave = Details::kInterleave;
    static constexpr int ThreadsPerInterleavedTile = Details::kThreadsPerInterleavedTile;
    static constexpr int WarpSize = Details::kWarpSize;
    static constexpr int WarpNum = Threads / WarpSize;
    static_assert(Threads % WarpSize == 0);
    __shared__ float shmem[CtaM * CtaN * Interleave * WarpNum];
    int tid = threadIdx.x;
    int warp_id = tid / WarpSize, lane_id = tid % WarpSize;
#pragma unroll
    for (int m = 0; m < CtaM; ++m)
    {
#pragma unroll
        for (int n = 0; n < CtaN; ++n)
        {
            float v = static_cast<float>(reinterpret_cast<Type*>(tile_acc)[m * CtaN + n]);
            v = warp_reduce_sum<Interleave, ThreadsPerInterleavedTile>(v);
            if (lane_id < Interleave * ThreadsPerInterleavedTile && lane_id % ThreadsPerInterleavedTile == 0)
            {
                shmem[warp_id * CtaM * CtaN * Interleave + m * CtaN * Interleave + n * Interleave
                    + lane_id / ThreadsPerInterleavedTile]
                    = v;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int ii = tid; ii < CtaM * CtaN * Interleave; ii += Threads)
    {
        int m = ii / (CtaN * Interleave), n = ii % (CtaN * Interleave);
        float val = 0.f, v_bias = 0.f;
        if constexpr (EnableBias)
        {
            v_bias = static_cast<float>(reinterpret_cast<Type*>(bias)[n]);
        }
#pragma unroll
        for (int jj = 0; jj < WarpNum; ++jj)
        {
            val += shmem[jj * CtaM * CtaN * Interleave + ii];
        }
        if constexpr (ApplyAlphaInAdvance)
        {
            reinterpret_cast<Type*>(out)[m * stride + n] = static_cast<Type>(val + v_bias);
        }
        else
        {
            reinterpret_cast<Type*>(out)[m * stride + n] = static_cast<Type>(alpha * val + v_bias);
        }
    }
}

template <int N, typename T>
__device__ __forceinline__ void fill(void* tile, T v)
{
#pragma unroll
    for (int ii = 0; ii < N; ++ii)
    {
        reinterpret_cast<T*>(tile)[ii] = v;
    }
}

template <bool Enable, typename TVec, int Strided, int Continuous, typename T>
class GMemIterator
{
public:
    __device__ __forceinline__ GMemIterator(T* addr, int offset, int step, int stride)
        : addr_(Enable ? (addr + offset) : nullptr)
        , step_(step)
        , stride_(stride)
    {
    }

    __device__ __forceinline__ void load(void* dst, int iter, int ii = 0)
    {
        if constexpr (Enable)
        {
#pragma unroll
            for (int jj = 0; jj < Continuous; ++jj)
            {
                reinterpret_cast<TVec*>(dst)[jj] = reinterpret_cast<TVec*>(addr_ + iter * step_ + ii * stride_)[jj];
            }
        }
    }

private:
    T* addr_;
    int step_;
    int stride_;
};

// --- kernel.h lines 29-133, instantiated (see the header comment and NOTES.md)
__global__ void kernel(half* act, uint8_t* weight, half* scales, half* ret)
{
    using Details = KernelDetails<FP16DetailsA, Int8DetailsW, ColumnMajor, false, 64>;
    static constexpr int CtaM = 2;
    static constexpr int CtaN = 8;
    static constexpr int Threads = 128;
    static constexpr int GroupSize = 0;
    static constexpr bool EnableActScale = false;
    static constexpr bool EnableZero = false;
    static constexpr bool EnableBias = false;
    static constexpr bool ApplyAlphaInAdvance = false;
    using TypeA = half;
    TypeA* act_scale = nullptr;
    TypeA* zeros = nullptr;
    TypeA* bias = nullptr;
    const float alpha = 1.f;
    const int m = 2;
    const int n = 16;
    const int k = 2048;

    // clang-format off
    // ArgType          ArgName          DataType               Shape                           Layout
    //
    // input            act              fp16/bf16              [m, k]                          RowMajor
    // input            act_scale        fp16/bf16              [1, k]                          RowMajor
    // input            weight           int4b/int8b            [k, n]                          ColumnMajor or ColumnMajorInterleaved
    // input            scales           fp16/bf16              [k / GroupSize, n] or [1, n]    RowMajor
    // input            zeros            fp16/bf16              [k / GroupSize, n] or [1, n]    RowMajor
    // input            bias             fp16/bf16              [1, n]                          RowMajor
    // output           out              fp16/bf16              [m, n]                          RowMajor
    // clang-format on
    using AccessTypeA = typename Details::AccessTypeA;
    using AccessTypeW = typename Details::AccessTypeW;

    static constexpr bool Mandatory = true;
    static constexpr int StepK = Details::kStepK;
    static constexpr int CtaK = StepK * Threads;
    static_assert(CtaN % 2 == 0);

    int const origin_k = k, interleaved_k = k * Details::kInterleave;

    int const tile_id_m = blockIdx.x, tile_id_n = blockIdx.y, tid = threadIdx.x;
    int const offset_m = tile_id_m * CtaM, interleaved_offset_n = tile_id_n * CtaN;
    int const real_offset_n = interleaved_offset_n * Details::kInterleave
        + ((tid * StepK / Details::LayoutDetails::kTileSize) % Details::kInterleave);
    int const real_offset_k
        = (tid * StepK / (Details::kInterleave * Details::LayoutDetails::kTileSize)) * Details::LayoutDetails::kTileSize
        + ((tid * StepK) % Details::LayoutDetails::kTileSize);

    bool constexpr scale_zero_ldg128 = Details::kInterleave == 1 && CtaN == 8;

    using AccessTypeScaleZero = std::conditional_t<scale_zero_ldg128, AccessTypeA, TypeA>;

    GMemIterator<Mandatory, AccessTypeA, CtaM, Details::kAccessNumA, TypeA> act_iterator(
        act, offset_m * origin_k + real_offset_k, CtaK / Details::kInterleave, origin_k);
    GMemIterator<EnableActScale, AccessTypeA, 1, Details::kAccessNumA, TypeA> act_scale_iterator(
        act_scale, real_offset_k, CtaK / Details::kInterleave, 0);
    GMemIterator<Mandatory, AccessTypeW, CtaN, Details::kAccessNumW, uint8_t> weight_iterator(weight,
        (interleaved_offset_n * interleaved_k + tid * StepK) / Details::kElemsPerByteW, CtaK / Details::kElemsPerByteW,
        interleaved_k / Details::kElemsPerByteW);
    GMemIterator<Mandatory, AccessTypeScaleZero, CtaN, 1, TypeA> scales_iterator(scales,
        (GroupSize != 0 ? real_offset_k / GroupSize * n : 0) + real_offset_n,
        (GroupSize != 0 ? CtaK / Details::kInterleave / GroupSize * n : 0), Details::kInterleave);
    GMemIterator<EnableZero, AccessTypeScaleZero, CtaN, 1, TypeA> zeros_iterator(zeros,
        (GroupSize != 0 ? real_offset_k / GroupSize * n : 0) + real_offset_n,
        (GroupSize != 0 ? CtaK / Details::kInterleave / GroupSize * n : 0), Details::kInterleave);

    ret += offset_m * n + tile_id_n * CtaN * Details::kInterleave;

    TypeA tile_acc[CtaM * CtaN];
    fill<CtaM * CtaN>(tile_acc, static_cast<TypeA>(0.f));

    for (int idx_k = tid * StepK, iter = 0; idx_k < interleaved_k; idx_k += CtaK, ++iter)
    {
        TypeA vec_act_scale[StepK];
        TypeA vec_scale[CtaN], vec_zero[CtaN];
        TypeA tile_a[StepK], tile_w[StepK], tile_w_pack2[CtaN * StepK];
        uint8_t tile_w_quantized[StepK / Details::kElemsPerByteW];
        {
            scales_iterator.load(vec_scale, iter);
            zeros_iterator.load(vec_zero, iter);
        }
        act_scale_iterator.load(vec_act_scale, iter);
#pragma unroll
        for (int i = 0; i < CtaN; ++i)
        {
            weight_iterator.load(tile_w_quantized, iter, i);
            dequantize<Details, 1, StepK, EnableZero, ApplyAlphaInAdvance>(
                tile_w, tile_w_quantized, vec_scale + i, vec_zero + i, alpha);
            pack_to_vec2<Details, StepK>(tile_w_pack2, tile_w, i);
        }
#pragma unroll
        for (int i = 0; i < CtaM; ++i)
        {
            act_iterator.load(tile_a, iter, i);
            apply_scale<Details, 1, StepK, EnableActScale>(tile_a, vec_act_scale);
            mma<Details, 1, CtaN, StepK, EnableZero, ApplyAlphaInAdvance>(
                tile_acc + i * CtaN, tile_w_pack2, tile_a, vec_scale);
        }
    }
    epilogue<Details, CtaM, CtaN, Threads, EnableBias, ApplyAlphaInAdvance>(ret, n, tile_acc, bias, alpha);
}
