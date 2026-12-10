// FBGEMM fbgemm_gpu/codegen/training/forward/embedding_forward_split_kernel_template.cu
// @ 8fb890967b91dbdf07ae75d9ddd26cce01fbb1d9, lines 560-868 (the kernel template) with the
// Jinja macros it expands (embedding_pool_or_store, load_and_accumulate, lines 282-549 and
// 65-139 respectively), rendered for the generated file
//   gen_embedding_forward_split_unweighted_codegen_cuda.cu
// (dense = False, weighted = False, nobag = False, vbe = False, ssd = False, is_gwd = False,
//  is_index_select = False, is_rocm = False), and instantiated as
//   split_embedding_codegen_forward_unweighted_kernel<
//       emb_t = float, cache_t = float, output_t = float, use_lxu_cache = false,
//       index_t = int32_t, kMaxVecsPerThread = 1, kSubwarpDivisor = 4>
// (CUDA build: FBGEMM_USE_SUBWARP_SHUFFLE defined, kWarpSize = 32, so kThreadGroupSize = 8;
//  the host dispatch picks this for max_D <= 32; pooling_mode = SUM).
// Helpers inlined at the same commit from:
//   include/fbgemm_gpu/embedding_common.h               (PoolingMode, PlacementType)
//   include/fbgemm_gpu/embedding_forward_template_helpers.cuh (SHFL_SYNC, kForwardMaxThreads)
//   include/fbgemm_gpu/utils/cuda_prelude.cuh            (DEVICE_INLINE, kFullWarpMask, shfl_sync)
//   include/fbgemm_gpu/utils/warp_size.h                 (kWarpSize, !USE_ROCM)
//   include/fbgemm_gpu/utils/tensor_accessor.h           (overflow_safe_int_t)
//   include/fbgemm_gpu/utils/fixed_divisor.cuh           (FixedDivisor)
//   include/fbgemm_gpu/utils/vec4.cuh                    (Vec4BaseT<float>, Vec4T<float>)
//   include/fbgemm_gpu/utils/weight_row.cuh              (dequantize_load, WeightRowAccessor)
// at::PackedTensorAccessor32/64 (PyTorch ATen, `namespace pta = at` without
// FBGEMM_GPU_MEMCHECK) are the classes of PyTorch @ 7c9dacc9, written out below (host-only members left out).
// See NOTES.md for every change.
//
// Host launch (embedding_forward_split_template.cu lines 805-850):
//   grid  = cap_grid_dim_x(cuda_calc_xblock_count(total_B, kForwardMaxThreads / kThreadGroupSize))
//         = ceil(4 / 64) = 1
//   block = dim3(kThreadGroupSize, kForwardMaxThreads / kThreadGroupSize) = dim3(8, 64),
//   written below as its 512 threads (the launch grammar states only a 1-D block), no dynamic
//   shared memory.
//
// T = 2 tables, B = 2: table 0 has 4 rows of D = 8, table 1 has 4 rows of D = 4.
// lemma: shape dev_weights 48
// lemma: shape uvm_weights 0
// lemma: shape lxu_cache_weights 0 0
// lemma: shape weights_placements 2
// lemma: shape weights_offsets 2
// lemma: shape D_offsets 3
// lemma: shape indices 14
// lemma: shape offsets 5
// lemma: shape lxu_cache_locations 0
// lemma: shape ret 2 12
// lemma: launch split_embedding_codegen_forward_unweighted_kernel grid 1 block 512

typedef signed char int8_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#define UINT32_C(c) c##U
#define UINT64_C(c) c##ULL
#include <cuda/std/type_traits>
#include <cuda/std/cstdlib>
namespace std { using namespace ::cuda::std; }

// --- PyTorch headeronly/ATen packed tensor accessors
#define C10_HOST_DEVICE __host__ __device__
#define C10_DEVICE __device__
#define C10_LIFETIMEBOUND
namespace c10 { class IntArrayRef; }
namespace torch { namespace headeronly {
template <typename T>
struct DefaultPtrTraits {
  using PtrType = T*;
};
template <typename T>
struct RestrictPtrTraits {
  using PtrType = T* __restrict__;
};
namespace detail {
template <
    class ArrayRefCls,
    typename T,
    size_t N,
    template <typename U> class PtrTraits = DefaultPtrTraits,
    typename index_t = int64_t>
class TensorAccessorBase {
 public:
  using PtrType = typename PtrTraits<T>::PtrType;

  C10_HOST_DEVICE TensorAccessorBase(
      PtrType data_,
      const index_t* sizes_ C10_LIFETIMEBOUND,
      const index_t* strides_ C10_LIFETIMEBOUND)
      : data_(data_), sizes_(sizes_), strides_(strides_) {}
  C10_HOST_DEVICE index_t stride(index_t i) const {
    return strides_[i];
  }
  C10_HOST_DEVICE index_t size(index_t i) const {
    return sizes_[i];
  }
  C10_HOST_DEVICE PtrType data() {
    return data_;
  }
  C10_HOST_DEVICE const PtrType data() const {
    return data_;
  }

 protected:
  PtrType data_;
  const index_t* sizes_;
  const index_t* strides_;
};

template <
    class ArrayRefCls,
    typename T,
    size_t N,
    template <typename U> class PtrTraits = DefaultPtrTraits,
    typename index_t = int64_t>
class TensorAccessor
    : public TensorAccessorBase<ArrayRefCls, T, N, PtrTraits, index_t> {
 public:
  using PtrType = typename PtrTraits<T>::PtrType;

  C10_HOST_DEVICE TensorAccessor(
      PtrType data_,
      const index_t* sizes_ C10_LIFETIMEBOUND,
      const index_t* strides_ C10_LIFETIMEBOUND)
      : TensorAccessorBase<ArrayRefCls, T, N, PtrTraits, index_t>(
            data_,
            sizes_,
            strides_) {}

  C10_HOST_DEVICE TensorAccessor<ArrayRefCls, T, N - 1, PtrTraits, index_t>
  operator[](index_t i) {
    return TensorAccessor<ArrayRefCls, T, N - 1, PtrTraits, index_t>(
        this->data_ + this->strides_[0] * i,
        this->sizes_ + 1,
        this->strides_ + 1);
  }

  C10_HOST_DEVICE const TensorAccessor<
      ArrayRefCls,
      T,
      N - 1,
      PtrTraits,
      index_t>
  operator[](index_t i) const {
    return TensorAccessor<ArrayRefCls, T, N - 1, PtrTraits, index_t>(
        this->data_ + this->strides_[0] * i,
        this->sizes_ + 1,
        this->strides_ + 1);
  }
};

template <
    class ArrayRefCls,
    typename T,
    template <typename U> class PtrTraits,
    typename index_t>
class TensorAccessor<ArrayRefCls, T, 1, PtrTraits, index_t>
    : public TensorAccessorBase<ArrayRefCls, T, 1, PtrTraits, index_t> {
 public:
  using PtrType = typename PtrTraits<T>::PtrType;

  C10_HOST_DEVICE TensorAccessor(
      PtrType data_,
      const index_t* sizes_ C10_LIFETIMEBOUND,
      const index_t* strides_ C10_LIFETIMEBOUND)
      : TensorAccessorBase<ArrayRefCls, T, 1, PtrTraits, index_t>(
            data_,
            sizes_,
            strides_) {}
  C10_HOST_DEVICE T& operator[](index_t i) {
    return this->data_[this->strides_[0] * i];
  }
  C10_HOST_DEVICE const T& operator[](index_t i) const {
    return this->data_[this->strides_[0] * i];
  }
};

template <
    typename IndexBoundsCheck,
    typename T,
    size_t N,
    template <typename U> class PtrTraits = DefaultPtrTraits,
    typename index_t = int64_t>
class GenericPackedTensorAccessorBase {
 public:
  using PtrType = typename PtrTraits<T>::PtrType;

  C10_HOST_DEVICE index_t stride(index_t i) const {
    return strides_[i];
  }
  C10_HOST_DEVICE index_t size(index_t i) const {
    return sizes_[i];
  }
  C10_HOST_DEVICE PtrType data() {
    return data_;
  }
  C10_HOST_DEVICE const PtrType data() const {
    return data_;
  }

 protected:
  PtrType data_;
  index_t sizes_[N];
  index_t strides_[N];
};

template <
    typename ItemAccessor,
    typename IndexBoundsCheck,
    typename T,
    size_t N,
    template <typename U> class PtrTraits = DefaultPtrTraits,
    typename index_t = int64_t>
class GenericPackedTensorAccessor : public GenericPackedTensorAccessorBase<
                                        IndexBoundsCheck,
                                        T,
                                        N,
                                        PtrTraits,
                                        index_t> {
 public:
  using PtrType = typename PtrTraits<T>::PtrType;

  C10_DEVICE ItemAccessor operator[](index_t i) {
    index_t* new_sizes = this->sizes_ + 1;
    index_t* new_strides = this->strides_ + 1;
    return ItemAccessor(
        this->data_ + this->strides_[0] * i, new_sizes, new_strides);
  }

  C10_DEVICE const ItemAccessor operator[](index_t i) const {
    const index_t* new_sizes = this->sizes_ + 1;
    const index_t* new_strides = this->strides_ + 1;
    return ItemAccessor(
        this->data_ + this->strides_[0] * i, new_sizes, new_strides);
  }
};

template <
    typename ItemAccessor,
    typename IndexBoundsCheck,
    typename T,
    template <typename U> class PtrTraits,
    typename index_t>
class GenericPackedTensorAccessor<
    ItemAccessor,
    IndexBoundsCheck,
    T,
    1,
    PtrTraits,
    index_t>
    : public GenericPackedTensorAccessorBase<
          IndexBoundsCheck,
          T,
          1,
          PtrTraits,
          index_t> {
 public:
  using PtrType = typename PtrTraits<T>::PtrType;

  C10_DEVICE T& operator[](index_t i) {
    return this->data_[this->strides_[0] * i];
  }
  C10_DEVICE const T& operator[](index_t i) const {
    return this->data_[this->strides_[0] * i];
  }
};
} // namespace detail
}} // namespace torch::headeronly

namespace at {
using torch::headeronly::DefaultPtrTraits;
using torch::headeronly::RestrictPtrTraits;

template<typename T, size_t N, template <typename U> class PtrTraits = DefaultPtrTraits, typename index_t = int64_t>
using TensorAccessor = torch::headeronly::detail::TensorAccessor<c10::IntArrayRef, T, N, PtrTraits, index_t>;

namespace detail {
template <size_t N, typename index_t>
struct IndexBoundsCheck;
}  // namespace detail

template<typename T, size_t N, template <typename U> class PtrTraits = DefaultPtrTraits, typename index_t = int64_t>
using GenericPackedTensorAccessor = torch::headeronly::detail::GenericPackedTensorAccessor<TensorAccessor<T, N-1, PtrTraits, index_t>, detail::IndexBoundsCheck<N, index_t>, T, N, PtrTraits, index_t>;

template <typename T, size_t N, template <typename U> class PtrTraits = DefaultPtrTraits>
using PackedTensorAccessor32 = GenericPackedTensorAccessor<T, N, PtrTraits, int32_t>;

template <typename T, size_t N, template <typename U> class PtrTraits = DefaultPtrTraits>
using PackedTensorAccessor64 = GenericPackedTensorAccessor<T, N, PtrTraits, int64_t>;
} // namespace at
namespace pta = at;

// --- include/fbgemm_gpu/utils/cuda_prelude.cuh (!USE_ROCM) -----------------------------------
#define DEVICE_INLINE __device__ inline __attribute__((always_inline))

// --- include/fbgemm_gpu/utils/warp_size.h (!USE_ROCM) ----------------------------------------
[[maybe_unused]] static constexpr int32_t kWarpSize = 32;

// --- include/fbgemm_gpu/utils/tensor_accessor.h ----------------------------------------------
using overflow_safe_int_t = int64_t;

// --- include/fbgemm_gpu/embedding_forward_template_helpers.cuh --------------------------------
#define SHFL_SYNC(val, srcLane) \
  shfl_sync(val, srcLane, kThreadGroupSize, shfl_sync_mask)

constexpr int32_t kCacheLocationMissing = -1;
constexpr size_t kForwardMaxThreads = 512;

namespace fbgemm_gpu {

// --- include/fbgemm_gpu/embedding_common.h ---------------------------------------------------
enum class PoolingMode : uint8_t { SUM = 0, MEAN = 1, NONE = 2 };

// Keep in sync with EmbeddingLocation in split_table_batched_embeddings_ops.py
enum class PlacementType : uint8_t {
  DEVICE = 0,
  MANAGED = 1,
  MANAGED_CACHING = 2,
  HOST = 3,
};

// --- include/fbgemm_gpu/utils/cuda_prelude.cuh (!USE_ROCM, T = int64_t) ----------------------
static constexpr uint32_t kFullWarpMask = 0xff'ff'ff'ffu;

DEVICE_INLINE int64_t shfl_sync(
    const int64_t val,
    int srcLane = 0,
    int width = kWarpSize,
    [[maybe_unused]] unsigned shfl_sync_mask =
        static_cast<unsigned>(kFullWarpMask)) {
  return __shfl_sync(shfl_sync_mask, val, srcLane, width);
}

// --- include/fbgemm_gpu/utils/fixed_divisor.cuh ----------------------------------------------
class FixedDivisor {
 public:
  explicit __host__ __device__ FixedDivisor(const int32_t d) : d_(d) {
    CalcSignedMagic();
  }

  /// Calculates `q = n / d`.
  DEVICE_INLINE int32_t Div(const int32_t n) const {
    // In lieu of a mulhi instruction being available, perform the
    // work in uint64
    return (int32_t)((magic_ * (uint64_t)n) >> shift_);
  }

  /// Calculates `r = n % d`.
  DEVICE_INLINE int32_t Mod(const int32_t n) const {
    return n - d_ * Div(n);
  }

  /// Calculates `q = n / d` and `r = n % d` together.
  DEVICE_INLINE void DivMod(const int32_t n, int32_t* q, int32_t* r) const {
    *q = Div(n);
    *r = n - d_ * *q;
  }
  DEVICE_INLINE int32_t D() const {
    return d_;
  }

 private:
  // Calculates magic multiplicative value and shift amount for calculating `q =
  // n / d` for signed 32-bit integers.
  // Implementation taken from Hacker's Delight section 10.
  __host__ __device__ void CalcSignedMagic() {
    if (d_ == 1) {
      magic_ = UINT64_C(0x1) << 32;
      shift_ = 32;
      return;
    }

    const uint32_t two31 = UINT32_C(0x80000000);
    const uint32_t ad = std::abs(d_);
    const uint32_t t = two31 + ((uint32_t)d_ >> 31);
    const uint32_t anc = t - 1 - t % ad; // Absolute value of nc.
    uint32_t p = 31; // Init. p.
    uint32_t q1 = two31 / anc; // Init. q1 = 2**p/|nc|.
    uint32_t r1 = two31 - q1 * anc; // Init. r1 = rem(2**p, |nc|).
    uint32_t q2 = two31 / ad; // Init. q2 = 2**p/|d|.
    uint32_t r2 = two31 - q2 * ad; // Init. r2 = rem(2**p, |d|).
    uint32_t delta = 0;
    do {
      ++p;
      q1 <<= 1; // Update q1 = 2**p/|nc|.
      r1 <<= 1; // Update r1 = rem(2**p, |nc|).
      if (r1 >= anc) { // (Must be an unsigned comparison here).
        ++q1;
        r1 -= anc;
      }
      q2 <<= 1; // Update q2 = 2**p/|d|.
      r2 <<= 1; // Update r2 = rem(2**p, |d|).
      if (r2 >= ad) { // (Must be an unsigned comparison here).
        ++q2;
        r2 -= ad;
      }
      delta = ad - r2;
    } while (q1 < delta || (q1 == delta && r1 == 0));
    int32_t magic = q2 + 1;
    if (d_ < 0) {
      magic = -magic;
    }
    shift_ = p;
    magic_ = (uint64_t)(uint32_t)magic;
  }
  int32_t d_ = 1;
  uint64_t magic_;
  int shift_;
};

// --- include/fbgemm_gpu/utils/vec4.cuh (T = float) -------------------------------------------
template <typename T>
struct Vec4T {};

// Customized 4-element vector data types (with element type Half, or float).
template <typename T>
struct Vec4BaseT {
  float4 acc;

  DEVICE_INLINE Vec4BaseT() {
    acc.x = 0;
    acc.y = 0;
    acc.z = 0;
    acc.w = 0;
  }

  // kAligned selects the packed BF16 store. Other output types retain their
  // existing store implementations so generic call sites can use one API.
  template <bool kAligned = false, typename OutputT>
  DEVICE_INLINE void store(OutputT* output) const {
    static_cast<const Vec4T<T>*>(this)->store(output);
  }
};

template <>
struct Vec4T<float> : public Vec4BaseT<float> {
  using Vec4BaseT<float>::store;

  DEVICE_INLINE Vec4T() {}

  DEVICE_INLINE Vec4T(const float* p) {
    load(p);
  }

  DEVICE_INLINE void load(const float* p) {
    acc = *((const float4*)p);
  }

  DEVICE_INLINE void store(float* p) const {
    *((float4*)p) = acc;
  }

  // this <- this + a
  DEVICE_INLINE void add_(const Vec4T<float>& a) {
    acc.x += a.acc.x;
    acc.y += a.acc.y;
    acc.z += a.acc.z;
    acc.w += a.acc.w;
  }

  // this <- this * scale
  DEVICE_INLINE void mul_(float scale) {
    acc.x *= scale;
    acc.y *= scale;
    acc.z *= scale;
    acc.w *= scale;
  }
};

// --- include/fbgemm_gpu/utils/weight_row.cuh (dst_t = float, src_t = float) ------------------
DEVICE_INLINE Vec4T<float> dequantize_load(
    const float* value,
    const float2 qparams [[maybe_unused]]) {
  return Vec4T<float>(value);
}

// row_t = float, reg_t = float
class WeightRowAccessor {
  // The pointer to the row of weights in the table
  const float* const row_;

  // The number of elements per table row.
  //
  // This is NOT necessarily equivalent to the row stride D_emb, as there may
  // be quantization parameters and optimizer states packed into the back of
  // the row.
  //
  // dim_ is presumed to be a multiple of 4, since it loads data into Vec4T
  // for max register occupancy.
  const uint32_t dim_;

  // [OPTIONAL] The quantization parameters for the row.  If the row type is
  // not uint8_t, i.e. not quantized, then it is set to (0.0f, 0.0f).
  float2 qparams_ = make_float2(0.0f, 0.0f);

 public:
  DEVICE_INLINE
  WeightRowAccessor(const float* const row, const uint32_t dim)
      : row_(row), dim_(dim) {
  }

  DEVICE_INLINE Vec4T<float> load(const int32_t d) const {
    return dequantize_load(row_ + d, qparams_);
  }
};

} // namespace fbgemm_gpu

using namespace fbgemm_gpu;

// --- the kernel ------------------------------------------------------------------------------
__launch_bounds__(kForwardMaxThreads) __global__ void
split_embedding_codegen_forward_unweighted_kernel(
    const pta::PackedTensorAccessor64<float, 1, at::RestrictPtrTraits> dev_weights,
    const pta::PackedTensorAccessor64<float, 1, at::RestrictPtrTraits> uvm_weights,
    const pta::PackedTensorAccessor64<float, 2, at::RestrictPtrTraits> lxu_cache_weights,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> weights_placements,
    const pta::PackedTensorAccessor32<int64_t, 1, at::RestrictPtrTraits> weights_offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> D_offsets,
    FixedDivisor fd_B,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> indices,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> offsets,
    const pta::PackedTensorAccessor32<int32_t, 1, at::RestrictPtrTraits> lxu_cache_locations,
    /*
      NOTE: We pass in `lxu_cache_conflict_misses =
      uvm_cache_stats[uvm_cache_stats_index::num_conflict_unique_misses]` as a
      run-time argument here instead of passing the cache miss rate as a
      compile-time argument, because `lxu_cache_conflict_misses` is only
      available on the GPU, and invoking a templatized kernel with the cache
      miss rate as a template argument requires this information to first be
      passed back to the host, which is an expensive operation.
    */
    const int32_t* lxu_cache_conflict_misses,
    // If 2D, shape is [B][total_D]
    pta::PackedTensorAccessor64<float, 2, at::RestrictPtrTraits> ret
    ) {
    const int64_t pooling_mode = 0;
// kThreadGroupSize derived per-arch from the device-pass kWarpSize.
// The template's mangled name carries kSubwarpDivisor, not kThreadGroupSize.
constexpr int32_t kMaxVecsPerThreadInt =
    static_cast<int32_t>(1);
constexpr int32_t kThreadGroupSize =
    static_cast<int32_t>(kWarpSize / 4);
const int32_t threadIdxX = static_cast<int32_t>(threadIdx.x);
// shfl_sync_mask is implicitly used by SHFL_SYNC
    const unsigned int shfl_sync_mask =
        ((1L << kThreadGroupSize) - 1) <<
        (threadIdx.y % (kWarpSize / kThreadGroupSize) * kThreadGroupSize);

    // Elements are processed 4 at a time through fbgemm_gpu::Vec4 (CUDA float4, 16 bytes)
    constexpr int VEC_WIDTH = 4;

    // Determine the linearized warp ID, and exit early if needed
    const auto total_B = offsets.size(0) - 1;
    // Since we place a limit on the grid size, we need to perform grid-striding
    for (auto b_t = blockIdx.x * blockDim.y + threadIdx.y;
         b_t < static_cast<uint32_t>(total_B);
         b_t += blockDim.y * gridDim.x) {

    // Determine the Table and Training Example IDs
    int32_t t;  // Table ID
    int32_t b;  // Training Example ID
    fd_B.DivMod(static_cast<int32_t>(b_t), &t, &b);

    // Determine the number of indices Vec4(pooling factor) to look up within the bag
    overflow_safe_int_t indices_start = offsets[b_t];
    int32_t L = offsets[b_t + 1] - indices_start;

    // Get the offsets of the embedding dimensions of the tables and determine D
    const auto D_start = D_offsets[t];
    const auto D_end = D_offsets[t + 1];
    const auto D = D_end - D_start;

    // From the Table ID, fetch its weight tensor offset, locate that position
    // in the input weights tensor, and set the weights table pointer
    const auto weights_offset = weights_offsets[t];
    const float* __restrict__ weights;
    const auto placement = static_cast<PlacementType>(weights_placements[t]);
    if (placement == PlacementType::DEVICE) {
        weights = &dev_weights[weights_offset];
    } else {
        weights = &uvm_weights[weights_offset];
    }
    // D is computed in the bag case or provided as function arg in the nobag case
    // (nobag only supports the case where the embedding dimensions are the same for all tables)
    int32_t D_emb = D;

    // Determine if we're doing mean pooling
    const bool mean_pooling = static_cast<PoolingMode>(pooling_mode) == PoolingMode::MEAN;

    // Compute 1/L - this is used to compute the mean later on
    const float inv_L = (mean_pooling && L != 0) ? static_cast<float>(1.0) / L: static_cast<float>(1.0);

    // Set up the accumulator buffer
    Vec4T<float> accumulators[kMaxVecsPerThreadInt];

    {
        // If use_lxu_cache is false, then the cache conflict miss rate is
        // effectively 100%
    // Iterate over each kThreadGroupSize-sized subset of L indices in the bag
    for (int32_t l_start = 0; l_start < L; l_start += kThreadGroupSize) {
        // Determine the L index that this thread will load data from in cooperative load
        const auto l = l_start + threadIdxX;
        // Cooperatively load the indices
        const overflow_safe_int_t idx = l < L ? indices[indices_start + l] : 0;
        // If idx is loaded
        [[maybe_unused]] const auto offset_idx = idx * D_emb;
        // Iterate over kThreadGroupSize indices
        for (auto j = 0;
             j < kThreadGroupSize && l_start + j < L;
             ++j) {
            // Load index from thread j in the group
            [[maybe_unused]] auto offset_idx_j = SHFL_SYNC(offset_idx, j);

    const auto weights_row = WeightRowAccessor(
        &weights[offset_idx_j], // Load from the embedding table
        D);
    // Iterate over the row in the weights table, in 4-element strides
    #pragma unroll kMaxVecsPerThreadInt
    for (int32_t i = 0;
        i < kMaxVecsPerThreadInt &&
            (i * kThreadGroupSize + threadIdxX) * VEC_WIDTH < D;
        ++i) {
        // Load the slice of the weights
        const int32_t d =
            (i * kThreadGroupSize + threadIdxX) * VEC_WIDTH;
        const auto weights_slice = weights_row.load(d);
        // Accumulate the weights
        accumulators[i].add_(weights_slice);
    }
        }
    }

    }
    // If weight type is FP32/16
    {
        float* output_ = &ret[b][D_start];

        #pragma unroll kMaxVecsPerThreadInt
        for (int32_t i = 0;
             i < kMaxVecsPerThreadInt &&
                 (i * kThreadGroupSize + threadIdxX) * VEC_WIDTH < D;
             ++i) {
            // Compute the mean (for mean pooling) and store directly to memory as is
            accumulators[i].mul_(inv_L);
            int32_t d =
                (i * kThreadGroupSize + threadIdxX) * VEC_WIDTH;
            accumulators[i].template store<true>(output_ + d);
        }

    }
    } // for b_t
}
