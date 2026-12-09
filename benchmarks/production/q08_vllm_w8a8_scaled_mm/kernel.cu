// vLLM @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc
//   csrc/quantization/w8a8/cutlass/scaled_mm_c2x.cuh lines 40-96 (vllm::cutlass_2x_gemm: the kernel type
//   KernelType = enable_sm80_to_sm89<DefaultGemmWithVisitor<...>::GemmKernel>), launched by
//   cutlass_gemm_caller (same file, lines 98-167) through cutlass::gemm::device::GemmUniversalAdapter.
//   The file holds no device code itself: the kernel that runs is CUTLASS's
//     Kernel2<enable_sm80_to_sm89<GemmWithEpilogueVisitorStreamk<Mma, Epilogue, ThreadblockSwizzleStreamK>>>
//   from NVIDIA CUTLASS v4.7.1 (the CUTLASS_REVISION that vLLM's CMakeLists.txt pins at this commit):
//     include/cutlass/device_kernel.h lines 89-101 (Kernel2)
//     include/cutlass/gemm/kernel/gemm_universal_with_visitor_streamk.h lines 57-887
//     include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h lines 62-794 (device members)
//     include/cutlass/barrier.h lines 50-56, 81-213 (Barrier = GenericBarrier<SyncthreadsSync>)
//   and vLLM's csrc/cutlass_extensions/common.hpp lines 61-74 (enable_sm80_to_sm89).
//   Launched by include/cutlass/gemm/device/gemm_universal_base.h line 462:
//     Kernel2<GemmKernel><<<grid, block, kSharedStorageSize, stream>>>(params_);
//
// Instantiation (cutlass_scaled_mm_sm80 -> ScaledEpilogue (no bias) -> out fp16 ->
//   cutlass_gemm_sm80_dispatch, M = 16 so mp2 = 16 -> sm80_config_M16):
//   cutlass_2x_gemm<cutlass::arch::Sm80, enable_sm80_to_sm89, int8_t, cutlass::half_t,
//     c2x::ScaledEpilogue, GemmShape<16, 64, 128>, GemmShape<16, 64, 64>, GemmShape<16, 8, 32>, 5>
//   ElementAcc int32_t, OpMultiplyAddSaturate, OpClassTensorOp, A RowMajor / B ColumnMajor, AlignmentAB 16,
//   AlignmentCD 4, ThreadblockSwizzleStreamK, 5 main-loop stages, 1 epilogue stage.
//   Warp count 1 x 1 x 2, so kThreadCount = 64. Mode kGemmSplitKParallel, batch_count 1 (as vLLM passes):
//   the swizzle uses stream-K only in kGemm mode, so every block is a data-parallel block.
//   Problem M = 16, N = 128, K = 256, lda = 256, ldb = 256, ldc = ldd = 128, a_scales per token (numel 16),
//   b_scales per channel (numel 128).
// The threadblock main loop (MmaMultistage), the epilogue (EpilogueWithVisitorCallbacks with the
// ScaledEpilogue visitor tree) and BlockStripedReduce are CUTLASS library components: they stay calls, with
// minimal declarations below (not upstream code; blockers). See NOTES.md for every change.
//
// lemma: shape a 16 256
// lemma: shape b 128 256
// lemma: shape a_scales 16 1
// lemma: shape b_scales 1 128
// lemma: shape ret 16 128
// lemma: launch Kernel2 grid 2 block 64
//
// Upstream launch: grid dim3(2, 1, 1) (ThreadblockSwizzleStreamK::get_grid_dims: dp_blocks = 2 output tiles,
// no sk / reduction blocks, batch_count 1), block dim3(64, 1, 1) (kThreadCount = 32 * 2 warps), dynamic
// shared memory kSharedStorageSize = sizeof(SharedStorage) = 51200 bytes (the main loop: 5 stages of a
// 16 x 128 int8 A tile and a 128 x 64 int8 B tile; vLLM states 51200 bytes for this config). The lemma
// launch line has no field for dynamic shared memory.

#include <cstdint>
#include <cuda_fp16.h>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations of CuTe / CUTLASS library types (not upstream code; blocker: library calls left opaque)
// ---------------------------------------------------------------------------------------------------
namespace cute {
// cute::Shape<int32_t, int32_t, int32_t> (a cute::tuple). Only what Params needs.
template <class T0, class T1, class T2>
struct Shape {
  T0 _0;
  T1 _1;
  T2 _2;
};
}  // namespace cute

namespace cutlass {

// cutlass::half_t (half.h) is a struct holding one __half.
using half_t = __half;

// cutlass::Array<T, N> (array.h): only the member the kernel calls.
template <typename T, int N, bool RegisterSized = true>
class Array {
 public:
  T storage[N];
  __device__ __host__ void clear();
};

template <int Rank_, typename Index_ = int>
struct Coord {
  static int const kRank = Rank_;
  using Index = Index_;
  Index idx[kRank];
  __forceinline__ __device__ __host__ explicit Coord(Index value = Index(0)) {
    for (int i = 0; i < kRank; ++i) {
      idx[i] = value;
    }
  }
  __forceinline__ __device__ __host__ Coord(Index const (&_idx)[kRank]) {
    for (int i = 0; i < kRank; ++i) {
      idx[i] = _idx[i];
    }
  }
  __forceinline__ __device__ __host__ Index & at(int dim) { return idx[dim]; }
  __forceinline__ __device__ __host__ Index const& at(int dim) const { return idx[dim]; }
};

template <typename T>
__forceinline__ __device__ __host__
Coord<2, T> make_Coord(T _0, T _1) {
  T values[2] = {_0, _1};
  return Coord<2, T>(values);
}

template <typename T>
__forceinline__ __device__ __host__
Coord<3, T> make_Coord(T _0, T _1, T _2) {
  T values[3] = {_0, _1, _2};
  return Coord<3, T>(values);
}

struct MatrixCoord : public Coord<2, int> {
  typedef int Index;
  typedef Coord<2, Index> Base;
  static int const kRow = 0;
  static int const kColumn = 1;
  __forceinline__ __device__ __host__ MatrixCoord() { }
  __forceinline__ __device__ __host__ MatrixCoord(Coord<2, Index> const &coord): Base(coord) { }
  __forceinline__ __device__ __host__ MatrixCoord(Index row, Index column): Base(make_Coord(row, column)) { }
  __forceinline__ __device__ __host__ Index const & row() const { return this->at(kRow); }
  __forceinline__ __device__ __host__ Index const & column() const { return this->at(kColumn); }
};

namespace layout {
class RowMajor {
 public:
  __device__ __host__ RowMajor(int64_t ldm);
};
class ColumnMajor {
 public:
  __device__ __host__ ColumnMajor(int64_t ldm);
};
}  // namespace layout

namespace gemm {

enum class GemmUniversalMode {
  kGemm,
  kGemmSplitKParallel,
  kBatched,
  kArray,
  kGrouped,
  kInvalid
};

struct GemmCoord : public Coord<3, int> {
  typedef int Index;
  typedef Coord<3, Index> Base;
  static int const kM = 0;
  static int const kN = 1;
  static int const kK = 2;
  __forceinline__ __device__ __host__ GemmCoord() { }
  __forceinline__ __device__ __host__ GemmCoord(Index m, Index n, Index k): Base(make_Coord(m, n, k)) { }
  __forceinline__ __device__ __host__ Index const&  m() const { return this->at(kM); }
  __forceinline__ __device__ __host__ Index & m() { return this->at(kM); }
  __forceinline__ __device__ __host__ Index const&  n() const { return this->at(kN); }
  __forceinline__ __device__ __host__ Index & n() { return this->at(kN); }
  __forceinline__ __device__ __host__ Index const&  k() const { return this->at(kK); }
  __forceinline__ __device__ __host__ Index & k() { return this->at(kK); }
};

namespace threadblock {

// cutlass::gemm::threadblock::MmaMultistage<GemmShape<16, 64, 128>,
//   PredicatedTileAccessIterator<MatrixShape<16, 128>, int8_t, layout::RowMajor, 1, ..., AlignedArray<int8_t, 16>>,
//   RegularTileAccessIterator<..., RowMajorTensorOpMultiplicandCrosswise<8, 128>, ...>, cp.async (CacheOpAlways),
//   PredicatedTileAccessIterator<MatrixShape<128, 64>, int8_t, layout::ColumnMajor, 0, ..., AlignedArray<int8_t, 16>>,
//   RegularTileAccessIterator<..., ColumnMajorTensorOpMultiplicandCrosswise<8, 128>, ...>, cp.async,
//   int32_t, layout::RowMajor,
//   MmaPolicy<MmaTensorOp<GemmShape<16, 64, 64>, int8_t, ..., int8_t, ..., int32_t, layout::RowMajor,
//     Mma<GemmShape<16, 8, 32>, 32, int8_t, RowMajor, int8_t, ColumnMajor, int32_t, RowMajor,
//         arch::OpMultiplyAddSaturate>>, MatrixShape<0, 0>, MatrixShape<0, 0>, 2>, 5 stages>
// (built by DefaultGemmUniversal -> DefaultGemm -> DefaultMma -> DefaultMmaCore<..., OpClassTensorOp, 5>). Opaque.
class MmaMultistage_s8_tensorop_16x64x128_16x64x64_5stage {
 public:
  struct Shape {
    static int const kM = 16;
    static int const kN = 64;
    static int const kK = 128;
  };
  class IteratorA {
   public:
    class Params {
     public:
      __device__ __host__ Params();
      __device__ __host__ Params(layout::RowMajor const &layout);
    };
    __device__ IteratorA(Params const &params, int8_t *pointer, MatrixCoord extent, int thread_id,
                         MatrixCoord const &threadblock_offset);
  };
  class IteratorB {
   public:
    class Params {
     public:
      __device__ __host__ Params();
      __device__ __host__ Params(layout::ColumnMajor const &layout);
    };
    __device__ IteratorB(Params const &params, int8_t *pointer, MatrixCoord extent, int thread_id,
                         MatrixCoord const &threadblock_offset);
  };
  // Warp tile 16 x 64 of int32 over 32 lanes.
  using FragmentC = Array<int32_t, 32>;
  // MmaBase::SharedStorage: AlignedBuffer<int8_t, 16 * (128 * 5)> operand_A;
  //                         AlignedBuffer<int8_t, (128 * 5) * 64> operand_B;
  class SharedStorage {
   public:
    int8_t operand_A[10240];
    int8_t operand_B[40960];
  };
  __device__ MmaMultistage_s8_tensorop_16x64x128_16x64x64_5stage(SharedStorage &shared_storage, int thread_idx,
                                                                  int warp_idx, int lane_idx);
  __device__ void operator()(int gemm_k_iterations, FragmentC &accum, IteratorA iterator_A,
                             IteratorB iterator_B, FragmentC const &src_accum);
};

}  // namespace threadblock
}  // namespace gemm

namespace epilogue {
namespace threadblock {

// The fusion callbacks: Sm80EVT<VisitorAuxStore<OutputTileThreadLayout<GemmShape<16, 64, 128>,
//   GemmShape<16, 64, 64>, float, 4, 1>, half_t, round_to_nearest, Stride<int64_t, Int<1>, Int<0>>>,
//   Sm80EVT<VisitorCompute<multiplies, half_t, float, round_to_nearest>,
//     VisitorColOrScalarBroadcast<..., float, Stride<Int<1>, Int<0>, Int<0>>>,          (a_scales)
//     Sm80EVT<VisitorCompute<multiplies, float, float, round_to_nearest>,
//       VisitorRowOrScalarBroadcast<..., float, Stride<Int<0>, Int<1>, Int<0>>>,        (b_scales)
//       VisitorAccFetch>>>
// i.e. out[m, n] = half(a_scales[m or 0] * (b_scales[n or 0] * float(acc[m, n]))). Opaque.
class ScaledEpilogueFusionCallbacks_f16 {
 public:
  // Sm80EVT<...>::Arguments, built in cutlass_gemm_caller as
  //   EVTD::Arguments{ EVTCompute::Arguments{ a_args{ptr, row/col broadcast},
  //                      EVTCompute0::Arguments{ b_args{ptr, broadcast}, {}, {} }, {} },
  //                    D::Arguments{ c_ptr, c_stride{ldc, 1, 0} } }
  struct Arguments {
    __device__ __host__ Arguments(float const *a_scales_ptr, bool a_col_broadcast,
                                  float const *b_scales_ptr, bool b_row_broadcast,
                                  half_t *d_ptr, int64_t ldc);
  };
  struct Params {
    __device__ __host__ Params();
  };
  struct SharedStorage { };
  __device__ __host__ static Params to_underlying_arguments(gemm::GemmCoord problem_size,
                                                            Arguments const &args, void *workspace);
};

// cutlass::epilogue::threadblock::EpilogueWithVisitorCallbacks<
//   DefaultEpilogueTensorOp<GemmShape<16, 64, 128>, MmaTensorOp<GemmShape<16, 64, 64>, ...>, 2,
//     LinearCombination<half_t, 4, int32_t, float>, 4>::Epilogue,
//   ScaledEpilogueFusionCallbacks_f16, 1>. Opaque.
class EpilogueWithVisitorCallbacks_s8_16x64x128 {
 public:
  using FusionCallbacks = ScaledEpilogueFusionCallbacks_f16;
  struct OutputOp {
    using ElementAccumulator = int32_t;
    using Params = typename FusionCallbacks::Arguments;
  };
  using Params = typename FusionCallbacks::Params;
  class OutputTileIterator {
   public:
    using Element = half_t;
    using Layout = layout::RowMajor;
    class Params {
     public:
      __device__ __host__ Params();
      __device__ __host__ Params(layout::RowMajor const &layout);
    };
  };
  // EpilogueBaseStreamK::kAccumulatorFragments = AccumulatorFragmentIterator::Policy::kIterations
  //   = OperatorCount::kRow (16 / 16) * kIterationsPerInstruction (16 / 8) = 2
  static int const kAccumulatorFragments = 2;
  // SharedStorage { Base::SharedStorage acc_smem[1]; FusionCallbacks::SharedStorage callback_smem; }
  // (no larger than the main loop's 51200 bytes). Size not spelled out.
  class SharedStorage {
   public:
    int32_t acc_smem[1];
  };
  __device__ EpilogueWithVisitorCallbacks_s8_16x64x128(const Params &params_callbacks, SharedStorage &shared_storage,
                                                        int thread_idx, int warp_idx, int lane_idx);
  template <class ProblemShape>
  __device__ void reduce(int peer_idx_begin, int peer_idx_end, int reduce_fragment_idx, void *element_workspace,
                         cutlass::gemm::GemmCoord threadblock_tile_offset, ProblemShape problem_shape,
                         int thread_idx);
  template <class ProblemShape>
  __device__ void operator()(Array<int32_t, 32> const &accumulators,
                             cutlass::gemm::GemmCoord threadblock_tile_offset, ProblemShape problem_shape,
                             int thread_idx);
  // EpilogueBaseStreamK::share
  __device__ void share(int peer_idx, void *workspace_ptr, Array<int32_t, 32> const &accumulators,
                        bool started_tile);
};

}  // namespace threadblock
}  // namespace epilogue

// cutlass::BlockStripedReduce<64, Array<int32_t, 32>> (block_striped.h lines 196-219: BlockStriped load_add /
// store with plus<int>, reduce with atomic_add<int>). Opaque.
template <int BlockThreads, typename ArrayT>
struct BlockStripedReduce {
  __device__ static void load_add(ArrayT &data, ArrayT *ptr, int thread_idx);
  __device__ static void store(ArrayT *ptr, const ArrayT &data, int thread_idx);
  __device__ static void reduce(ArrayT *ptr, const ArrayT &data, int thread_idx);
};

}  // namespace cutlass

// ---------------------------------------------------------------------------------------------------
// Helpers inlined from CUTLASS v4.7.1 (bodies verbatim, instantiated)
// ---------------------------------------------------------------------------------------------------
namespace cutlass {

namespace arch {
// include/cutlass/arch/synclog.hpp (CUTLASS_ENABLE_SYNCLOG not defined: empty body)
__forceinline__ __device__
void synclog_print() {
}
}  // namespace arch

// include/cutlass/fast_math.h lines 324-446 (FastDivmod; __CUDA_ARCH__ defined: device branch;
// only the members the kernel uses)
struct FastDivmod {
  using value_div_type = int;
  using value_mod_type = int64_t;
  int32_t divisor = 1;
  uint32_t multiplier = 0u;
  uint32_t shift_right = 0u;

  // Find quotient and remainder using device-side intrinsics
  __forceinline__ __device__ __host__
  void fast_divmod(int& quotient, int& remainder, int dividend) const {

    // Use IMUL.HI if divisor != 1, else simply copy the source.
    quotient = (divisor != 1) ? __umulhi(dividend, multiplier) >> shift_right : dividend;

    // The remainder.
    remainder = dividend - (quotient * divisor);
  }

  /// Computes integer division and modulus using precomputed values. This is computationally
  /// inexpensive.
  __forceinline__ __device__ __host__
  void operator()(int &quotient, int &remainder, int dividend) const {
    fast_divmod(quotient, remainder, dividend);
  }

  /// Computes integer division using precomputed values. This is computationally
  /// inexpensive.
  __forceinline__ __device__ __host__
  int div(int dividend) const {
    int quotient, remainder;
    fast_divmod(quotient, remainder, dividend);
    return quotient;
  }

  /// Returns the divisor when cast to integer
  __forceinline__ __device__ __host__
  operator int() const { return divisor; }
};

namespace detail {

// include/cutlass/barrier.h lines 50-56
struct SyncthreadsSync {
  __forceinline__ __device__
  static void sync() {
    __syncthreads();
  }
};

} // namepspace detail

// include/cutlass/barrier.h lines 81-213 (Barrier = GenericBarrier<detail::SyncthreadsSync>, __CUDA_ARCH__ >= 700)
/// Group or CTA-wide semaphore for inter-CTA synchronization.
struct Barrier {

public:

  /// Flag type
  using T = int;

  /// Initial flag value
  static const T INIT = 0;

  using Sync = detail::SyncthreadsSync;

protected:

  /// Load flag, as a strong acquire operation (int specialization)
  __forceinline__ __device__
  static int ld_acquire(int *ptr)
  {
    int state = 0;

    /// SM70 and newer use memory consistency qualifiers

    // Acquire pattern using acquire modifier
    asm volatile ("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(ptr));

    return state;
  }


  /// Reduce into flag, with release pattern (int specialization)
  __forceinline__ __device__
  static void red_release(int *ptr, int val)
  {
    /// SM70 and newer use memory consistency qualifiers

    // Release pattern using acq_rel fence + relaxed modifier.  (The fence also releases data
    // that was weakly-written by other threads prior to the last syncthreads)
    asm volatile ("fence.acq_rel.gpu;\n");
    asm volatile ("red.relaxed.gpu.global.add.s32 [%0], %1;\n" : : "l"(ptr), "r"(val));
  }


public:

  /// Uses thread[0] to wait for at least the specified count of signals on the given flag counter
  __forceinline__ __device__
  static void wait_lt(void *lock_ptr, int thread_idx, int flag_idx, int count)
  {
    T *flag_ptr = reinterpret_cast<T*>(lock_ptr) + flag_idx;

    if (thread_idx == 0)
    {
        // Spin-loop
        #pragma unroll 1
        while(ld_acquire(flag_ptr) < count) {}
    }

    Sync::sync();
  }

  /// Uses thread[0] to wait for at least the specified count of signals on the given flag counter
  __forceinline__ __device__
  static void wait_eq(void *lock_ptr, int thread_idx, int flag_idx, T val = 1)
  {
    T *flag_ptr = reinterpret_cast<T*>(lock_ptr) + flag_idx;

    if (thread_idx == 0)
    {
        // Spin-loop
        #pragma unroll 1
        while(ld_acquire(flag_ptr) != val) {}
    }
    Sync::sync();
  }

  /// Uses thread[0] to wait for the specified count of signals on the given flag counter
  __forceinline__ __device__
  static void wait_eq_reset(void *lock_ptr, int thread_idx, int flag_idx, T val = 1) {
    T *flag_ptr = reinterpret_cast<T*>(lock_ptr) + flag_idx;

    if (thread_idx == 0)
    {
        // Spin-loop
        #pragma unroll 1
        while(atomicCAS(flag_ptr, val, 0) != val) {}
    }

    Sync::sync();
  }

  /// Increment the arrival count for a flag
  __forceinline__ __device__
  static void arrive_inc(void *lock_ptr, int thread_idx, int flag_idx, int val = 1)
  {
    T* flag_ptr = reinterpret_cast<T*>(lock_ptr) + flag_idx;

    Sync::sync();

    if (thread_idx == 0)
    {
      red_release(flag_ptr, val);
    }
  }


  /// Increment the arrival counts for a range of flags
  __forceinline__ __device__
  static void arrive_range_inc(void *lock_ptr, int thread_idx, int first_flag_idx, int count = 1, int val = 1)
  {
    int flag_idx = first_flag_idx + thread_idx;
    T* flag_ptr = reinterpret_cast<T*>(lock_ptr) + flag_idx;

    // Barrier to make sure all other threads in group have written their data
    Sync::sync();

    // Select threads increment their flags
    if (thread_idx < count) {
      red_release(flag_ptr, val);
    }
  }
};

namespace gemm {
namespace threadblock {

// include/cutlass/gemm/threadblock/index_remat.h lines 65-81
__forceinline__ __device__
int RematerializeBlockIdxX() {
  return blockIdx.x;
}

__forceinline__ __device__
int RematerializeBlockIdxY() {
  return blockIdx.y;
}

__forceinline__ __device__
int RematerializeBlockIdxZ() {
  return blockIdx.z;
}

// include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h lines 62-205, 637-792
// (data members, constants and the host+device / device-side interface; host-only members dropped)
/// Threadblock mapping control for GEMMs
struct ThreadblockSwizzleStreamK {

  /// Advertise StreamkFeature
  using StreamkFeature = void;

  /// Reduction strategy
  enum ReductionStrategy
  {
    kNone,      // Data-parallel strategy (no seams, fixup, etc.)

    kAtomic,    // Non-deterministic reduction of SK-block partials using atomic aggregation in L2

    kMixed,     // Deterministic reduction of SK-block partials employing either:
                //   (a) A separate wave of reduction thread blocks" (for scenarios with lots of
                //       SK-blocks per SK-tile)
                //   (b) Turnstile-ordered atomic aggregation in L2 (for scenarios with few
                //       SK-blocks per SK-tile)
  };

  static ReductionStrategy const kReductionStrategy = kMixed;


  //
  // Heuristics
  //

  /// Data-parallel wave-quantization efficiency threshold (above which we go data-parallel)
  static float constexpr kDpEfficiencyThreshold = 0.92f;

  /// Minimum number of MAC-iterations per streamk block
  static int const kMinItersPerSkBlock = 2;

  /// Height in CTAs of a grid rasterization cohort
  static int const kCohortCtasM = 8;

  /// Width in CTAs of a grid rasterization cohort
  static int const kCohortCtasN = 4;

  /// Number of CTAs per cohort
  static int const kCtasPerCohort = kCohortCtasN * kCohortCtasM;

  /// Cost-equivalent number of SM-iterations for fixup I/O
  static int const kFixupStartupIterEquiv = 10;
  static int const kFixupPeerIterEquiv = 3;


  //
  // Member state
  //


  /// The 3D value-extents of the GEMM computation volume (m,n,k)
  GemmCoord problem_size;

  /// Div/mod accelerators
  FastDivmod div_mod_tiled_shape_m;
  FastDivmod div_mod_tiled_shape_n;
  FastDivmod div_mod_tiled_cohort_shape_n;
  FastDivmod div_mod_iters_per_tile;

  /// Whether to perform cohort CTA rasterization
  bool cohort_raster;

  // Whether to pad and remap block indices
  bool remap_block_indices;

  /// CTA occupancy per SM
  int sm_occupancy;

  /// Number of SMs for dispatch heuristics to load-balance using Stream-K CTAs (wave size)
  int avail_sms;

  int dp_blocks;                            /// Number of data-parallel thread blocks in the grid
  int dp_first_wave_tiles;                  /// Number of output tiles each CTA in the first DP wave will produce

  /// Number of reduction blocks in the grid
  int reduction_blocks;

  int sk_waves;
  int sk_tiles;
  int sk_big_blocks_per_region;
  int sk_iters_per_region;

  /// Div/mod accelerators
  FastDivmod div_mod_sk_iters_per_normal_block;
  FastDivmod div_mod_sk_iters_per_big_block;
  FastDivmod div_mod_sk_iters_per_region;
  FastDivmod div_mod_sk_regions;                      //!! used in block map
  FastDivmod div_mod_sk_blocks_per_region;            //!! used in block map

  /// The batch count
  int batch_count;


  //
  // Host+device interface
  //

  /// Constructor
  ThreadblockSwizzleStreamK() = default;

  /// Returns the GEMM volume in thread block tiles
  __forceinline__ __device__ __host__
  GemmCoord tiled_shape() const
  {
    return GemmCoord(
        static_cast<int>(div_mod_tiled_shape_m),
        static_cast<int>(div_mod_tiled_shape_n),
        batch_count);
  }

  /// Number of iterations per output tile
  __forceinline__ __device__ __host__
  int iters_per_tile() const
  {
    return static_cast<int>(div_mod_iters_per_tile);
  }

  /// Number of iterations for normal SK-blocks
  __forceinline__ __device__ __host__
  int sk_iters_per_normal_block() const
  {
    return static_cast<int>(div_mod_sk_iters_per_normal_block);
  }

  /// Number of SK regions
  __forceinline__ __device__ __host__
  int sk_regions() const
  {
    return static_cast<int>(div_mod_sk_regions);
  }

  /// Number of SK blocks per region (splitting factor)
  __forceinline__ __device__ __host__
  int sk_blocks_per_region() const
  {
    return static_cast<int>(div_mod_sk_blocks_per_region);
  }


  //
  // Device-side interface
  //

  /// Obtains number of threadblocks per GEMM
  __forceinline__ __device__
  int device_num_blocks() const
  {
    return gridDim.x;
  }

  /// Obtains tile index for the given sk iteration
  __forceinline__ __device__
  int get_sk_tile_idx(int iter) const
  {
    int tile_idx = div_mod_iters_per_tile.div(iter);
    return tile_idx;
  }

  /// Obtains the batch index
  __forceinline__ __device__
  int get_batch_idx() const
  {
    return RematerializeBlockIdxZ();
  }

  /// Obtains the calling threadblock's tiled coordinates for the given tile index
  __forceinline__ __device__
  GemmCoord get_tile_offset(int tile_idx) const
  {
    int m, n;

    // row-major raster
    div_mod_tiled_shape_n(m, n, tile_idx);

    if (tiled_shape().m() < tiled_shape().n())
    {
      // column-major raster
      div_mod_tiled_shape_m(n, m, tile_idx);
    }

    if (cohort_raster)
    {
      // tiled cohort raster
      int cohort_tile_idx = tile_idx / kCtasPerCohort;
      int cohort_grid_m, cohort_grid_n;
      div_mod_tiled_cohort_shape_n(cohort_grid_m, cohort_grid_n, cohort_tile_idx);

      int block_idx_cohort = tile_idx % kCtasPerCohort;
      int block_cohort_m = block_idx_cohort / kCohortCtasN;
      int block_cohort_n = block_idx_cohort % kCohortCtasN;

      m = (cohort_grid_m * kCohortCtasM) + block_cohort_m;
      n = (cohort_grid_n * kCohortCtasN) + block_cohort_n;
    }

    return GemmCoord(m, n, get_batch_idx());
  }

  /// Obtains the calling threadblock's tiled coordinates for the given tile index (row-major rasterization)
  __forceinline__ __device__
  GemmCoord get_tile_offset_row_major(int tile_idx) const
  {
    // row-major raster
    int m, n;
    div_mod_tiled_shape_n(m, n, tile_idx);
    return GemmCoord(m, n, get_batch_idx());
  }

  /// Obtains calling threadblock's linear threadblock index
  __forceinline__ __device__
  int get_block_idx() const
  {
    int block_idx = RematerializeBlockIdxX();

    // Remap the block indices for the first two waves of thread blocks if
    // we have multi-occupancy and the grid constitutes four or more waves
    if (remap_block_indices && (block_idx < avail_sms * 2))
    {
      int dest_sm = block_idx / 2;
      int dest_wave = block_idx % 2;
      int remapped_block_idx = dest_sm + (dest_wave * avail_sms);
      block_idx = remapped_block_idx;
    }

    // Remap block indices to interleave SK regions to limit intra-region waiting
    if (block_idx < sk_regions() * sk_blocks_per_region())
    {
      int block_in_region;
      int region;
      div_mod_sk_regions(block_in_region, region, block_idx);
      block_idx = (region * sk_blocks_per_region()) + block_in_region;
    }

    return block_idx;
  }


  /// Obtains calling linear threadblock index of the first block to work on the given tile
  __forceinline__ __device__
  int get_sk_block_idx(int iter) const
  {
    int region_idx;
    int iter_in_region;
    div_mod_sk_iters_per_region(region_idx, iter_in_region, iter);

    int big_block_iters = (sk_big_blocks_per_region * sk_iters_per_normal_block()) + sk_big_blocks_per_region;   // number of iterations in the region's big blocks
    int normal_block_iters = iter_in_region - big_block_iters;                                                 // number of iterations in the region's normal blocks

    int big_block_idx_in_region = div_mod_sk_iters_per_big_block.div(iter_in_region);
    int normal_block_idx_in_region = sk_big_blocks_per_region + div_mod_sk_iters_per_normal_block.div(normal_block_iters);

    int block_idx_in_region = (big_block_idx_in_region < sk_big_blocks_per_region) ?
        big_block_idx_in_region :
        normal_block_idx_in_region;

    int owning_block_idx = (sk_blocks_per_region() * region_idx) + block_idx_in_region;

    return owning_block_idx;
  }

  /// Obtains iteration extends for the given SK block index
  __forceinline__ __device__
  void get_iter_extents(
      int sk_block_idx,
      int &block_iter_begin,
      int &block_iter_end) const
  {
    int region_idx;
    int block_idx_in_region;
    div_mod_sk_blocks_per_region(region_idx, block_idx_in_region, sk_block_idx);

    block_iter_begin = (region_idx * sk_iters_per_region) + (block_idx_in_region * sk_iters_per_normal_block());

    // Adjust extents for the first "num_big_blocks" blocks that get one extra iteration
    int block_iters = sk_iters_per_normal_block();
    if (block_idx_in_region < sk_big_blocks_per_region) {
      // This is a +1 iteration block
      block_iter_begin += block_idx_in_region;
      block_iters++;
    } else {
      // This is a regular block
      block_iter_begin += sk_big_blocks_per_region;
    }
    block_iter_end = block_iter_begin + block_iters;
  }


  /// Obtains calling linear threadblock index of the first block to work on the given tile
  __forceinline__ __device__
  int get_first_block_idx(int tile_idx, int block_idx) const
  {
    if (tile_idx >= sk_tiles) {
      // DP tile
      return block_idx;
    }

    int iter = tile_idx * iters_per_tile();
    return get_sk_block_idx(iter);
  }

};

}  // namespace threadblock
}  // namespace gemm
}  // namespace cutlass

// ---------------------------------------------------------------------------------------------------
// GemmWithEpilogueVisitorStreamk<Mma, Epilogue, ThreadblockSwizzleStreamK>
// (gemm_universal_with_visitor_streamk.h lines 57-887, instantiated; host-only members dropped)
// ---------------------------------------------------------------------------------------------------
namespace cutlass {
namespace gemm {
namespace kernel {

// GemmUniversalStreamk<Mma, Epilogue, ThreadblockSwizzle> (gemm_universal_streamk.h): only the two member types
// the visitor kernel takes from it (lines 471-512; TileWorkDesc::tile_finished(Base::Params const &) omitted:
// hidden by the derived TileWorkDesc below).
struct GemmUniversalStreamk_Base {
  struct TileWorkDesc
  {
    /// The linear tile index
    int tile_idx;

    /// The location of this tile (in threadblock-tile coordinates) in the output matrix
    cutlass::gemm::GemmCoord tiled_coord;

    // The first global-scoped MAC-iteration this threadblock will perform for this tile
    int iter_begin;

    // The starting index in the k-domain for MAC-iterations this threadblock will perform for this tile
    int k_begin;

    // The ending index (one-past) in the k-domain for MAC-iterations this threadblock will perform for this tile
    int k_end;

    /// The number of remaining MAC-iterations this threadblock will perform for this tile
    int k_iters_remaining;

    // Whether this block will perform the first iteration of this tile
    __forceinline__ __device__
    bool tile_started()
    {
      return (k_begin == 0);
    }
  };

  /// Shared memory storage structure
  union SharedStorage
  {
    typename cutlass::gemm::threadblock::MmaMultistage_s8_tensorop_16x64x128_16x64x64_5stage::SharedStorage main_loop;
    typename cutlass::epilogue::threadblock::EpilogueWithVisitorCallbacks_s8_16x64x128::SharedStorage epilogue;
  };
};

class GemmWithEpilogueVisitorStreamk {
public:

  using Base = GemmUniversalStreamk_Base;

  //
  // Types and constants
  //

  using Mma = cutlass::gemm::threadblock::MmaMultistage_s8_tensorop_16x64x128_16x64x64_5stage;
  using Epilogue = cutlass::epilogue::threadblock::EpilogueWithVisitorCallbacks_s8_16x64x128;
  using FusionCallbacks = typename Epilogue::FusionCallbacks;
  using EpilogueOutputOp = typename Epilogue::OutputOp;
  using ThreadblockSwizzle = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;

  using ElementA = int8_t;
  using ElementB = int8_t;
  using ElementC = cutlass::half_t;

  /// The per-thread tile of raw accumulators
  using AccumulatorTile = typename Mma::FragmentC;

  /// Warp count (concept: GemmShape): 1 x 1 x 2
  static int const kThreadCount = 32 * 2;

  /// Block-striped reduction utility
  using BlockStripedReduceT = BlockStripedReduce<kThreadCount, AccumulatorTile>;


  //
  // Structures
  //

  /// Parameters structure
  struct Params
  {
  public:

    //
    // Data members
    //
    cute::Shape<int32_t,int32_t,int32_t> problem_shape{};

    void * ptr_A{nullptr};
    void * ptr_B{nullptr};

    typename Mma::IteratorA::Params params_A{};
    typename Mma::IteratorB::Params params_B{};

    int64_t batch_stride_A{0};
    int64_t batch_stride_B{0};

    GemmUniversalMode mode{GemmUniversalMode::kGemm};

    ThreadblockSwizzle block_mapping{};

    void *barrier_workspace{nullptr};
    void *partials_workspace{nullptr};

    typename FusionCallbacks::Params output_op{};


    void * ptr_D{nullptr};
    void * ptr_C{nullptr};

    typename Epilogue::OutputTileIterator::Params params_D{};
    typename Epilogue::OutputTileIterator::Params params_C{};

    int64_t batch_stride_D{0};
    int64_t batch_stride_C{0};
  };

  struct TileWorkDesc: Base::TileWorkDesc {
    int k_end;
    __forceinline__ __device__
    bool tile_finished(Params const &params)
    {
      return (k_end == params.block_mapping.problem_size.k());
    }
  };

  // using TileWorkDesc = typename Base::TileWorkDesc;
  using SharedStorage = typename Base::SharedStorage;

protected:

  //
  // Data members
  //

  /// GEMM problem parameters
  Params params;

  /// Shared storage reference
  SharedStorage &shared_storage;

  /// ID within the threadblock
  int thread_idx;

  /// ID of warp
  int warp_idx;

  /// ID of each thread within a warp
  int lane_idx;

  /// Threadblock scoped epilogue
  Epilogue epilogue;

protected:

  //
  // Device-only utility methods
  //

  /// Iterator for fetching tile fragments from A
  __forceinline__ __device__
  typename Mma::IteratorA init_iterator_A(
    TileWorkDesc &tile_work,
    GemmUniversalMode mode)
  {
    // The input A matrix
    ElementA *ptr_A = static_cast<ElementA *>(params.ptr_A);

    // Update input pointers based on batched/array mode
    if (mode == GemmUniversalMode::kBatched) {
      ptr_A += tile_work.tiled_coord.k() * params.batch_stride_A;
    }
    if (mode == GemmUniversalMode::kArray) {
      ptr_A = static_cast<ElementA * const *>(params.ptr_A)[tile_work.tiled_coord.k()];
    }

    int m_begin = tile_work.tiled_coord.m() * Mma::Shape::kM;
    int m_end = params.block_mapping.problem_size.m();
    return typename Mma::IteratorA(
        params.params_A,
        ptr_A,
        { m_end, tile_work.k_end },
        threadIdx.x,
        { m_begin, tile_work.k_begin });

  }


  /// Iterator for fetching tile fragments from B
  __forceinline__ __device__
  typename Mma::IteratorB init_iterator_B(
    TileWorkDesc &tile_work,
    GemmUniversalMode mode)
  {
    // The input B matrix
    ElementB *ptr_B = static_cast<ElementB *>(params.ptr_B);

    // Update input pointers based on batched/array mode
    if (mode == GemmUniversalMode::kBatched) {
      ptr_B += tile_work.tiled_coord.k() * params.batch_stride_B;
    }
    if (mode == GemmUniversalMode::kArray) {
      ptr_B = static_cast<ElementB * const *>(params.ptr_B)[tile_work.tiled_coord.k()];
    }

    int n_begin = tile_work.tiled_coord.n() * Mma::Shape::kN;
    int n_end = params.block_mapping.problem_size.n();
    return typename Mma::IteratorB(
        params.params_B,
        ptr_B,
        { tile_work.k_end, n_end },
        threadIdx.x,
        { tile_work.k_begin, n_begin });
  }


  __forceinline__ __device__
  void init_dp_tile_work(
      TileWorkDesc &tile_work,
      int tile_idx)
  {
    // The linear tile index
    tile_work.tile_idx = tile_idx;

    // The first global-scoped MAC-iteration this threadblock will perform for this tile
    tile_work.iter_begin = tile_idx * params.block_mapping.iters_per_tile();

    // The number of MAC-iterations this threadblock will perform for this tile
    tile_work.k_iters_remaining = params.block_mapping.iters_per_tile();

    // The starting index in the k-domain for MAC-iterations this threadblock will perform for this tile
    tile_work.k_begin = 0;

    // The ending index (one-past) in the k-domain for MAC-iterations this threadblock will perform for this tile
    tile_work.k_end = params.block_mapping.problem_size.k();

    // The location of this tile (in threadblock-tile coordinates) in the output matrix
    tile_work.tiled_coord = params.block_mapping.get_tile_offset(tile_work.tile_idx);
  }


  __forceinline__ __device__
  void init_sk_tile_work(
      TileWorkDesc &tile_work,
      int tile_idx,
      int block_iter_begin,
      int block_iter_end)
  {
    // The linear tile index
    tile_work.tile_idx = tile_idx;

    // The first global-scoped MAC-iteration for this tile
    int tile_iter_begin = tile_idx * params.block_mapping.iters_per_tile();

    // The first global-scoped MAC-iteration this threadblock will perform for this tile
    tile_work.iter_begin = max(block_iter_begin, tile_iter_begin);

    // The first tile-scoped MAC-iteration this threadblock will perform for this tile
    int k_iter_begin = tile_work.iter_begin - tile_iter_begin;

    // The last (one past) tile-scoped MAC-iteration this threadblock will perform for this tile
    int k_iter_end = block_iter_end - tile_iter_begin;

    // The number of MAC-iterations this threadblock will perform for this tile
    tile_work.k_iters_remaining = k_iter_end - k_iter_begin;

    // The starting index in the k-domain for MAC-iterations this threadblock will perform for this tile
    tile_work.k_begin = k_iter_begin * Mma::Shape::kK;

    // The ending index (one-past) in the k-domain for MAC-iterations this threadblock will perform for this tile
    tile_work.k_end = min(
        params.block_mapping.problem_size.k(),            // extent of k domain
        (k_iter_end * Mma::Shape::kK));                   // extent of the threadblock's global iteration assignment

    // The location of this tile (in threadblock-tile coordinates) in the output matrix
    tile_work.tiled_coord = params.block_mapping.get_tile_offset(tile_work.tile_idx);
  }


  /// Share accumulators with peers
  __forceinline__ __device__
  void share_accumulators(
    AccumulatorTile const &accumulator_tile,
    int block_idx,
    int first_block_idx)
  {
    AccumulatorTile *accum_tile_workspace = reinterpret_cast<AccumulatorTile *>(params.partials_workspace);

    int accum_tile_offset = first_block_idx * kThreadCount;

    if (block_idx == first_block_idx)
    {
      // First peer initializes the workspace partials
      BlockStripedReduceT::store(accum_tile_workspace + accum_tile_offset, accumulator_tile, thread_idx);
    }
    else
    {
      // Subsequent peers atomically accumulate into the workspace partials
      if (ThreadblockSwizzle::kReductionStrategy == ThreadblockSwizzle::kAtomic)
      {
        // Non-deterministic reduction order: wait for the first peer to have initialized the partials before we add to them
        Barrier::wait_lt(params.barrier_workspace, thread_idx, first_block_idx, 1);
      }
      else
      {
        // Turnstile reduction order: wait until the previous peer has written
        int wait_count = block_idx - first_block_idx;
        Barrier::wait_eq(params.barrier_workspace, thread_idx, first_block_idx, wait_count);
      }

      // Perform reduction in workspace
      BlockStripedReduceT::reduce(accum_tile_workspace + accum_tile_offset, accumulator_tile, thread_idx);
    }

    // Signal our arrival
    Barrier::arrive_inc(params.barrier_workspace, thread_idx, first_block_idx);
  }


  /// Acquire accumulators from peers
  __forceinline__ __device__
  void acquire_accumulators(
    AccumulatorTile &accumulator_tile,
    int block_idx,
    int first_block_idx)
  {
    AccumulatorTile *accum_tile_workspace = reinterpret_cast<AccumulatorTile *>(params.partials_workspace);

    // Wait for arrival
    int num_carry_in = block_idx - first_block_idx;
    Barrier::wait_eq_reset(params.barrier_workspace, thread_idx, first_block_idx, num_carry_in);

    // Load and add peer-partials accumulator tile to local accumulator tile
    int accum_tile_offset = first_block_idx * kThreadCount;
    BlockStripedReduceT::load_add(accumulator_tile, accum_tile_workspace + accum_tile_offset, thread_idx);
  }


  /// Perform epilogue computations and output
  __forceinline__ __device__
  void do_epilogue(
    TileWorkDesc &tile_work,
    AccumulatorTile &accumulator_tile)
  {
    cutlass::gemm::GemmCoord threadblock_tile_offset{
      tile_work.tiled_coord.m(),
      tile_work.tiled_coord.n(),
      tile_work.tiled_coord.k()
    };

    // Execute the epilogue operator to update the destination tensor.
    epilogue(
      accumulator_tile,
      threadblock_tile_offset,
      params.problem_shape,
      thread_idx);
  }


  __forceinline__ __device__
  void separate_reduction(int reduce_idx)
  {
    int peer_idx_begin, peer_idx_last, reduce_tile_idx, reduce_fragment_idx;

    // Reduce by sk-tile (every tile contributed to by one or more blocks)
    reduce_tile_idx = reduce_idx / Epilogue::kAccumulatorFragments;
    reduce_fragment_idx = reduce_idx % Epilogue::kAccumulatorFragments;

    int iter_tile_first = reduce_tile_idx * params.block_mapping.iters_per_tile();
    int iter_tile_last = iter_tile_first + params.block_mapping.iters_per_tile() - 1;

    peer_idx_begin = params.block_mapping.get_sk_block_idx(iter_tile_first);
    peer_idx_last = params.block_mapping.get_sk_block_idx(iter_tile_last);

    // Wait for peers to complete
    int peer_idx_end = peer_idx_last + 1;
    int num_peers = peer_idx_end - peer_idx_begin;
    Barrier::wait_eq_reset(
        params.barrier_workspace,
        thread_idx,
        (reduce_tile_idx * Epilogue::kAccumulatorFragments) + reduce_fragment_idx,
        num_peers);

    /// The location of this tile (in threadblock-tile coordinates) in the output matrix
    GemmCoord tiled_coord = params.block_mapping.get_tile_offset(reduce_tile_idx);

    // Execute the epilogue operator to update the destination tensor.
    epilogue.reduce(
        peer_idx_begin,
        peer_idx_end,
        reduce_fragment_idx,
        params.partials_workspace,
        tiled_coord,
        params.problem_shape,
        thread_idx);
  }


  __forceinline__ __device__
  void process_tile(
    TileWorkDesc tile_work,
    int block_idx,
    int dp_start_block_idx,
    int block_iter_begin)
  {
    // Initialize input iterators
    typename Mma::IteratorA iterator_A = init_iterator_A(tile_work, params.mode);
    typename Mma::IteratorB iterator_B = init_iterator_B(tile_work, params.mode);

    // Initialize accumulators
    AccumulatorTile accumulator_tile;
    accumulator_tile.clear();

    // Initialize MMA abstraction
    Mma mma(
      shared_storage.main_loop,
      thread_idx,
      warp_idx,
      lane_idx);

    // Perform this tile's range of multiply-accumulate (MAC) iterations
    mma(tile_work.k_iters_remaining, accumulator_tile, iterator_A, iterator_B, accumulator_tile);

    if ((ThreadblockSwizzle::kReductionStrategy == ThreadblockSwizzle::kAtomic) ||
        (params.block_mapping.reduction_blocks == 0) ||
        (block_idx >= dp_start_block_idx))
    {
      //
      // Cooperative SK peer reduction or DP block
      //

      int first_block_idx = params.block_mapping.get_first_block_idx(tile_work.tile_idx, block_idx);

      if (!tile_work.tile_finished(params)) {
        // Non "finishing" SK blocks must share their partial accumulator sums through global scratch workspace
        share_accumulators(accumulator_tile, block_idx, first_block_idx);
      }
      else
      {
        // DP blocks and "finishing" SK blocks must perform epilogue operations and write the output tile
        if (!tile_work.tile_started())
        {
          // A "finishing" SK block must first aggregate its accumulator partial sums with those shared by peer threadblocks
          acquire_accumulators(accumulator_tile, block_idx, first_block_idx);
        }

        do_epilogue(tile_work, accumulator_tile);
      }
    }
    else
    {
      //
      // Separate peer reduction
      //

      // Share accumulator partial sums with peer threadblock(s) through scratch workspace
      epilogue.share(block_idx, params.partials_workspace, accumulator_tile, tile_work.tile_started());

      // Signal arrival
      Barrier::arrive_range_inc(
        params.barrier_workspace,
        thread_idx,
        tile_work.tile_idx * Epilogue::kAccumulatorFragments,
        Epilogue::kAccumulatorFragments);
    }
  }


  /// Executes one GEMM
  __forceinline__ __device__
  void gemm()
  {
    // Initialize block's iteration range
    int tile_idx = 0;
    int block_iter_begin = 0;
    int block_iters_remaining = 0;

    int block_idx = params.block_mapping.get_block_idx();

    int sk_padding_start_block_idx =  params.block_mapping.sk_regions() * params.block_mapping.sk_blocks_per_region();
    int dp_start_block_idx = params.block_mapping.sk_waves * params.block_mapping.avail_sms;
    int reduce_start_block_idx = dp_start_block_idx + params.block_mapping.dp_blocks;
    int grid_padding_start_block_idx = reduce_start_block_idx + params.block_mapping.reduction_blocks;

    // Initialize tile work descriptor
    TileWorkDesc tile_work;

    bool dp_block = (block_idx >= dp_start_block_idx) && (block_idx < reduce_start_block_idx);
    bool sk_block = (block_idx < sk_padding_start_block_idx);
    bool reduce_block = (block_idx >= reduce_start_block_idx) &&
            (block_idx < grid_padding_start_block_idx) &&
            (ThreadblockSwizzle::kReductionStrategy == ThreadblockSwizzle::kMixed);

    if (dp_block)
    {
      // This is a DP block
      int dp_block_idx = block_idx - dp_start_block_idx;
      int first_dp_tile = (params.block_mapping.cohort_raster) ? 0 : params.block_mapping.sk_tiles;

      // Blocks in first DP wave get configured number of tiles
      tile_idx = first_dp_tile + dp_block_idx;
      int tile_allottment = params.block_mapping.dp_first_wave_tiles;

      // Blocks in subsequent DP waves get 1 tile
      if (dp_block_idx >= params.block_mapping.avail_sms) {
          tile_allottment = 1;
          tile_idx += (params.block_mapping.dp_first_wave_tiles - 1) * params.block_mapping.avail_sms;
      }

      block_iters_remaining = params.block_mapping.iters_per_tile() * tile_allottment;

      init_dp_tile_work(tile_work, tile_idx);

      // DP blocks exit if out of bounds or overlap an SK tile (only possible during cohort rasterization, where dp_first_wave_tiles must be 1)
      if ((tile_idx < params.block_mapping.sk_tiles) ||
          (tile_work.tiled_coord.m() >= params.block_mapping.tiled_shape().m()) ||
          (tile_work.tiled_coord.n() >= params.block_mapping.tiled_shape().n()))
      {
        return;
      }
    }
    else if (sk_block)
    {
      // This is a SK block
      int block_iter_end;
      params.block_mapping.get_iter_extents(block_idx, block_iter_begin, block_iter_end);
      block_iters_remaining = block_iter_end - block_iter_begin;

      tile_idx = params.block_mapping.get_sk_tile_idx(block_iter_end - 1);
      init_sk_tile_work(tile_work, tile_idx, block_iter_begin, block_iter_begin + block_iters_remaining);
    }
    else
    {
      if (reduce_block)
      {
        // This is a reduction threadblock
        int reduce_block_idx = block_idx - reduce_start_block_idx;
        separate_reduction(reduce_block_idx);
      }

      return;
    }

    // Iteration-processing loop body
    #pragma unroll 1
    while (true)
    {
      // Perform this block's share of work for this tile
      process_tile(
        tile_work,
        block_idx,
        dp_start_block_idx,
        block_iter_begin);

      block_iters_remaining -= tile_work.k_iters_remaining;

      if (block_iters_remaining == 0)
      {
        break;
      }

      // Continue to next tile
      __syncthreads();

      if (block_idx >= dp_start_block_idx)
      {
        // DP block consume their tiles at stride
        tile_idx += params.block_mapping.avail_sms;
        init_dp_tile_work(tile_work, tile_idx);
      }
      else
      {
        // SK blocks consume their tiles in backwards order
        tile_idx--;
        init_sk_tile_work(tile_work, tile_idx, block_iter_begin, block_iter_begin + block_iters_remaining);
      }
    }

  }


public:

  //
  // Device-only API
  //

  // Factory invocation
  __forceinline__ __device__
  static void invoke(
    Params const &params,
    SharedStorage &shared_storage)
  {
    GemmWithEpilogueVisitorStreamk op(params, shared_storage);
    op();
  }


  __forceinline__ __device__
  GemmWithEpilogueVisitorStreamk(
      Params const &params,
      SharedStorage &shared_storage)
    :
      params(params),
      shared_storage(shared_storage),
      thread_idx(threadIdx.x),
      warp_idx(__shfl_sync(0xffffffff, threadIdx.x / 32, 0)),   // broadcast the warp_id computed by lane 0 to ensure dependent code
      lane_idx(threadIdx.x % 32),
      epilogue(
        params.output_op,
        shared_storage.epilogue,
        thread_idx,
        warp_idx,
        lane_idx)
  {}


  /// Executes one GEMM
  __forceinline__ __device__
  void operator()()
  {
    // Generic SK code path
    gemm();

  }
};

}  // namespace kernel
}  // namespace gemm
}  // namespace cutlass

// ---------------------------------------------------------------------------------------------------
// vLLM csrc/cutlass_extensions/common.hpp lines 61-74 (enable_sm80_to_sm89<Kernel>, Kernel =
// GemmWithEpilogueVisitorStreamk above; __CUDA_ARCH__ = 800: the Kernel::invoke branch)
// ---------------------------------------------------------------------------------------------------
struct enable_sm80_to_sm89 : cutlass::gemm::kernel::GemmWithEpilogueVisitorStreamk {
  using Kernel = cutlass::gemm::kernel::GemmWithEpilogueVisitorStreamk;
  __forceinline__ __device__ static void invoke(Kernel::Params const &params, Kernel::SharedStorage &shared_storage) {
    Kernel::invoke(params, shared_storage);
  }
};

using GemmKernel = enable_sm80_to_sm89;

// ---------------------------------------------------------------------------------------------------
// Kernel2<GemmKernel> (include/cutlass/device_kernel.h lines 89-101)
// ---------------------------------------------------------------------------------------------------
__global__ static
void Kernel2(const int8_t* a, const int8_t* b, const float* a_scales, const float* b_scales, __half* ret) {
  // The only parameter upstream is `typename Operator::Params params`, filled on the host by
  // GemmWithEpilogueVisitorStreamk::Params(args, device_sms, sm_occupancy) from the Arguments that
  // cutlass_gemm_caller builds. Here it is a local holding exactly the values that constructor computes for
  // the chosen arguments (M = 16, N = 128, K = 256, kGemmSplitKParallel, batch_count 1, lda = ldb = 256,
  // ldc = ldd = 128, ptr_C = ptr_D = nullptr, no workspace since mode != kGemm, A100: device_sms = avail_sms = 108,
  // sm_occupancy 3). The five buffers it points to are the parameters.
  typename GemmKernel::Params params;
  params.problem_shape = cute::Shape<int32_t, int32_t, int32_t>{16, 128, 1};
  params.ptr_A = const_cast<int8_t *>(a);
  params.ptr_B = const_cast<int8_t *>(b);
  params.params_A = typename GemmKernel::Mma::IteratorA::Params(cutlass::layout::RowMajor(256));
  params.params_B = typename GemmKernel::Mma::IteratorB::Params(cutlass::layout::ColumnMajor(256));
  params.batch_stride_A = 0;
  params.batch_stride_B = 0;
  params.mode = cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel;
  // ThreadblockSwizzleStreamK(kGemmSplitKParallel, {16, 128, 256}, {16, 64, 128}, 1, 3, 108, 108, 1, 1, 2, 2):
  // tiled shape 1 x 2 x 1, iters_per_tile 2, no stream-K (mode != kGemm), dp_blocks 2, no cohort raster.
  // FastDivmod(d) for d != 1 stores multiplier ceil(2^(31 + log2 d) / d) and shift log2 d - 1.
  params.block_mapping.problem_size = cutlass::gemm::GemmCoord(16, 128, 256);
  params.block_mapping.div_mod_tiled_shape_m.divisor = 1;
  params.block_mapping.div_mod_tiled_shape_m.multiplier = 0u;
  params.block_mapping.div_mod_tiled_shape_m.shift_right = 0u;
  params.block_mapping.div_mod_tiled_shape_n.divisor = 2;
  params.block_mapping.div_mod_tiled_shape_n.multiplier = 2147483648u;
  params.block_mapping.div_mod_tiled_shape_n.shift_right = 0u;
  params.block_mapping.div_mod_tiled_cohort_shape_n.divisor = 1;
  params.block_mapping.div_mod_tiled_cohort_shape_n.multiplier = 0u;
  params.block_mapping.div_mod_tiled_cohort_shape_n.shift_right = 0u;
  params.block_mapping.div_mod_iters_per_tile.divisor = 2;
  params.block_mapping.div_mod_iters_per_tile.multiplier = 2147483648u;
  params.block_mapping.div_mod_iters_per_tile.shift_right = 0u;
  params.block_mapping.cohort_raster = false;
  params.block_mapping.remap_block_indices = false;
  params.block_mapping.sm_occupancy = 3;
  params.block_mapping.avail_sms = 108;
  params.block_mapping.dp_blocks = 2;
  params.block_mapping.dp_first_wave_tiles = 1;
  params.block_mapping.reduction_blocks = 0;
  params.block_mapping.sk_waves = 0;
  params.block_mapping.sk_tiles = 0;
  params.block_mapping.sk_big_blocks_per_region = 0;
  params.block_mapping.sk_iters_per_region = 0;
  // div_mod_sk_* keep their default member initialisers (divisor 1, multiplier 0, shift_right 0)
  params.block_mapping.batch_count = 1;
  params.barrier_workspace = nullptr;
  params.partials_workspace = nullptr;
  params.output_op = GemmKernel::FusionCallbacks::to_underlying_arguments(
      cutlass::gemm::GemmCoord(16, 128, 256),
      typename GemmKernel::FusionCallbacks::Arguments(a_scales, true, b_scales, true, ret, 128),
      nullptr /*workspace*/);
  params.ptr_D = nullptr;
  params.ptr_C = nullptr;
  params.params_D = typename GemmKernel::Epilogue::OutputTileIterator::Params(cutlass::layout::RowMajor(128));
  params.params_C = typename GemmKernel::Epilogue::OutputTileIterator::Params(cutlass::layout::RowMajor(128));
  params.batch_stride_D = 0;
  params.batch_stride_C = 0;

  // Dynamic shared memory base pointer
  extern __shared__ int SharedStorageBase[];
  // Declare pointer to dynamic shared memory.
  typename GemmKernel::SharedStorage *shared_storage =
      reinterpret_cast<typename GemmKernel::SharedStorage *>(SharedStorageBase);

  GemmKernel::invoke(params, *shared_storage);
  cutlass::arch::synclog_print();

}
