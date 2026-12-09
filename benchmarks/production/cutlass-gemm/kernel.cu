// NOT A FAITHFUL FLATTENING: the MmaPipelined main loop, the Epilogue and LinearCombination below are
// porter-written declarations without bodies (no GEMM arithmetic is in this file). See NOTES.md, Status.
// NVIDIA CUTLASS @ 53cf432ba9159479f80a175964ba06265c1e41a7
//   include/cutlass/gemm/kernel/gemm_universal.h, lines 465-693
//     (GemmUniversal<Mma, Epilogue, ThreadblockSwizzle>::invoke / operator() / run_with_swizzle, 2.x API)
//   entered through include/cutlass/device_kernel.h lines 93-108 (Kernel2<GemmKernel>), as launched by
//   include/cutlass/gemm/device/gemm_universal_base.h line 462:
//     Kernel2<GemmKernel><<<grid, block, kSharedStorageSize, stream>>>(params_);
// Instantiation: cutlass::gemm::device::GemmUniversal<float, layout::RowMajor, float, layout::RowMajor,
//   float, layout::RowMajor> with every other template argument at its default:
//   ElementAccumulator = float, OpClassSimt, arch::Sm70, ThreadblockShape GemmShape<128, 128, 8>,
//   WarpShape GemmShape<32, 64, 8>, InstructionShape GemmShape<1, 1, 1>, 2 stages (MmaPipelined),
//   EpilogueOutputOp LinearCombination<float, 1, float, float>, GemmIdentityThreadblockSwizzle<1>.
//   Problem M = 256, N = 128, K = 16, mode kGemm, batch_count 1 (no split-K), alpha = 1, beta = 1.
// The threadblock main loop (MmaPipelined), the epilogue (Epilogue with SIMT warp tile iterators), their
// tile iterators and LinearCombination are CUTLASS library components: they stay calls, with minimal
// declarations below (not upstream code; blockers). See NOTES.md for every change.
//
// lemma: shape A 256 16
// lemma: shape B 16 128
// lemma: shape C 256 128
// lemma: shape ret 256 128
// lemma: launch Kernel2 grid 2 block 256
//
// Upstream launch: grid dim3(2, 1, 1) (GemmIdentityThreadblockSwizzle::get_grid_shape of the tiled shape
// (2, 1, 1), log_tile 0), block dim3(256, 1, 1) (GemmKernel::kThreadCount = 32 * 8 warps), dynamic shared
// memory kSharedStorageSize = sizeof(GemmUniversal::SharedStorage) = 16640 bytes. The lemma launch line
// has no field for dynamic shared memory.

#include <cstdint>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations of CUTLASS library types (not upstream code; blocker: library calls left opaque)
// ---------------------------------------------------------------------------------------------------
namespace cutlass {

static const int NumThreadsPerWarp = 32;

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
  __device__ __host__ RowMajor(int ldm);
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
  __forceinline__ __device__ __host__ Coord<2> mn() const {
    return make_Coord(m(), n());
  }
};

namespace threadblock {

// cutlass::gemm::threadblock::MmaPipelined<GemmShape<128, 128, 8>, PredicatedTileIterator<...A...>,
//   RegularTileIterator<...>, PredicatedTileIterator<...B...>, RegularTileIterator<...>, float,
//   layout::RowMajor, MmaPolicy<MmaSimt<GemmShape<32, 64, 8>, ...>, MatrixShape<4, 0>, MatrixShape<0, 0>, 1>>
// (built by DefaultMma / DefaultMmaCore<..., OpClassSimt, 2 stages>). Opaque.
class MmaPipelined_f32_simt_128x128x8_32x64x8 {
 public:
  struct Shape {
    static int const kM = 128;
    static int const kN = 128;
    static int const kK = 8;
  };
  class IteratorA {
   public:
    class Params {
     public:
      __device__ __host__ Params();
      __device__ __host__ Params(layout::RowMajor const &layout);
    };
    __device__ IteratorA(Params const &params, float *pointer, MatrixCoord extent, int thread_id,
                         MatrixCoord const &threadblock_offset, int const *indices);
  };
  class IteratorB {
   public:
    class Params {
     public:
      __device__ __host__ Params();
      __device__ __host__ Params(layout::RowMajor const &layout);
    };
    __device__ IteratorB(Params const &params, float *pointer, MatrixCoord extent, int thread_id,
                         MatrixCoord const &threadblock_offset, int const *indices);
  };
  using FragmentC = Array<float, 64>;
  // MmaBase::SharedStorage: AlignedBuffer<float, 132 * 16> operand_A; AlignedBuffer<float, 16 * 128> operand_B;
  class SharedStorage {
   public:
    float operand_A[2112];
    float operand_B[2048];
  };
  __device__ MmaPipelined_f32_simt_128x128x8_32x64x8(SharedStorage &shared_storage, int thread_idx,
                                                      int warp_idx, int lane_idx);
  __device__ void operator()(int gemm_k_iterations, FragmentC &accum, IteratorA iterator_A,
                             IteratorB iterator_B, FragmentC const &src_accum);
};

// cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1> (inlined below)
template <int N = 1>
struct GemmIdentityThreadblockSwizzle;

}  // namespace threadblock
}  // namespace gemm

namespace epilogue {
namespace thread {
// cutlass::epilogue::thread::LinearCombination<float, 1, float, float>. Opaque.
class LinearCombination_f32_1 {
 public:
  struct Params {
    __device__ __host__ Params();
    __device__ __host__ Params(float alpha, float beta);
  };
  __device__ LinearCombination_f32_1(Params const &params);
  __device__ void set_k_partition(int k_partition, int k_partition_count);
};
}  // namespace thread

namespace threadblock {
// cutlass::epilogue::threadblock::Epilogue<GemmShape<128, 128, 8>, MmaSimt<...>, 1,
//   PredicatedTileIterator<OutputTileOptimalThreadMap<...>, float>, FragmentIteratorSimt<...>,
//   TileIteratorSimt<...>, SharedLoadIterator<...>, MatrixShape<0, 17>, LinearCombination<float, 1, float, float>>
// (built by DefaultEpilogueSimt). Opaque.
class Epilogue_f32_simt_128x128 {
 public:
  using OutputOp = thread::LinearCombination_f32_1;
  class OutputTileIterator {
   public:
    class Params {
     public:
      __device__ __host__ Params();
      __device__ __host__ Params(layout::RowMajor const &layout);
    };
    __device__ OutputTileIterator(Params const &params, float *pointer, MatrixCoord extent, int thread_idx,
                                  MatrixCoord threadblock_offset, int const *indices);
  };
  // EpilogueBase::SharedStorage: AlignedBuffer<float, (16 + 0) * 1 * (128 + 17)> storage;
  class SharedStorage {
   public:
    float storage[2320];
  };
  __device__ Epilogue_f32_simt_128x128(SharedStorage &shared_storage, int thread_idx, int warp_idx,
                                       int lane_idx);
  __device__ void operator()(OutputOp const &output_op, OutputTileIterator destination_iterator,
                             Array<float, 64> const &accumulators,
                             OutputTileIterator source_iterator);
};
}  // namespace threadblock
}  // namespace epilogue
}  // namespace cutlass

// ---------------------------------------------------------------------------------------------------
// Helpers inlined from the same commit (bodies verbatim, instantiated)
// ---------------------------------------------------------------------------------------------------
namespace cutlass {

// include/cutlass/cutlass.h lines 96, 125-133 (__CUDA_ARCH__ defined: device compilation)
__forceinline__ __device__
int canonical_warp_idx_sync() {
    return __shfl_sync(0xffffffff, threadIdx.x / NumThreadsPerWarp, 0);
}

namespace arch {
// include/cutlass/arch/synclog.hpp lines 961-1271 (CUTLASS_ENABLE_SYNCLOG not defined: empty body)
__forceinline__ __device__
void synclog_print() {
}
}  // namespace arch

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

// include/cutlass/gemm/threadblock/threadblock_swizzle.h lines 56-60, 130-140 (N = 1; only the members
// the kernel uses)
template <int N>
struct GemmIdentityThreadblockSwizzle {

  __forceinline__ __device__ __host__
  GemmIdentityThreadblockSwizzle() { }

  /// Obtains the threadblock offset (in units of threadblock-scoped tiles)
  __forceinline__ __device__
  static GemmCoord get_tile_offset(int log_tile) {
    int block_idx_x = RematerializeBlockIdxX();
    int block_idx_y = RematerializeBlockIdxY();
    int block_idx_z = RematerializeBlockIdxZ();

    return GemmCoord{(block_idx_x >> log_tile),  //
                     (block_idx_y << log_tile) + ((block_idx_x) & ((1 << (log_tile)) - 1)),
                     block_idx_z};
  }
};

}  // namespace threadblock
}  // namespace gemm

// include/cutlass/semaphore.h lines 52-112 (__CUDA_ARCH__ >= 700 branches)
/// CTA-wide semaphore for inter-CTA synchronization.
class Semaphore {
public:

  int *lock;
  bool wait_thread;
  int state;

public:

  /// Implements a semaphore to wait for a flag to reach a given value
  __forceinline__ __device__ __host__
  Semaphore(int *lock_, int thread_id):
    lock(lock_),
    wait_thread(thread_id < 0 || thread_id == 0),
    state(-1) {

  }

  /// Permit fetching the synchronization mechanism early
  __forceinline__ __device__
  void fetch() {
    if (wait_thread) {
      asm volatile ("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
    }
  }

  /// Gets the internal state
  __forceinline__ __device__
  int get_state() const {
    return state;
  }

  /// Waits until the semaphore is equal to the given value
  __forceinline__ __device__
  void wait(int status = 0) {
    while( __syncthreads_and(state != status) ) {
      fetch();
    }

    __syncthreads();
  }

  /// Updates the lock with the given result
  __forceinline__ __device__
  void release(int status = 0) {
    __syncthreads();

    if (wait_thread) {
      asm volatile ("st.global.release.gpu.b32 [%0], %1;\n" : : "l"(lock), "r"(status));
    }
  }
};

}  // namespace cutlass

// ---------------------------------------------------------------------------------------------------
// GemmUniversal<Mma, Epilogue, ThreadblockSwizzle> member types (gemm_universal.h lines 76-85, 253-294,
// 352-355; params_universal_base.h lines 115-122), instantiated
// ---------------------------------------------------------------------------------------------------
using Mma = cutlass::gemm::threadblock::MmaPipelined_f32_simt_128x128x8_32x64x8;
using Epilogue = cutlass::epilogue::threadblock::Epilogue_f32_simt_128x128;
using EpilogueOutputOp = typename Epilogue::OutputOp;
using ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>;

using ElementA = float;
using ElementB = float;
using ElementC = float;

/// Parameters structure (UniversalParamsBase data members, then GemmUniversal::Params data members)
struct Params {
  cutlass::gemm::GemmCoord problem_size;
  cutlass::gemm::GemmCoord grid_tiled_shape;
  int swizzle_log_tile;
  cutlass::gemm::GemmUniversalMode mode;
  int batch_count;
  int gemm_k_size;
  int64_t batch_stride_D;
  int *semaphore;

  typename Mma::IteratorA::Params params_A;
  typename Mma::IteratorB::Params params_B;
  typename Epilogue::OutputTileIterator::Params params_C;
  typename Epilogue::OutputTileIterator::Params params_D;

  typename EpilogueOutputOp::Params output_op;

  void * ptr_A;
  void * ptr_B;
  void * ptr_C;
  void * ptr_D;

  int64_t batch_stride_A;
  int64_t batch_stride_B;
  int64_t batch_stride_C;

  int * ptr_gather_A_indices;
  int * ptr_gather_B_indices;
  int * ptr_scatter_D_indices;
};

/// Shared memory storage structure
union SharedStorage {
  typename Mma::SharedStorage main_loop;
  typename Epilogue::SharedStorage epilogue;
};

// ---------------------------------------------------------------------------------------------------
// Kernel2<GemmKernel> (device_kernel.h lines 93-108) with GemmKernel::invoke, operator() and
// run_with_swizzle (gemm_universal.h lines 455-693) inlined
// ---------------------------------------------------------------------------------------------------
__global__ static
void Kernel2(const float* A, const float* B, const float* C, float* ret) {
  // The only parameter upstream is `typename Operator::Params params`, filled on the host by
  // GemmUniversal::Params(args, device_sms, sm_occupancy) and GemmUniversalBase::init_params. Here it
  // is a local holding exactly the values that constructor computes for the chosen arguments
  // (M = 256, N = 128, K = 16, kGemm, batch_count 1, lda = 16, ldb = ldc = ldd = 128, alpha = 1,
  // beta = 1, no workspace, no gather/scatter); the four buffers it points to are the parameters.
  Params params_host;
  params_host.problem_size = cutlass::gemm::GemmCoord(256, 128, 16);
  params_host.grid_tiled_shape = cutlass::gemm::GemmCoord(2, 1, 1);
  params_host.swizzle_log_tile = 0;
  params_host.mode = cutlass::gemm::GemmUniversalMode::kGemm;
  params_host.batch_count = 1;
  params_host.gemm_k_size = 16;
  params_host.batch_stride_D = 0;
  params_host.semaphore = nullptr;
  params_host.params_A = typename Mma::IteratorA::Params(cutlass::layout::RowMajor(16));
  params_host.params_B = typename Mma::IteratorB::Params(cutlass::layout::RowMajor(128));
  params_host.params_C = typename Epilogue::OutputTileIterator::Params(cutlass::layout::RowMajor(128));
  params_host.params_D = typename Epilogue::OutputTileIterator::Params(cutlass::layout::RowMajor(128));
  params_host.output_op = typename EpilogueOutputOp::Params(1.0f, 1.0f);
  params_host.ptr_A = const_cast<float *>(A);
  params_host.ptr_B = const_cast<float *>(B);
  params_host.ptr_C = const_cast<float *>(C);
  params_host.ptr_D = ret;
  params_host.batch_stride_A = 0;
  params_host.batch_stride_B = 0;
  params_host.batch_stride_C = 0;
  params_host.ptr_gather_A_indices = nullptr;
  params_host.ptr_gather_B_indices = nullptr;
  params_host.ptr_scatter_D_indices = nullptr;
  // Upstream run_with_swizzle sees `Params const &params` (bound to Kernel2 argument); same here.
  Params const &params = params_host;

  // Dynamic shared memory base pointer
  extern __shared__ int SharedStorageBase[];
  // Declare pointer to dynamic shared memory.
  SharedStorage *shared_storage =
      reinterpret_cast<SharedStorage *>(SharedStorageBase);

  // Operator::invoke(params, *shared_storage);  -- inlined:
  //   GemmUniversal op; op(params, shared_storage);  -- inlined:
  //     ThreadblockSwizzle threadblock_swizzle; run_with_swizzle(params, shared_storage, threadblock_swizzle);
  {
    ThreadblockSwizzle threadblock_swizzle;

    cutlass::gemm::GemmCoord threadblock_tile_offset =
        threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);

    // Early exit if CTA is out of range
    if (params.grid_tiled_shape.m() <= threadblock_tile_offset.m() ||
      params.grid_tiled_shape.n() <= threadblock_tile_offset.n()) {

      return;
    }

    int offset_k = 0;
    int problem_size_k = params.problem_size.k();

    ElementA *ptr_A = static_cast<ElementA *>(params.ptr_A);
    ElementB *ptr_B = static_cast<ElementB *>(params.ptr_B);

    //
    // Fetch pointers based on mode.
    //
    if (params.mode == cutlass::gemm::GemmUniversalMode::kGemm ||
      params.mode == cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel) {

      if (threadblock_tile_offset.k() + 1 < params.grid_tiled_shape.k()) {

        problem_size_k = (threadblock_tile_offset.k() + 1) * params.gemm_k_size;
      }

      offset_k = threadblock_tile_offset.k() * params.gemm_k_size;
    }
    else if (params.mode == cutlass::gemm::GemmUniversalMode::kBatched) {
      ptr_A += threadblock_tile_offset.k() * params.batch_stride_A;
      ptr_B += threadblock_tile_offset.k() * params.batch_stride_B;
    }
    else if (params.mode == cutlass::gemm::GemmUniversalMode::kArray) {
      ptr_A = static_cast<ElementA * const *>(params.ptr_A)[threadblock_tile_offset.k()];
      ptr_B = static_cast<ElementB * const *>(params.ptr_B)[threadblock_tile_offset.k()];
    }

    __syncthreads();

    // Compute initial location in logical coordinates
    cutlass::MatrixCoord tb_offset_A{
      threadblock_tile_offset.m() * Mma::Shape::kM,
      offset_k,
    };

    cutlass::MatrixCoord tb_offset_B{
      offset_k,
      threadblock_tile_offset.n() * Mma::Shape::kN
    };

    // Compute position within threadblock
    int thread_idx = threadIdx.x;

    // Construct iterators to A and B operands
    typename Mma::IteratorA iterator_A(
      params.params_A,
      ptr_A,
      {params.problem_size.m(), problem_size_k},
      thread_idx,
      tb_offset_A,
      params.ptr_gather_A_indices);

    typename Mma::IteratorB iterator_B(
      params.params_B,
      ptr_B,
      {problem_size_k, params.problem_size.n()},
      thread_idx,
      tb_offset_B,
      params.ptr_gather_B_indices);

    // Broadcast the warp_id computed by lane 0 to ensure dependent code
    // is compiled as warp-uniform.
    int warp_idx = cutlass::canonical_warp_idx_sync();

    int lane_idx = threadIdx.x % 32;

    //
    // Main loop
    //

    // Construct thread-scoped matrix multiply
    Mma mma(shared_storage->main_loop, thread_idx, warp_idx, lane_idx);

    typename Mma::FragmentC accumulators;

    accumulators.clear();

    // Compute threadblock-scoped matrix multiply-add
    int gemm_k_iterations = (problem_size_k - offset_k + Mma::Shape::kK - 1) / Mma::Shape::kK;

    // Compute threadblock-scoped matrix multiply-add
    mma(
      gemm_k_iterations,
      accumulators,
      iterator_A,
      iterator_B,
      accumulators);

    //
    // Epilogue
    //

    EpilogueOutputOp output_op(params.output_op);

    //
    // Masked tile iterators constructed from members
    //

    threadblock_tile_offset = threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);

    //assume identity swizzle
    cutlass::MatrixCoord threadblock_offset(
      threadblock_tile_offset.m() * Mma::Shape::kM,
      threadblock_tile_offset.n() * Mma::Shape::kN
    );

    int block_idx = threadblock_tile_offset.m() + threadblock_tile_offset.n() * params.grid_tiled_shape.m();

    ElementC *ptr_C = static_cast<ElementC *>(params.ptr_C);
    ElementC *ptr_D = static_cast<ElementC *>(params.ptr_D);

    //
    // Fetch pointers based on mode.
    //

    // Construct the semaphore.
    cutlass::Semaphore semaphore(params.semaphore + block_idx, thread_idx);

    if (params.mode == cutlass::gemm::GemmUniversalMode::kGemm) {

      // If performing a reduction via split-K, fetch the initial synchronization
      if (params.grid_tiled_shape.k() > 1) {

        // Fetch the synchronization lock initially but do not block.
        semaphore.fetch();

        // Indicate which position in a serial reduction the output operator is currently updating
        output_op.set_k_partition(threadblock_tile_offset.k(), params.grid_tiled_shape.k());
      }
    }
    else if (params.mode == cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel) {
      ptr_D += threadblock_tile_offset.k() * params.batch_stride_D;
    }
    else if (params.mode == cutlass::gemm::GemmUniversalMode::kBatched) {
      ptr_C += threadblock_tile_offset.k() * params.batch_stride_C;
      ptr_D += threadblock_tile_offset.k() * params.batch_stride_D;
    }
    else if (params.mode == cutlass::gemm::GemmUniversalMode::kArray) {
      ptr_C = static_cast<ElementC * const *>(params.ptr_C)[threadblock_tile_offset.k()];
      ptr_D = static_cast<ElementC * const *>(params.ptr_D)[threadblock_tile_offset.k()];
    }

    // Tile iterator loading from source tensor.
    typename Epilogue::OutputTileIterator iterator_C(
      params.params_C,
      ptr_C,
      params.problem_size.mn(),
      thread_idx,
      threadblock_offset,
      params.ptr_scatter_D_indices
    );

    // Tile iterator writing to destination tensor.
    typename Epilogue::OutputTileIterator iterator_D(
      params.params_D,
      ptr_D,
      params.problem_size.mn(),
      thread_idx,
      threadblock_offset,
      params.ptr_scatter_D_indices
    );

    Epilogue epilogue(
      shared_storage->epilogue,
      thread_idx,
      warp_idx,
      lane_idx);

    // Wait on the semaphore - this latency may have been covered by iterator construction
    if (params.mode == cutlass::gemm::GemmUniversalMode::kGemm && params.grid_tiled_shape.k() > 1) {

      // For subsequent threadblocks, the source matrix is held in the 'D' tensor.
      if (threadblock_tile_offset.k()) {
        iterator_C = iterator_D;
      }

      semaphore.wait(threadblock_tile_offset.k());
    }


    // Execute the epilogue operator to update the destination tensor.
    epilogue(
      output_op,
      iterator_D,
      accumulators,
      iterator_C);

    //
    // Release the semaphore
    //

    if (params.mode == cutlass::gemm::GemmUniversalMode::kGemm && params.grid_tiled_shape.k() > 1) {

      int lock = 0;
      if (params.grid_tiled_shape.k() == threadblock_tile_offset.k() + 1) {

        // The final threadblock resets the semaphore for subsequent grids.
        lock = 0;
      }
      else {
        // Otherwise, the semaphore is incremented
        lock = threadblock_tile_offset.k() + 1;
      }

      semaphore.release(lock);
    }
  }
  cutlass::arch::synclog_print();

}
