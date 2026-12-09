// NVIDIA CCCL (CUB) @ 9d7c10c84e664be3d5f1cbc917375ebbbd8d3a43: the onesweep radix sort as launched by
// cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_keys_in, d_keys_out, num_items)
// (begin_bit = 0, end_bit = 8 * sizeof(KeyT) = 8, ascending, not overwrite-okay), dispatched by
// DispatchRadixSort::invoke -> invoke_onesweep (cub/device/dispatch/dispatch_radix_sort.cuh lines 1730-1965) on an
// SM90 device (policy_selector, cub/device/dispatch/tuning/tuning_radix_sort.cuh: cc >= 9.0 -> get_sm90_tuning(1, 0, 4)
// = {512, 19} -> make_onesweep_policy).
//
// Instantiation: KeyT = unsigned char (uint8_t), ValueT = NullType (keys only), NumItemsT = int -> OffsetT =
// unsigned int (choose_offset_t), PortionOffsetT = AtomicOffsetT = int, DecomposerT = identity_decomposer_t,
// IsDescending = false.
//   onesweep policy:  threads 512, items 19 (scale_reg_bound(512, 19, 1)), RANK_NUM_PARTS 1,
//                     RADIX_RANK_MATCH_EARLY_COUNTS_ANY, BLOCK_SCAN_RAKING_MEMOIZE, RADIX_SORT_STORE_DIRECT, 8 bits
//   histogram policy: threads 128, items 16, private partitions __scale_num_parts(1, 1) = 1, 8 bits
//   exclusive sum:    threads 256, 8 bits
// Shapes: num_items = 10432 (> single-tile limit 256 * 19 = 4864; onesweep TILE_ITEMS = 9728, so 2 onesweep blocks,
// the second a partial tile of 704 keys); 1 pass (8 bits), 1 portion.
//
// Files used (same commit): cub/agent/agent_radix_sort_onesweep.cuh (pinned range L159-L765),
// cub/agent/agent_radix_sort_histogram.cuh, cub/device/dispatch/kernels/kernel_radix_sort.cuh (kernels),
// cub/block/block_radix_rank.cuh (BlockRadixRankMatchEarlyCounts, warp_in_block_matcher_t),
// cub/block/radix_rank_sort_operations.cuh (digit extractor, traits, twiddle), cub/detail/numeric_traits.cuh,
// cub/util_ptx.cuh (MatchAny), cub/block/block_load.cuh, cub/block/block_store.cuh, cub/thread/thread_load.cuh,
// cub/thread/thread_store.cuh, cub/thread/thread_reduce.cuh, cub/detail/null_type.cuh, cub/detail/uninitialized.cuh.
// See NOTES.md for every change against upstream.
//
// Upstream launches (invoke_onesweep, SM90, use_pdl = num_items <= 2^24 && cc >= 9.0 = true):
//   init_bins_and_counters_kernel <<<ceil(max(1, 256) / 256) = 1, 256>>>(d_ctrs, 1, d_bins, 256)
//   histogram_kernel              <<<histo_blocks_per_sm * num_sms, 128>>>(d_bins, keys_in, 10432, 0, 8)
//                                 (H100 SXM: 132 SMs; occupancy assumed 16 blocks/SM -> 2112; see NOTES.md)
//   exclusive_sum_kernel          <<<num_passes = 1, 256>>>(d_bins)
//   init_lookback_kernel          <<<ceil(2 * 256 / 256) = 2, 256>>>(d_lookback, 512, d_lookback, 0)
//   onesweep_kernel               <<<ceil(10432 / 9728) = 2, 512>>>(d_lookback, d_ctrs, nullptr, d_bins, keys_out,
//                                                                    keys_in, nullptr, nullptr, 10432, 0, 8)
// All with programmatic dependent launch (PDL) enabled; the launch line cannot say so.
//
// lemma: shape keys_in 10432
// lemma: shape keys_out 10432
// lemma: shape d_ctrs 1
// lemma: shape d_bins 256
// lemma: shape d_lookback 512
// lemma: shape d_lookback_alias 512
// lemma: launch DeviceRadixSortInitKernel_int_uint grid 1 block 256
// lemma: launch DeviceRadixSortHistogramKernel grid 2112 block 128
// lemma: launch DeviceRadixSortExclusiveSumKernel grid 1 block 256
// lemma: launch DeviceRadixSortInitKernel_int_int grid 2 block 256
// lemma: launch DeviceRadixSortOnesweepKernel grid 2 block 512

// ---------------------------------------------------------------------------------------------------------------
// Minimal declarations for calls that stay calls (not inlined; blockers in NOTES.md)
// ---------------------------------------------------------------------------------------------------------------

// CUDA device runtime (cuda_device_runtime_api.h): what _CCCL_PDL_GRID_DEPENDENCY_SYNC() and
// _CCCL_PDL_TRIGGER_NEXT_LAUNCH() expand to on SM90 (libcudacxx cuda/std/__cccl/cuda_capabilities.h)
extern "C" __device__ void cudaGridDependencySynchronize(void);
extern "C" __device__ void cudaTriggerProgrammaticLaunchCompletion(void);

// placement new (<new>), used by LoadDirectWarpStriped
__device__ void* operator new(unsigned long, void* __p) noexcept;

// libcu++ (cuda::std, cuda::ptx): declarations only
namespace cuda {
namespace std {
__device__ int countl_zero(unsigned int __t) noexcept;
__device__ int popcount(unsigned int __t) noexcept;
__device__ int* to_address(int* __p) noexcept;
template <class _Tp>
__host__ __device__ constexpr const _Tp& min(const _Tp& __a, const _Tp& __b);
template <class _Tp>
__host__ __device__ constexpr const _Tp& max(const _Tp& __a, const _Tp& __b);
template <class _Tp = void>
struct plus;
template <>
struct plus<void>
{
  template <class _T1, class _T2>
  __device__ auto operator()(_T1&& __t1, _T2&& __t2) const -> decltype(__t1 + __t2);
};
} // namespace std
template <class _Tp>
__host__ __device__ constexpr _Tp ceil_div(const _Tp __a, const _Tp __b) noexcept;
namespace ptx {
__device__ unsigned int get_sreg_laneid();
__device__ unsigned int get_sreg_lanemask_le();
__device__ void exit();
} // namespace ptx
} // namespace cuda

// cub/block/block_scan.cuh: the algorithm enum (verbatim values) and a declaration of cub::BlockScan
// (BlockScanRaking / BlockScanWarpScans are not inlined)
enum BlockScanAlgorithm // NOLINT(cppcoreguidelines-use-enum-class)
{
  BLOCK_SCAN_RAKING,
  BLOCK_SCAN_RAKING_MEMOIZE,
  BLOCK_SCAN_WARP_SCANS,
};

template <typename T, int BlockDimX, BlockScanAlgorithm Algorithm = BLOCK_SCAN_RAKING>
class BlockScan
{
public:
  struct TempStorage
  {
    T storage[BlockDimX]; // placeholder layout: the real BlockScanRaking storage is not inlined
  };
  __device__ BlockScan(TempStorage& temp_storage);
  template <int ItemsPerThread>
  __device__ void ExclusiveSum(T (&input)[ItemsPerThread], T (&output)[ItemsPerThread]);
};

// ---------------------------------------------------------------------------------------------------------------
// cub/util_arch.cuh lines 99-100 (CUB_PTX_WARP_THREADS = 32, CUB_PTX_LOG_WARP_THREADS = 5)
// ---------------------------------------------------------------------------------------------------------------
inline constexpr int warp_threads      = 32;
inline constexpr int log2_warp_threads = 5;

// ---------------------------------------------------------------------------------------------------------------
// cub/thread/thread_load.cuh lines 50-59, cub/thread/thread_store.cuh lines 40-48
// ---------------------------------------------------------------------------------------------------------------
enum CacheLoadModifier // NOLINT(cppcoreguidelines-use-enum-class)
{
  LOAD_DEFAULT, ///< Default (no modifier)
  LOAD_CA, ///< Cache at all levels
  LOAD_CG, ///< Cache at global level
  LOAD_CS, ///< Cache streaming (likely to be accessed once)
  LOAD_CV, ///< Cache as volatile (including cached system lines)
  LOAD_LDG, ///< Cache as texture
  LOAD_VOLATILE, ///< Volatile (any memory space)
};

enum CacheStoreModifier // NOLINT(cppcoreguidelines-use-enum-class)
{
  STORE_DEFAULT, ///< Default (no modifier)
  STORE_WB, ///< Cache write-back all coherent levels
  STORE_CG, ///< Cache at global level
  STORE_CS, ///< Cache streaming (likely to be accessed once)
  STORE_WT, ///< Cache write-through (to system memory)
  STORE_VOLATILE, ///< Volatile shared (any memory space)
};

// cub/thread/thread_load.cuh lines 397-408: ThreadLoad<LOAD_VOLATILE, int*> (primitive T, contiguous iterator)
__device__ __forceinline__ int ThreadLoad_LOAD_VOLATILE(int* itr)
{
  using T = int;
  return *reinterpret_cast<const volatile T*>(::cuda::std::to_address(itr));
}

// cub/thread/thread_store.cuh lines 324-335: ThreadStore<STORE_VOLATILE, int*, int> (primitive T)
__device__ __forceinline__ void ThreadStore_STORE_VOLATILE(int* itr, int val)
{
  using T = int;
  *reinterpret_cast<volatile T*>(::cuda::std::to_address(itr)) = val;
}

// cub/thread/thread_reduce.cuh lines 418-434: ThreadReduce<unsigned int[1], cuda::std::plus<>, unsigned int,
// unsigned int> (length == 1)
__device__ __forceinline__ unsigned int ThreadReduce(const unsigned int (&input)[1], ::cuda::std::plus<> reduction_op)
{
  using AccumT = unsigned int;
  return static_cast<AccumT>(input[0]);
}

// ---------------------------------------------------------------------------------------------------------------
// cub/detail/null_type.cuh lines 24-48
// ---------------------------------------------------------------------------------------------------------------
struct NullType
{
  using value_type = NullType;

  NullType() = default;

  template <typename T>
  __host__ __device__ __forceinline__ explicit NullType(const T&)
  {}

  template <typename T>
  __host__ __device__ __forceinline__ NullType& operator=(const T&)
  {
    return *this;
  }

  __host__ __device__ friend __forceinline__ bool operator==(const NullType&, const NullType&)
  {
    return true;
  }

  __host__ __device__ friend __forceinline__ bool operator!=(const NullType&, const NullType&)
  {
    return false;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// cub/detail/numeric_traits.cuh lines 59-79: BaseTraits<UNSIGNED_INTEGER, true, unsigned char, unsigned char>,
// which is Traits<unsigned char> (NumericTraits<unsigned char>)
// ---------------------------------------------------------------------------------------------------------------
struct Traits
{
  using UnsignedBitsT = unsigned char;

  using UnsignedBits                       = UnsignedBitsT;
  static constexpr UnsignedBits LOWEST_KEY = UnsignedBits(0);
  static constexpr UnsignedBits MAX_KEY    = UnsignedBits(-1);

  __host__ __device__ static __forceinline__ UnsignedBits TwiddleIn(UnsignedBits key)
  {
    return key;
  }

  __host__ __device__ static __forceinline__ UnsignedBits TwiddleOut(UnsignedBits key)
  {
    return key;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// cub/block/radix_rank_sort_operations.cuh
// ---------------------------------------------------------------------------------------------------------------

// lines 54-66: BaseDigitExtractor<unsigned char, IsFP = false>
struct BaseDigitExtractor
{
  using TraitsT      = Traits;
  using UnsignedBits = TraitsT::UnsignedBits;

  __host__ __device__ static __forceinline__ UnsignedBits ProcessFloatMinusZero(UnsignedBits key)
  {
    return key;
  }
};

// lines 105-127: ShiftDigitExtractor<unsigned char>
struct ShiftDigitExtractor : BaseDigitExtractor
{
  using BaseDigitExtractor::UnsignedBits;

  unsigned int bit_start;
  unsigned int mask; // NOLINT(modernize-use-default-member-init)

  explicit __device__ __forceinline__ ShiftDigitExtractor(unsigned int bit_start = 0, unsigned int num_bits = 0)
      : bit_start(bit_start)
      , mask((1 << num_bits) - 1)
  {}

  __device__ __forceinline__ unsigned int Digit(UnsignedBits key) const
  {
    return (unsigned int)(this->ProcessFloatMinusZero(key) >> UnsignedBits(bit_start)) & mask;
  }
};

// lines 132-140: identity_decomposer_t (its operator() is never instantiated for a fundamental key)
struct identity_decomposer_t
{};

// lines 191-204: bit_ordered_conversion_policy_t<unsigned char>
struct bit_ordered_conversion_policy_t
{
  using bit_ordered_type = Traits::UnsignedBits;

  __host__ __device__ static bit_ordered_type to_bit_ordered(identity_decomposer_t, bit_ordered_type val)
  {
    return Traits::TwiddleIn(val);
  }

  __host__ __device__ static bit_ordered_type from_bit_ordered(identity_decomposer_t, bit_ordered_type val)
  {
    return Traits::TwiddleOut(val);
  }
};

// lines 207-215: bit_ordered_inversion_policy_t<unsigned char>
struct bit_ordered_inversion_policy_t
{
  using bit_ordered_type = Traits::UnsignedBits;

  __host__ __device__ static bit_ordered_type inverse(identity_decomposer_t, bit_ordered_type val)
  {
    return ~val;
  }
};

// lines 218-249: traits_t<unsigned char, true>
struct traits_t
{
  using bit_ordered_type              = Traits::UnsignedBits;
  using bit_ordered_conversion_policy = bit_ordered_conversion_policy_t;
  using bit_ordered_inversion_policy  = bit_ordered_inversion_policy_t;

  using digit_extractor_t = ShiftDigitExtractor;

  __host__ __device__ static bit_ordered_type min_raw_binary_key(identity_decomposer_t)
  {
    return Traits::LOWEST_KEY;
  }

  __host__ __device__ static bit_ordered_type max_raw_binary_key(identity_decomposer_t)
  {
    return Traits::MAX_KEY;
  }

  __host__ __device__ static int default_end_bit(identity_decomposer_t)
  {
    return sizeof(unsigned char) * 8;
  }

  __host__ __device__ static digit_extractor_t digit_extractor(int begin_bit, int num_bits, identity_decomposer_t)
  {
    return ShiftDigitExtractor(begin_bit, num_bits);
  }
};

// lines 531-571: RadixSortTwiddle<false, unsigned char>
struct RadixSortTwiddle
{
private:
  using traits                        = traits_t;
  using bit_ordered_type              = traits::bit_ordered_type;
  using bit_ordered_conversion_policy = traits::bit_ordered_conversion_policy;
  using bit_ordered_inversion_policy  = traits::bit_ordered_inversion_policy;
  static constexpr bool IsDescending  = false;

public:
  __host__ __device__ static __forceinline__ //
  bit_ordered_type In(bit_ordered_type key, identity_decomposer_t decomposer = {})
  {
    key = bit_ordered_conversion_policy::to_bit_ordered(decomposer, key);
    return key;
  }

  __host__ __device__ static __forceinline__ //
  bit_ordered_type Out(bit_ordered_type key, identity_decomposer_t decomposer = {})
  {
    key = bit_ordered_conversion_policy::from_bit_ordered(decomposer, key);
    return key;
  }

  __host__ __device__ static __forceinline__ //
  bit_ordered_type DefaultKey(identity_decomposer_t decomposer = {})
  {
    return IsDescending ? traits::min_raw_binary_key(decomposer) : traits::max_raw_binary_key(decomposer);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// cub/block/block_load.cuh, cub/block/block_store.cuh: direct (warp-)striped I/O, instantiated
// ---------------------------------------------------------------------------------------------------------------

// block_load.cuh lines 366-375: LoadDirectStriped<128, unsigned char, 16, const unsigned char*>
__device__ __forceinline__ void
LoadDirectStriped(int linear_tid, const unsigned char* block_src_it, unsigned char (&dst_items)[16])
{
  constexpr int ThreadsPerBlock = 128;
  constexpr int ItemsPerThread  = 16;
#pragma unroll
  for (int i = 0; i < ItemsPerThread; i++)
  {
    dst_items[i] = block_src_it[linear_tid + (i * ThreadsPerBlock)]; // NOLINT(bugprone-misplaced-widening-cast)
  }
}

// block_load.cuh lines 559-573
__device__ __forceinline__ void LoadDirectStriped(
  int linear_tid, const unsigned char* block_src_it, unsigned char (&dst_items)[16], int block_items_end)
{
  constexpr int ThreadsPerBlock = 128;
  constexpr int ItemsPerThread  = 16;
#pragma unroll
  for (int i = 0; i < ItemsPerThread; i++)
  {
    const auto src_pos = linear_tid + (i * ThreadsPerBlock);
    if (src_pos < block_items_end)
    {
      dst_items[i] = block_src_it[src_pos];
    }
  }
}

// block_load.cuh lines 612-628
__device__ __forceinline__ void LoadDirectStriped(
  int linear_tid,
  const unsigned char* block_src_it,
  unsigned char (&dst_items)[16],
  int block_items_end,
  unsigned char oob_default)
{
  constexpr int ItemsPerThread = 16;
#pragma unroll
  for (int i = 0; i < ItemsPerThread; i++)
  {
    dst_items[i] = oob_default;
  }

  LoadDirectStriped(linear_tid, block_src_it, dst_items, block_items_end);
}

// block_load.cuh lines 667-682: LoadDirectWarpStriped<unsigned char, 19, const unsigned char*>
__device__ __forceinline__ void
LoadDirectWarpStriped(int linear_tid, const unsigned char* block_src_it, unsigned char (&dst_items)[19])
{
  using T                      = unsigned char;
  constexpr int ItemsPerThread = 19;
  const int tid                = linear_tid & (warp_threads - 1);
  const int wid                = linear_tid >> log2_warp_threads;
  const int warp_offset        = wid * warp_threads * ItemsPerThread;

  // Load directly in warp-striped order
#pragma unroll
  for (int i = 0; i < ItemsPerThread; i++)
  {
    new (&dst_items[i]) T(block_src_it[warp_offset + tid + (i * warp_threads)]); // NOLINT(bugprone-misplaced-widening-cast)
  }
}

// block_load.cuh lines 719-738
__device__ __forceinline__ void LoadDirectWarpStriped(
  int linear_tid, const unsigned char* block_src_it, unsigned char (&dst_items)[19], int block_items_end)
{
  using T                      = unsigned char;
  constexpr int ItemsPerThread = 19;
  const int tid                = linear_tid & (warp_threads - 1);
  const int wid                = linear_tid >> log2_warp_threads;
  const int warp_offset        = wid * warp_threads * ItemsPerThread;

  // Load directly in warp-striped order
#pragma unroll
  for (int i = 0; i < ItemsPerThread; i++)
  {
    const auto src_pos = warp_offset + tid + (i * warp_threads);
    if (src_pos < block_items_end)
    {
      new (&dst_items[i]) T(block_src_it[src_pos]);
    }
  }
}

// block_load.cuh lines 779-796
__device__ __forceinline__ void LoadDirectWarpStriped(
  int linear_tid,
  const unsigned char* block_src_it,
  unsigned char (&dst_items)[19],
  int block_items_end,
  unsigned char oob_default)
{
  constexpr int ItemsPerThread = 19;
  // Load directly in warp-striped order
#pragma unroll
  for (int i = 0; i < ItemsPerThread; i++)
  {
    dst_items[i] = oob_default;
  }

  LoadDirectWarpStriped(linear_tid, block_src_it, dst_items, block_items_end);
}

// block_store.cuh lines 348-364: StoreDirectWarpStriped<unsigned char, 19, unsigned char*>
__device__ __forceinline__ void
StoreDirectWarpStriped(int linear_tid, unsigned char* block_itr, unsigned char (&items)[19])
{
  using OutputIteratorT        = unsigned char*;
  constexpr int ItemsPerThread = 19;
  const int tid                = linear_tid & (warp_threads - 1);
  const int wid                = linear_tid >> log2_warp_threads;
  const int warp_offset        = wid * warp_threads * ItemsPerThread;

  OutputIteratorT thread_itr = block_itr + warp_offset + tid;

  // Store directly in warp-striped order
#pragma unroll
  for (int ITEM = 0; ITEM < ItemsPerThread; ITEM++)
  {
    thread_itr[(ITEM * warp_threads)] = items[ITEM]; // NOLINT(bugprone-misplaced-widening-cast)
  }
}

// block_store.cuh lines 402-421
__device__ __forceinline__ void
StoreDirectWarpStriped(int linear_tid, unsigned char* block_itr, unsigned char (&items)[19], int valid_items)
{
  using OutputIteratorT        = unsigned char*;
  constexpr int ItemsPerThread = 19;
  const int tid                = linear_tid & (warp_threads - 1);
  const int wid                = linear_tid >> log2_warp_threads;
  const int warp_offset        = wid * warp_threads * ItemsPerThread;

  OutputIteratorT thread_itr = block_itr + warp_offset + tid;

  // Store directly in warp-striped order
#pragma unroll
  for (int ITEM = 0; ITEM < ItemsPerThread; ITEM++)
  {
    if (warp_offset + tid + (ITEM * warp_threads) < valid_items)
    {
      thread_itr[(ITEM * warp_threads)] = items[ITEM]; // NOLINT(bugprone-misplaced-widening-cast)
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// cub/util_ptx.cuh lines 438-469 (warp_matcher_t<8, 32>::match_any) and 477-481 (MatchAny<8>)
// ---------------------------------------------------------------------------------------------------------------
struct warp_matcher_t
{
  static constexpr int LabelBits = 8;

  // match.any.sync.b32 is slower when matching a few bits
  // using a ballot loop instead
  __device__ static unsigned int match_any(unsigned int label)
  {
    unsigned int retval;

    // Extract masks of common threads for each bit
#pragma unroll
    for (int BIT = 0; BIT < LabelBits; ++BIT)
    {
      unsigned int mask;
      const unsigned int current_bit = 1 << BIT;
      asm("{\n"
          "    .reg .pred p;\n"
          "    and.b32 %0, %1, %2;"
          "    setp.ne.u32 p, %0, 0;\n"
          "    vote.ballot.sync.b32 %0, p, 0xffffffff;\n"
          "    @!p not.b32 %0, %0;\n"
          "}\n"
          : "=r"(mask)
          : "r"(label), "r"(current_bit));

      // Remove peers who differ
      retval = (BIT == 0) ? mask : retval & mask;
    }

    return retval;
  }
};

__device__ inline unsigned int MatchAny(unsigned int label)
{
  return warp_matcher_t::match_any(label);
}

// ---------------------------------------------------------------------------------------------------------------
// cub/block/block_radix_rank.cuh
// ---------------------------------------------------------------------------------------------------------------

// lines 52-73
enum RadixRankAlgorithm // NOLINT(cppcoreguidelines-use-enum-class)
{
  RADIX_RANK_BASIC,
  RADIX_RANK_MEMOIZE,
  RADIX_RANK_MATCH,
  RADIX_RANK_MATCH_EARLY_COUNTS_ANY,
  RADIX_RANK_MATCH_EARLY_COUNTS_ATOMIC_OR
};

// lines 151-158: warp_in_block_matcher_t<8, PartialWarpThreads = 0, PartialWarpId = 15>
struct warp_in_block_matcher_t
{
  __device__ static unsigned int match_any(unsigned int label, unsigned int warp_id)
  {
    return MatchAny(label);
  }
};

// lines 906-910
enum WarpMatchAlgorithm // NOLINT(cppcoreguidelines-use-enum-class)
{
  WARP_MATCH_ANY,
  WARP_MATCH_ATOMIC_OR
};

struct CountsCallback;

// lines 918-1222: BlockRadixRankMatchEarlyCounts<512, 8, false, BLOCK_SCAN_RAKING_MEMOIZE, WARP_MATCH_ANY, 1>
// (RankKeys with UnsignedBits = unsigned char, KeysPerThread = 19, DigitExtractorT = ShiftDigitExtractor,
// CountsCallback = AgentRadixSortOnesweep::CountsCallback; member bodies defined below the agent)
struct BlockRadixRankMatchEarlyCounts
{
  static constexpr int BlockDimX                         = 512;
  static constexpr int RadixBits                         = 8;
  static constexpr bool IsDescending                     = false;
  static constexpr BlockScanAlgorithm InnerScanAlgorithm = BLOCK_SCAN_RAKING_MEMOIZE;
  static constexpr WarpMatchAlgorithm MatchAlgorithm     = WARP_MATCH_ANY;
  static constexpr int NumParts                          = 1;

  // constants
  static constexpr int BLOCK_THREADS           = BlockDimX;
  static constexpr int RADIX_DIGITS            = 1 << RadixBits;
  static constexpr int BINS_PER_THREAD         = (RADIX_DIGITS + BLOCK_THREADS - 1) / BLOCK_THREADS;
  static constexpr int BINS_TRACKED_PER_THREAD = BINS_PER_THREAD;
  static constexpr int FULL_BINS               = BINS_PER_THREAD * BLOCK_THREADS == RADIX_DIGITS;
  static constexpr int WARP_THREADS            = warp_threads;
  static constexpr int PARTIAL_WARP_THREADS    = BLOCK_THREADS % WARP_THREADS;
  static constexpr int BLOCK_WARPS             = BLOCK_THREADS / WARP_THREADS;
  static constexpr int PARTIAL_WARP_ID         = BLOCK_WARPS - 1;
  static constexpr int WARP_MASK               = ~0;
  static constexpr int NUM_MATCH_MASKS         = MatchAlgorithm == WARP_MATCH_ATOMIC_OR ? BLOCK_WARPS : 0;
  // Guard against declaring zero-sized array:
  static constexpr int MATCH_MASKS_ALLOC_SIZE = NUM_MATCH_MASKS < 1 ? 1 : NUM_MATCH_MASKS;

  // TODO: handle RADIX_DIGITS % WARP_THREADS != 0 if it becomes necessary
  static_assert(NumParts == 1 || RADIX_DIGITS % WARP_THREADS == 0,
                "BlockRadixRankMatchEarlyCounts: 2^RadixBits must be a multiple of the warp size (32) if NumParts > 1 "
                "(e.g., RadixSortPolicy: onesweep.radix_bits must be at least 5 if onesweep.rank_private_partitions > "
                "1)");

  // types
  using BlockScan = ::BlockScan<int, BLOCK_THREADS, InnerScanAlgorithm>;

  struct TempStorage
  {
    union
    {
      int warp_offsets[BLOCK_WARPS][RADIX_DIGITS];
      int warp_histograms[BLOCK_WARPS][RADIX_DIGITS][NumParts];
    };

    unsigned int match_masks[MATCH_MASKS_ALLOC_SIZE][RADIX_DIGITS];

    typename BlockScan::TempStorage prefix_tmp;
  };

  TempStorage& temp_storage;

  // internal ranking implementation
  struct BlockRadixRankMatchInternal;

  __device__ __forceinline__ BlockRadixRankMatchEarlyCounts(TempStorage& temp_storage)
      : temp_storage(temp_storage)
  {}

  /**
   * @brief Rank keys. For the lower @p RADIX_DIGITS threads, digit counts for each digit are
   *        provided for the corresponding thread.
   */
  __device__ __forceinline__ void RankKeys(
    unsigned char (&keys)[19],
    int (&ranks)[19],
    ShiftDigitExtractor digit_extractor,
    int (&exclusive_digit_prefix)[BINS_PER_THREAD],
    CountsCallback callback);
};

// ---------------------------------------------------------------------------------------------------------------
// cub/agent/agent_radix_sort_onesweep.cuh (pinned range L159-L765)
// ---------------------------------------------------------------------------------------------------------------

// lines 46-63
enum RadixSortStoreAlgorithm // NOLINT(cppcoreguidelines-use-enum-class)
{
  RADIX_SORT_STORE_DIRECT,
  RADIX_SORT_STORE_ALIGNED
};

// lines 105-125: agent_radix_sort_onesweep_policy<0, 0, void, 1, RADIX_RANK_MATCH_EARLY_COUNTS_ANY,
// BLOCK_SCAN_RAKING_MEMOIZE, RADIX_SORT_STORE_DIRECT, 8, NoScaling<512, 19>> (kernel_radix_sort.cuh lines 552-561)
struct agent_radix_sort_onesweep_policy
{
  // NoScaling<512, 19> (cub/util_arch.cuh lines 170-175)
  static constexpr int ITEMS_PER_THREAD = 19;
  static constexpr int BLOCK_THREADS    = 512;

  static constexpr int RANK_NUM_PARTS                      = 1;
  static constexpr int RADIX_BITS                          = 8;
  static constexpr RadixRankAlgorithm RANK_ALGORITHM       = RADIX_RANK_MATCH_EARLY_COUNTS_ANY;
  static constexpr BlockScanAlgorithm SCAN_ALGORITHM       = BLOCK_SCAN_RAKING_MEMOIZE;
  static constexpr RadixSortStoreAlgorithm STORE_ALGORITHM = RADIX_SORT_STORE_DIRECT;
};

// cub/detail/uninitialized.cuh lines 26-45, Uninitialized<AgentRadixSortOnesweep::TempStorage_>
// (UnitWord<T>::DeviceWord: unsigned int for a 4-byte-aligned TempStorage_; see NOTES.md)
template <typename T>
struct Uninitialized;

// lines 159-762: AgentRadixSortOnesweep<agent_radix_sort_onesweep_policy, false, unsigned char, NullType,
// unsigned int, int, identity_decomposer_t>
struct AgentRadixSortOnesweep
{
  using AgentRadixSortOnesweepPolicy = agent_radix_sort_onesweep_policy;
  static constexpr bool IsDescending = false;
  using KeyT                         = unsigned char;
  using ValueT                       = NullType;
  using OffsetT                      = unsigned int;
  using PortionOffsetT               = int;
  using DecomposerT                  = identity_decomposer_t;

  // constants
  static constexpr int ITEMS_PER_THREAD      = AgentRadixSortOnesweepPolicy::ITEMS_PER_THREAD;
  static constexpr bool KEYS_ONLY            = true;
  static constexpr int BLOCK_THREADS         = AgentRadixSortOnesweepPolicy::BLOCK_THREADS;
  static constexpr int RANK_NUM_PARTS        = AgentRadixSortOnesweepPolicy::RANK_NUM_PARTS;
  static constexpr int TILE_ITEMS            = BLOCK_THREADS * ITEMS_PER_THREAD;
  static constexpr int RADIX_BITS            = AgentRadixSortOnesweepPolicy::RADIX_BITS;
  static constexpr int RADIX_DIGITS          = 1 << RADIX_BITS;
  static constexpr int BINS_PER_THREAD       = (RADIX_DIGITS + BLOCK_THREADS - 1) / BLOCK_THREADS;
  static constexpr bool FULL_BINS            = BINS_PER_THREAD * BLOCK_THREADS == RADIX_DIGITS;
  static constexpr int WARP_THREADS          = warp_threads;
  static constexpr int BLOCK_WARPS           = BLOCK_THREADS / WARP_THREADS;
  static constexpr int WARP_MASK             = ~0;
  static constexpr int LOOKBACK_PARTIAL_MASK = 1 << ((PortionOffsetT(sizeof(PortionOffsetT)) * 8) - 2);
  static constexpr int LOOKBACK_GLOBAL_MASK  = 1 << ((PortionOffsetT(sizeof(PortionOffsetT)) * 8) - 1);
  static constexpr int LOOKBACK_KIND_MASK    = LOOKBACK_PARTIAL_MASK | LOOKBACK_GLOBAL_MASK;
  static constexpr int LOOKBACK_VALUE_MASK   = ~LOOKBACK_KIND_MASK;

  using traits                 = traits_t;
  using bit_ordered_type       = traits::bit_ordered_type;
  using bit_ordered_conversion = traits::bit_ordered_conversion_policy;

  using fundamental_digit_extractor_t = ShiftDigitExtractor;
  using digit_extractor_t             = traits::digit_extractor_t;

  using AtomicOffsetT = PortionOffsetT;

  static constexpr RadixRankAlgorithm RANK_ALGORITHM = AgentRadixSortOnesweepPolicy::RANK_ALGORITHM;
  static constexpr BlockScanAlgorithm SCAN_ALGORITHM = AgentRadixSortOnesweepPolicy::SCAN_ALGORITHM;
  static constexpr RadixSortStoreAlgorithm STORE_ALGORITHM =
    sizeof(bit_ordered_type) == sizeof(unsigned int)
      ? AgentRadixSortOnesweepPolicy::STORE_ALGORITHM
      : RADIX_SORT_STORE_DIRECT;

  using Twiddle = RadixSortTwiddle;

  static_assert(RANK_ALGORITHM == RADIX_RANK_MATCH || RANK_ALGORITHM == RADIX_RANK_MATCH_EARLY_COUNTS_ANY
                  || RANK_ALGORITHM == RADIX_RANK_MATCH_EARLY_COUNTS_ATOMIC_OR,
                "for onesweep agent, the ranking algorithm must warp-strided key arrangement");

  // The warp-striped loads and stores, the warp-aligned scatter and BlockRadixRankMatchEarlyCounts require full warps
  static_assert(BLOCK_THREADS % WARP_THREADS == 0,
                "RadixSortPolicy: onesweep.threads_per_block must be a multiple of the warp size (32)");

  // LookbackGlobal() is executed by the threads owning a digit and uses __ballot_sync() on full warps. This also
  // ensures RADIX_DIGITS is a multiple of the warp size, which BlockRadixRankMatchEarlyCounts requires for
  // RANK_NUM_PARTS > 1.
  static_assert(RADIX_DIGITS % BINS_PER_THREAD == 0 && (RADIX_DIGITS / BINS_PER_THREAD) % WARP_THREADS == 0,
                "RadixSortPolicy: the number of threads owning digits, 2^onesweep.radix_bits / "
                "ceil(2^onesweep.radix_bits / onesweep.threads_per_block), must be a multiple of 32");

  using BlockRadixRankT = BlockRadixRankMatchEarlyCounts;

  // temporary storage
  struct TempStorage_
  {
    union
    {
      bit_ordered_type keys_out[TILE_ITEMS];
      ValueT values_out[TILE_ITEMS];
      BlockRadixRankT::TempStorage rank_temp_storage;
    };
    union
    {
      OffsetT global_offsets[RADIX_DIGITS];
      PortionOffsetT block_idx;
    };
  };

  using TempStorage = Uninitialized<TempStorage_>;

  // thread variables
  TempStorage_& s;

  // kernel parameters
  AtomicOffsetT* d_lookback;
  AtomicOffsetT* d_ctrs;
  OffsetT* d_bins_out;
  const OffsetT* d_bins_in;
  bit_ordered_type* d_keys_out;
  const bit_ordered_type* d_keys_in;
  ValueT* d_values_out;
  const ValueT* d_values_in;
  PortionOffsetT num_items;
  int current_bit;
  int num_bits;

  // other thread variables
  int warp;
  int lane;
  DecomposerT decomposer;
  PortionOffsetT block_idx;
  bool full_block;

  __device__ __forceinline__ digit_extractor_t digit_extractor()
  {
    return traits::digit_extractor(current_bit, num_bits, decomposer);
  }

  // helper methods
  __device__ __forceinline__ unsigned int Digit(bit_ordered_type key)
  {
    return digit_extractor().Digit(key);
  }

  __device__ __forceinline__ int ThreadBin(int u)
  {
    return (threadIdx.x * BINS_PER_THREAD) + u;
  }

  __device__ __forceinline__ void LookbackPartial(int (&bins)[BINS_PER_THREAD])
  {
#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      const int bin = ThreadBin(u);
      if (FULL_BINS || bin < RADIX_DIGITS)
      {
        // write the local sum into the bin
        AtomicOffsetT& loc   = d_lookback[(block_idx * RADIX_DIGITS) + bin];
        PortionOffsetT value = bins[u] | LOOKBACK_PARTIAL_MASK;
        ThreadStore_STORE_VOLATILE(&loc, value);
      }
    }
  }

  __device__ __forceinline__ void LookbackGlobal(int (&bins)[BINS_PER_THREAD])
  {
#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      const int bin = ThreadBin(u);
      if (FULL_BINS || bin < RADIX_DIGITS)
      {
        PortionOffsetT inc_sum = bins[u];
        int want_mask          = ~0;
        // backtrack as long as necessary
        for (PortionOffsetT block_jdx = block_idx - 1; block_jdx >= 0; --block_jdx)
        {
          // wait for some value to appear
          PortionOffsetT value_j = 0;
          AtomicOffsetT& loc_j   = d_lookback[(block_jdx * RADIX_DIGITS) + bin];
          do
          {
            __threadfence_block(); // prevent hoisting loads from loop
            value_j = ThreadLoad_LOAD_VOLATILE(&loc_j);
          } while (value_j == 0);

          inc_sum += value_j & LOOKBACK_VALUE_MASK;
          want_mask = __ballot_sync(want_mask, (value_j & LOOKBACK_GLOBAL_MASK) == 0);
          if (value_j & LOOKBACK_GLOBAL_MASK)
          {
            break;
          }
        }
        AtomicOffsetT& loc_i   = d_lookback[(block_idx * RADIX_DIGITS) + bin];
        PortionOffsetT value_i = inc_sum | LOOKBACK_GLOBAL_MASK;
        ThreadStore_STORE_VOLATILE(&loc_i, value_i);
        s.global_offsets[bin] += inc_sum - bins[u];
      }
    }
    cudaTriggerProgrammaticLaunchCompletion();
  }

  __device__ __forceinline__ void LoadKeys(OffsetT tile_offset, bit_ordered_type (&keys)[ITEMS_PER_THREAD])
  {
    if (full_block)
    {
      LoadDirectWarpStriped(threadIdx.x, d_keys_in + tile_offset, keys);
    }
    else
    {
      LoadDirectWarpStriped(
        threadIdx.x, d_keys_in + tile_offset, keys, num_items - tile_offset, Twiddle::DefaultKey(decomposer));
    }

#pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u)
    {
      keys[u] = Twiddle::In(keys[u], decomposer);
    }
  }

  /** Checks whether "short-circuiting" is possible. Short-circuiting happens
   * if all TILE_ITEMS keys fall into the same bin, i.e. have the same digit
   * value (note that it only happens for full tiles). If short-circuiting is
   * performed, the part of the ranking algorithm after the CountsCallback, as
   * well as the rest of the sorting (e.g. scattering keys and values to
   * shared and global memory) are skipped; updates related to decoupled
   * look-back are still performed. Instead, the keys assigned to the current
   * thread block are written cooperatively into a contiguous location in
   * d_keys_out corresponding to their digit. The values (if also sorting
   * values) assigned to the current thread block are similarly copied from
   * d_values_in to d_values_out. */
  __device__ __forceinline__ void
  TryShortCircuit(bit_ordered_type (&keys)[ITEMS_PER_THREAD], int (&bins)[BINS_PER_THREAD])
  {
    // check if any bin can be short-circuited
    bool short_circuit = false;

#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      if (FULL_BINS || ThreadBin(u) < RADIX_DIGITS)
      {
        short_circuit = short_circuit || bins[u] == TILE_ITEMS;
      }
    }
    short_circuit = __syncthreads_or(short_circuit);
    if (!short_circuit)
    {
      return;
    }

    ShortCircuitCopy(keys, bins);
  }

  __device__ __forceinline__ void
  ShortCircuitCopy(bit_ordered_type (&keys)[ITEMS_PER_THREAD], int (&bins)[BINS_PER_THREAD])
  {
    // short-circuit handling; note that global look-back is still required

    // compute offsets
    const unsigned int common_bin = Digit(keys[0]);
    int offsets[BINS_PER_THREAD];

#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      const int bin = ThreadBin(u);
      offsets[u]    = bin > common_bin ? TILE_ITEMS : 0;
    }

    // global lookback
    LoadBinsToOffsetsGlobal(offsets);
    LookbackGlobal(bins);
    UpdateBinsGlobal(bins, offsets);
    __syncthreads();

    // scatter the keys
    OffsetT global_offset = s.global_offsets[common_bin];

#pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u)
    {
      keys[u] = Twiddle::Out(keys[u], decomposer);
    }
    if (full_block)
    {
      StoreDirectWarpStriped(threadIdx.x, d_keys_out + global_offset, keys);
    }
    else
    {
      const int tile_items = num_items - (block_idx * TILE_ITEMS);
      StoreDirectWarpStriped(threadIdx.x, d_keys_out + global_offset, keys, tile_items);
    }

    // exit early
    ::cuda::ptx::exit();
  }

  __device__ __forceinline__ void
  ScatterKeysShared(bit_ordered_type (&keys)[ITEMS_PER_THREAD], int (&ranks)[ITEMS_PER_THREAD])
  {
    // write to shared memory
#pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u)
    {
      s.keys_out[ranks[u]] = keys[u];
    }
  }

  __device__ __forceinline__ void LoadBinsToOffsetsGlobal(int (&offsets)[BINS_PER_THREAD])
  {
    // global offset - global part
#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      const int bin = ThreadBin(u);
      if (FULL_BINS || bin < RADIX_DIGITS)
      {
        s.global_offsets[bin] = d_bins_in[bin] - offsets[u];
      }
    }
  }

  __device__ __forceinline__ void UpdateBinsGlobal(int (&bins)[BINS_PER_THREAD], int (&offsets)[BINS_PER_THREAD])
  {
    const bool last_block = (block_idx + 1) * TILE_ITEMS >= num_items;
    if (d_bins_out != nullptr && last_block)
    {
#pragma unroll
      for (int u = 0; u < BINS_PER_THREAD; ++u)
      {
        const int bin = ThreadBin(u);
        if (FULL_BINS || bin < RADIX_DIGITS)
        {
          d_bins_out[bin] = s.global_offsets[bin] + offsets[u] + bins[u];
        }
      }
    }
  }

  // ScatterKeysGlobalDirect<FullTile = true>
  __device__ __forceinline__ void ScatterKeysGlobalDirect_true()
  {
    constexpr bool FullTile = true;
    const int tile_items    = FullTile ? TILE_ITEMS : num_items - (block_idx * TILE_ITEMS);

#pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u)
    {
      const int idx              = threadIdx.x + (u * BLOCK_THREADS);
      const bit_ordered_type key = s.keys_out[idx];
      OffsetT global_idx         = idx + s.global_offsets[Digit(key)];
      if (FullTile || idx < tile_items)
      {
        d_keys_out[global_idx] = Twiddle::Out(key, decomposer);
      }
      __syncwarp(WARP_MASK);
    }
  }

  // ScatterKeysGlobalDirect<FullTile = false>
  __device__ __forceinline__ void ScatterKeysGlobalDirect_false()
  {
    constexpr bool FullTile = false;
    const int tile_items    = FullTile ? TILE_ITEMS : num_items - (block_idx * TILE_ITEMS);

#pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u)
    {
      const int idx              = threadIdx.x + (u * BLOCK_THREADS);
      const bit_ordered_type key = s.keys_out[idx];
      OffsetT global_idx         = idx + s.global_offsets[Digit(key)];
      if (FullTile || idx < tile_items)
      {
        d_keys_out[global_idx] = Twiddle::Out(key, decomposer);
      }
      __syncwarp(WARP_MASK);
    }
  }

  __device__ __forceinline__ void ScatterKeysGlobal()
  {
    // write block data to global memory
    if (full_block)
    {
      ScatterKeysGlobalDirect_true();
    }
    else
    {
      ScatterKeysGlobalDirect_false();
    }
  }

  __device__ __forceinline__ void Process();

  __device__ __forceinline__ //
  AgentRadixSortOnesweep(
    TempStorage& temp_storage,
    AtomicOffsetT* d_lookback,
    AtomicOffsetT* d_ctrs,
    OffsetT* d_bins_out,
    const OffsetT* d_bins_in,
    KeyT* d_keys_out,
    const KeyT* d_keys_in,
    ValueT* d_values_out,
    const ValueT* d_values_in,
    PortionOffsetT num_items,
    int current_bit,
    int num_bits,
    DecomposerT decomposer = {});
};

template <>
struct Uninitialized<AgentRadixSortOnesweep::TempStorage_>
{
  using T = AgentRadixSortOnesweep::TempStorage_;

  /// Largest memory-access word evenly dividing T and not increasing the alignment
  using DeviceWord = unsigned int;

  static constexpr unsigned long DATA_SIZE = sizeof(T);
  static constexpr unsigned long WORD_SIZE = sizeof(DeviceWord);
  static constexpr unsigned long WORDS     = DATA_SIZE / WORD_SIZE;
  static_assert(DATA_SIZE % WORDS == 0);

  /// Backing storage
  alignas(T) DeviceWord storage[WORDS];

  /// Alias
  __host__ __device__ __forceinline__ T& Alias()
  {
    return reinterpret_cast<T&>(*this);
  }
};

// agent_radix_sort_onesweep.cuh lines 300-328: AgentRadixSortOnesweep::CountsCallback
struct CountsCallback
{
  using AgentT = AgentRadixSortOnesweep;
  static constexpr int BINS_PER_THREAD  = AgentT::BINS_PER_THREAD;
  static constexpr int ITEMS_PER_THREAD = AgentT::ITEMS_PER_THREAD;
  using bit_ordered_type                = AgentT::bit_ordered_type;
  AgentT& agent;
  int (&bins)[BINS_PER_THREAD];
  bit_ordered_type (&keys)[ITEMS_PER_THREAD];
  static constexpr bool EMPTY = false;
  __device__ __forceinline__
  CountsCallback(AgentT& agent, int (&bins)[BINS_PER_THREAD], bit_ordered_type (&keys)[ITEMS_PER_THREAD])
      : agent(agent)
      , bins(bins)
      , keys(keys)
  {}
  __device__ __forceinline__ void operator()(int (&other_bins)[BINS_PER_THREAD])
  {
#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      bins[u] = other_bins[u];
    }

    // Wait for lookback init
    cudaGridDependencySynchronize();
    agent.LookbackPartial(bins);

    agent.TryShortCircuit(keys, bins);
  }
};

// agent_radix_sort_onesweep.cuh lines 687-720: AgentRadixSortOnesweep::Process
__device__ __forceinline__ void AgentRadixSortOnesweep::Process()
{
  // load keys
  // if warp1 < warp2, all elements of warp1 occur before those of warp2
  // in the source array
  bit_ordered_type keys[ITEMS_PER_THREAD];
  LoadKeys(block_idx * TILE_ITEMS, keys); // NOLINT(bugprone-misplaced-widening-cast)

  // rank keys
  int ranks[ITEMS_PER_THREAD];
  int exclusive_digit_prefix[BINS_PER_THREAD];
  int bins[BINS_PER_THREAD];
  BlockRadixRankT(s.rank_temp_storage)
    .RankKeys(keys, ranks, digit_extractor(), exclusive_digit_prefix, CountsCallback(*this, bins, keys));

  // scatter keys in shared memory
  __syncthreads();
  ScatterKeysShared(keys, ranks);

  // compute global offsets
  LoadBinsToOffsetsGlobal(exclusive_digit_prefix);
  LookbackGlobal(bins);
  UpdateBinsGlobal(bins, exclusive_digit_prefix);

  // scatter keys in global memory
  __syncthreads();
  ScatterKeysGlobal();
}

// agent_radix_sort_onesweep.cuh lines 722-761: AgentRadixSortOnesweep constructor
__device__ __forceinline__ //
AgentRadixSortOnesweep::AgentRadixSortOnesweep(
  TempStorage& temp_storage,
  AtomicOffsetT* d_lookback,
  AtomicOffsetT* d_ctrs,
  OffsetT* d_bins_out,
  const OffsetT* d_bins_in,
  KeyT* d_keys_out,
  const KeyT* d_keys_in,
  ValueT* d_values_out,
  const ValueT* d_values_in,
  PortionOffsetT num_items,
  int current_bit,
  int num_bits,
  DecomposerT decomposer)
    : s(temp_storage.Alias())
    , d_lookback(d_lookback)
    , d_ctrs(d_ctrs)
    , d_bins_out(d_bins_out)
    , d_bins_in(d_bins_in)
    , d_keys_out(reinterpret_cast<bit_ordered_type*>(d_keys_out))
    , d_keys_in(reinterpret_cast<const bit_ordered_type*>(d_keys_in))
    , d_values_out(d_values_out)
    , d_values_in(d_values_in)
    , num_items(num_items)
    , current_bit(current_bit)
    , num_bits(num_bits)
    , warp(static_cast<int>(threadIdx.x / WARP_THREADS))
    , lane(static_cast<int>(::cuda::ptx::get_sreg_laneid()))
    , decomposer(decomposer)
{
  // initialization
  if (threadIdx.x == 0)
  {
    s.block_idx = atomicAdd(d_ctrs, 1);
  }
  __syncthreads();
  block_idx  = s.block_idx;
  full_block = (block_idx + 1) * TILE_ITEMS <= num_items;
}

// ---------------------------------------------------------------------------------------------------------------
// block_radix_rank.cuh lines 965-1178: BlockRadixRankMatchEarlyCounts::BlockRadixRankMatchInternal<unsigned char,
// 19, ShiftDigitExtractor, CountsCallback>, and lines 1184-1199: RankKeys
// ---------------------------------------------------------------------------------------------------------------
struct BlockRadixRankMatchEarlyCounts::BlockRadixRankMatchInternal
{
  using UnsignedBits             = unsigned char;
  static constexpr int KeysPerThread = 19;
  using DigitExtractorT          = ShiftDigitExtractor;

  TempStorage& s;
  DigitExtractorT digit_extractor;
  CountsCallback callback;
  int warp;
  int lane;

  __device__ __forceinline__ unsigned int Digit(UnsignedBits key)
  {
    unsigned int digit = digit_extractor.Digit(key);
    return IsDescending ? RADIX_DIGITS - 1 - digit : digit;
  }

  __device__ __forceinline__ int ThreadBin(int u)
  {
    const int bin = (threadIdx.x * BINS_PER_THREAD) + u;
    return IsDescending ? RADIX_DIGITS - 1 - bin : bin;
  }

  __device__ __forceinline__ void ComputeHistogramsWarp(UnsignedBits (&keys)[KeysPerThread])
  {
    // int* warp_offsets = &s.warp_offsets[warp][0];
    int (&warp_histograms)[RADIX_DIGITS][NumParts] = s.warp_histograms[warp];

    // compute warp-private histograms
#pragma unroll
    for (int bin = lane; bin < RADIX_DIGITS; bin += WARP_THREADS)
    {
#pragma unroll
      for (int part = 0; part < NumParts; ++part)
      {
        warp_histograms[bin][part] = 0;
      }
    }
    __syncwarp(WARP_MASK);

    // compute private per-part histograms
    const int part = lane % NumParts;

#pragma unroll
    for (int u = 0; u < KeysPerThread; ++u)
    {
      atomicAdd(&warp_histograms[Digit(keys[u])][part], 1);
    }

    // sum different parts;
    // no extra work is necessary if NumParts == 1
  }

  __device__ __forceinline__ void ComputeOffsetsWarpUpsweep(int (&bins)[BINS_PER_THREAD])
  {
    // sum up warp-private histograms
#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      bins[u]       = 0;
      const int bin = ThreadBin(u);
      if (FULL_BINS || (bin >= 0 && bin < RADIX_DIGITS))
      {
#pragma unroll
        for (int j_warp = 0; j_warp < BLOCK_WARPS; ++j_warp)
        {
          const int warp_offset       = s.warp_offsets[j_warp][bin];
          s.warp_offsets[j_warp][bin] = bins[u];
          bins[u] += warp_offset;
        }
      }
    }
  }

  __device__ __forceinline__ void ComputeOffsetsWarpDownsweep(int (&offsets)[BINS_PER_THREAD])
  {
#pragma unroll
    for (int u = 0; u < BINS_PER_THREAD; ++u)
    {
      const int bin = ThreadBin(u);
      if (FULL_BINS || (bin >= 0 && bin < RADIX_DIGITS))
      {
        const int digit_offset = offsets[u];
#pragma unroll
        for (int j_warp = 0; j_warp < BLOCK_WARPS; ++j_warp)
        {
          s.warp_offsets[j_warp][bin] += digit_offset;
        }
      }
    }
  }

  // ComputeRanksItem(..., constant_t<WARP_MATCH_ANY>)
  __device__ __forceinline__ void ComputeRanksItem(UnsignedBits (&keys)[KeysPerThread], int (&ranks)[KeysPerThread])
  {
    // compute key ranks
    int* warp_offsets = &s.warp_offsets[warp][0];

#pragma unroll
    for (int u = 0; u < KeysPerThread; ++u)
    {
      unsigned int bin      = Digit(keys[u]);
      unsigned int bin_mask = warp_in_block_matcher_t::match_any(bin, warp);
      // TODO(bgruber): __bit_log2 regresses cub.bench.radix_sort.keys.base up to 30% on H200, see cccl_private/#586
      // int leader      = ::cuda::std::__bit_log2(bin_mask);
      const int leader = (WARP_THREADS - 1) - ::cuda::std::countl_zero(bin_mask);
      int warp_offset  = 0;
      const int popc   = ::cuda::std::popcount(bin_mask & ::cuda::ptx::get_sreg_lanemask_le());
      if (lane == leader)
      {
        // atomic is a bit faster
        warp_offset = atomicAdd(&warp_offsets[bin], popc);
      }
      warp_offset = __shfl_sync(WARP_MASK, warp_offset, leader);
      ranks[u]    = warp_offset + popc - 1;
    }
  }

  __device__ __forceinline__ void RankKeys(
    UnsignedBits (&keys)[KeysPerThread], int (&ranks)[KeysPerThread], int (&exclusive_digit_prefix)[BINS_PER_THREAD])
  {
    ComputeHistogramsWarp(keys);

    __syncthreads();
    int bins[BINS_PER_THREAD];
    ComputeOffsetsWarpUpsweep(bins);
    callback(bins);

    BlockScan(s.prefix_tmp).ExclusiveSum(bins, exclusive_digit_prefix);

    ComputeOffsetsWarpDownsweep(exclusive_digit_prefix);
    __syncthreads();
    ComputeRanksItem(keys, ranks);
  }

  __device__ __forceinline__
  BlockRadixRankMatchInternal(TempStorage& temp_storage, DigitExtractorT digit_extractor, CountsCallback callback)
      : s(temp_storage)
      , digit_extractor(digit_extractor)
      , callback(callback)
      , warp(static_cast<int>(threadIdx.x / WARP_THREADS))
      , lane(static_cast<int>(::cuda::ptx::get_sreg_laneid()))
  {}
};

__device__ __forceinline__ void BlockRadixRankMatchEarlyCounts::RankKeys(
  unsigned char (&keys)[19],
  int (&ranks)[19],
  ShiftDigitExtractor digit_extractor,
  int (&exclusive_digit_prefix)[BINS_PER_THREAD],
  CountsCallback callback)
{
  BlockRadixRankMatchInternal internal(temp_storage, digit_extractor, callback);
  internal.RankKeys(keys, ranks, exclusive_digit_prefix);
}

// ---------------------------------------------------------------------------------------------------------------
// cub/agent/agent_radix_sort_histogram.cuh
// ---------------------------------------------------------------------------------------------------------------

// lines 42-68: agent_radix_sort_histogram_policy<128, 16, 1, void, 8>
struct agent_radix_sort_histogram_policy
{
  static constexpr int ThreadsPerBlock   = 128;
  static constexpr int ItemsPerThread    = 16;
  static constexpr int Nominal4bNumParts = 1;
  static constexpr int RadixBits         = 8;

  static constexpr int BLOCK_THREADS    = ThreadsPerBlock;
  static constexpr int ITEMS_PER_THREAD = ItemsPerThread;

  /** NUM_PARTS is the number of private histograms (parts) each histogram is split
   * into. Each warp lane is assigned to a specific part based on the lane
   * ID. However, lanes with the same ID in different warp use the same private
   * histogram. This arrangement helps reduce the degree of conflicts in atomic
   * operations. */
  static constexpr int NUM_PARTS = Nominal4bNumParts; // num_parts_helper<void>(): ComputeT is void

  static constexpr int RADIX_BITS = RadixBits;
};

// lines 89-285: AgentRadixSortHistogram<agent_radix_sort_histogram_policy, false, unsigned char, unsigned int,
// identity_decomposer_t>
struct AgentRadixSortHistogram
{
  using AgentRadixSortHistogramPolicy = agent_radix_sort_histogram_policy;
  static constexpr bool IsDescending  = false;
  using KeyT                          = unsigned char;
  using OffsetT                       = unsigned int;
  using DecomposerT                   = identity_decomposer_t;

  // constants
  static constexpr int ITEMS_PER_THREAD = AgentRadixSortHistogramPolicy::ITEMS_PER_THREAD;
  static constexpr int BLOCK_THREADS    = AgentRadixSortHistogramPolicy::BLOCK_THREADS;
  static constexpr int TILE_ITEMS       = BLOCK_THREADS * ITEMS_PER_THREAD;
  static constexpr int RADIX_BITS       = AgentRadixSortHistogramPolicy::RADIX_BITS;
  static constexpr int RADIX_DIGITS     = 1 << RADIX_BITS;
  static constexpr int MAX_NUM_PASSES   = ((sizeof(KeyT) * 8) + RADIX_BITS - 1) / RADIX_BITS;
  static constexpr int NUM_PARTS        = AgentRadixSortHistogramPolicy::NUM_PARTS;

  using traits                 = traits_t;
  using bit_ordered_type       = traits::bit_ordered_type;
  using bit_ordered_conversion = traits::bit_ordered_conversion_policy;

  using Twiddle             = RadixSortTwiddle;
  using ShmemCounterT       = unsigned int;
  using ShmemAtomicCounterT = ShmemCounterT;

  using fundamental_digit_extractor_t = ShiftDigitExtractor;
  using digit_extractor_t             = traits::digit_extractor_t;

  struct _TempStorage
  {
    ShmemAtomicCounterT bins[MAX_NUM_PASSES][RADIX_DIGITS][NUM_PARTS];
  };

  // cub/detail/uninitialized.cuh lines 26-45, Uninitialized<_TempStorage> (DeviceWord of _TempStorage is unsigned int)
  struct TempStorage
  {
    using T = _TempStorage;

    /// Largest memory-access word evenly dividing T and not increasing the alignment
    using DeviceWord = unsigned int;

    static constexpr unsigned long DATA_SIZE = sizeof(T);
    static constexpr unsigned long WORD_SIZE = sizeof(DeviceWord);
    static constexpr unsigned long WORDS     = DATA_SIZE / WORD_SIZE;
    static_assert(DATA_SIZE % WORDS == 0);

    /// Backing storage
    alignas(T) DeviceWord storage[WORDS];

    /// Alias
    __host__ __device__ __forceinline__ T& Alias()
    {
      return reinterpret_cast<T&>(*this);
    }
  };

  // thread fields
  // shared memory storage
  _TempStorage& s;

  // bins for the histogram
  OffsetT* d_bins_out;

  // data to compute the histogram
  const bit_ordered_type* d_keys_in;

  // number of data items
  OffsetT num_items;

  // begin and end bits for sorting
  int begin_bit, end_bit;

  // number of sorting passes
  int num_passes; // NOLINT(modernize-use-default-member-init)

  DecomposerT decomposer;

  __device__ __forceinline__ AgentRadixSortHistogram(
    TempStorage& temp_storage,
    OffsetT* d_bins_out,
    const KeyT* d_keys_in,
    OffsetT num_items,
    int begin_bit,
    int end_bit,
    DecomposerT decomposer = {})
      : s(temp_storage.Alias())
      , d_bins_out(d_bins_out)
      , d_keys_in(reinterpret_cast<const bit_ordered_type*>(d_keys_in))
      , num_items(num_items)
      , begin_bit(begin_bit)
      , end_bit(end_bit)
      , num_passes((end_bit - begin_bit + RADIX_BITS - 1) / RADIX_BITS)
      , decomposer(decomposer)
  {}

  __device__ __forceinline__ void Init()
  {
    // Initialize bins to 0.
#pragma unroll
    for (int bin = static_cast<int>(threadIdx.x); bin < RADIX_DIGITS; bin += BLOCK_THREADS)
    {
#pragma unroll
      for (int pass = 0; pass < num_passes; ++pass)
      {
#pragma unroll
        for (int part = 0; part < NUM_PARTS; ++part)
        {
          s.bins[pass][bin][part] = 0;
        }
      }
    }
    __syncthreads();
  }

  __device__ __forceinline__ void LoadTileKeys(OffsetT tile_offset, bit_ordered_type (&keys)[ITEMS_PER_THREAD])
  {
    // tile_offset < num_items always, hence the line below works
    const bool full_tile = num_items - tile_offset >= TILE_ITEMS;
    if (full_tile)
    {
      LoadDirectStriped(threadIdx.x, d_keys_in + tile_offset, keys);
    }
    else
    {
      LoadDirectStriped(
        threadIdx.x, d_keys_in + tile_offset, keys, num_items - tile_offset, Twiddle::DefaultKey(decomposer));
    }

#pragma unroll
    for (int u = 0; u < ITEMS_PER_THREAD; ++u)
    {
      keys[u] = Twiddle::In(keys[u], decomposer);
    }
  }

  __device__ __forceinline__ void
  AccumulateSharedHistograms(OffsetT tile_offset, bit_ordered_type (&keys)[ITEMS_PER_THREAD])
  {
    const int part = ::cuda::ptx::get_sreg_laneid() % NUM_PARTS;

#pragma unroll
    for (int current_bit = begin_bit, pass = 0; current_bit < end_bit; current_bit += RADIX_BITS, ++pass)
    {
      const int num_bits = (::cuda::std::min) (+RADIX_BITS, end_bit - current_bit);

#pragma unroll
      for (int u = 0; u < ITEMS_PER_THREAD; ++u)
      {
        const unsigned int bin = digit_extractor(current_bit, num_bits).Digit(keys[u]);
        // Using cuda::atomic<> results in lower performance on GP100,
        // so atomicAdd() is used instead.
        atomicAdd(&s.bins[pass][bin][part], 1);
      }
    }
  }

  __device__ __forceinline__ void AccumulateGlobalHistograms()
  {
#pragma unroll
    for (int bin = static_cast<int>(threadIdx.x); bin < RADIX_DIGITS; bin += BLOCK_THREADS)
    {
#pragma unroll
      for (int pass = 0; pass < num_passes; ++pass)
      {
        OffsetT count = ThreadReduce(s.bins[pass][bin], ::cuda::std::plus<>{});
        if (count > 0)
        {
          // Using cuda::atomic<> here would also require using it in
          // other kernels. However, other kernels of onesweep sorting
          // (ExclusiveSum, Onesweep) don't need atomic
          // access. Therefore, atomicAdd() is used, until
          // cuda::atomic_ref<> becomes available.
          atomicAdd(&d_bins_out[(pass * RADIX_DIGITS) + bin], count);
        }
      }
    }
  }

  __device__ __forceinline__ void Process()
  {
    cudaTriggerProgrammaticLaunchCompletion();
    // Within a portion, avoid overflowing (u)int32 counters.
    // Between portions, accumulate results in global memory.
    constexpr OffsetT MAX_PORTION_SIZE = 1 << 30;
    OffsetT num_portions               = ::cuda::ceil_div(num_items, MAX_PORTION_SIZE);
    for (OffsetT portion = 0; portion < num_portions; ++portion)
    {
      // Reset the counters.
      Init();

      // Process the tiles.
      OffsetT portion_offset = portion * MAX_PORTION_SIZE;
      OffsetT portion_size   = (::cuda::std::min) (MAX_PORTION_SIZE, num_items - portion_offset);
      for (OffsetT offset = static_cast<OffsetT>(blockIdx.x) * TILE_ITEMS; offset < portion_size;
           offset += OffsetT{TILE_ITEMS} * gridDim.x)
      {
        OffsetT tile_offset = portion_offset + offset;
        bit_ordered_type keys[ITEMS_PER_THREAD];
        LoadTileKeys(tile_offset, keys);
        AccumulateSharedHistograms(tile_offset, keys);
      }
      __syncthreads();

      // Accumulate the result in global memory.
      // Wait for global histogram init
      cudaGridDependencySynchronize();
      AccumulateGlobalHistograms();
      __syncthreads();
    }
  }

  __device__ __forceinline__ digit_extractor_t digit_extractor(int current_bit, int num_bits)
  {
    return traits::digit_extractor(current_bit, num_bits, decomposer);
  }
};

// ---------------------------------------------------------------------------------------------------------------
// cub/device/dispatch/kernels/kernel_radix_sort.cuh: the kernels
// ---------------------------------------------------------------------------------------------------------------

// lines 474-500: DeviceRadixSortHistogramKernel<PolicySelector, SortOrder::Ascending, unsigned char, unsigned int,
// identity_decomposer_t>
__global__ __launch_bounds__(128) void DeviceRadixSortHistogramKernel(unsigned int* const d_bins,
                                                                       const unsigned char* const keys_in)
{
  const unsigned int num_items               = 10432;
  const int start_bit                        = 0;
  const int end_bit                          = 8;
  const identity_decomposer_t decomposer     = {};

  using HistogramPolicyT = agent_radix_sort_histogram_policy;
  using AgentT           = AgentRadixSortHistogram;
  __shared__ AgentT::TempStorage temp_storage;
  AgentT agent(temp_storage, d_bins, keys_in, num_items, start_bit, end_bit, decomposer);
  agent.Process();
}

// lines 502-523: DeviceRadixSortInitKernel<PolicySelector, int, unsigned int> (init_bins_and_counters_kernel)
__global__ void DeviceRadixSortInitKernel_int_uint(int* const d_ctrs, unsigned int* const d_bins)
{
  const unsigned long num_items0 = 1;
  const unsigned long num_items1 = 256;

  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();

  const unsigned long stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;
  for (unsigned long idx = (static_cast<unsigned long>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < (::cuda::std::max) (num_items0, num_items1);
       idx += stride)
  {
    if (idx < num_items0)
    {
      d_ctrs[idx] = 0;
    }
    if (idx < num_items1)
    {
      d_bins[idx] = 0;
    }
  }
}

// lines 502-523: DeviceRadixSortInitKernel<PolicySelector, int, int> (init_lookback_kernel)
__global__ void DeviceRadixSortInitKernel_int_int(int* const d_lookback, int* const d_lookback_alias)
{
  const unsigned long num_items0 = 512;
  const unsigned long num_items1 = 0;

  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();

  const unsigned long stride = static_cast<unsigned long>(blockDim.x) * gridDim.x;
  for (unsigned long idx = (static_cast<unsigned long>(blockIdx.x) * blockDim.x) + threadIdx.x;
       idx < (::cuda::std::max) (num_items0, num_items1);
       idx += stride)
  {
    if (idx < num_items0)
    {
      d_lookback[idx] = 0;
    }
    if (idx < num_items1)
    {
      d_lookback_alias[idx] = 0;
    }
  }
}

// lines 525-589: DeviceRadixSortOnesweepKernel<PolicySelector, SortOrder::Ascending, unsigned char, NullType,
// unsigned int, int, int, identity_decomposer_t>
__global__ void __launch_bounds__(512) DeviceRadixSortOnesweepKernel(int* const d_lookback,
                                                                      int* const d_ctrs,
                                                                      const unsigned int* const d_bins,
                                                                      unsigned char* const keys_out,
                                                                      const unsigned char* const keys_in)
{
  unsigned int* const d_bins_out         = nullptr;
  NullType* const d_values_out           = nullptr;
  const NullType* const d_values_in      = nullptr;
  const int num_items                    = 10432;
  const int current_bit                  = 0;
  const int num_bits                     = 8;
  const identity_decomposer_t decomposer = {};

  using OnesweepPolicyT = agent_radix_sort_onesweep_policy;

  using AgentT = AgentRadixSortOnesweep;
  __shared__ AgentT::TempStorage s;

  AgentT agent(
    s,
    d_lookback,
    d_ctrs,
    d_bins_out,
    d_bins,
    keys_out,
    keys_in,
    d_values_out,
    d_values_in,
    num_items,
    current_bit,
    num_bits,
    decomposer);
  agent.Process();
}

// lines 591-640: DeviceRadixSortExclusiveSumKernel<PolicySelector, unsigned int>
__global__ void DeviceRadixSortExclusiveSumKernel(unsigned int* const d_bins)
{
  using OffsetT                 = unsigned int;
  constexpr int RADIX_BITS      = 8;
  constexpr int RADIX_DIGITS    = 1 << RADIX_BITS;
  constexpr int BLOCK_THREADS   = 256;
  constexpr int BINS_PER_THREAD = (RADIX_DIGITS + BLOCK_THREADS - 1) / BLOCK_THREADS;
  using BlockScan               = ::BlockScan<OffsetT, BLOCK_THREADS>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  // Make sure the histograms are done
  cudaGridDependencySynchronize();

  // load the bins
  OffsetT bins[BINS_PER_THREAD];
  const int bin_start = blockIdx.x * RADIX_DIGITS;

#pragma unroll
  for (int u = 0; u < BINS_PER_THREAD; ++u)
  {
    const int bin = (threadIdx.x * BINS_PER_THREAD) + u;
    if (bin >= RADIX_DIGITS)
    {
      break;
    }
    bins[u] = d_bins[bin_start + bin];
  }

  // compute offsets
  BlockScan(temp_storage).ExclusiveSum(bins, bins);

  // store the offsets
#pragma unroll
  for (int u = 0; u < BINS_PER_THREAD; ++u)
  {
    const int bin = (threadIdx.x * BINS_PER_THREAD) + u;
    if (bin >= RADIX_DIGITS)
    {
      break;
    }
    d_bins[bin_start + bin] = bins[u];
  }
}
