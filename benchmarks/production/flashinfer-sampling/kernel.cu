// FlashInfer include/flashinfer/sampling.cuh @ f1d6774a7565e5fe4645d80833353ae399ef643a, lines 997-1124
// (flashinfer::sampling::TopPSamplingFromProbKernel), as launched by csrc/sampling.cu::top_p_sampling_from_probs
// -> sampling::TopPSamplingFromProb<float, int> (sampling.cuh lines 1986-2023), instantiated for
//   BLOCK_THREADS = 1024 (DISPATCH_COMPUTE_CAP_NUM_THREADS, compute capability >= 8; sm_80, so the
//     SM90-only split-row cluster path is not taken and FLASHINFER_SAMPLING_LAUNCH_BOUNDS is empty),
//   SCAN_ALGORITHM = BLOCK_SCAN_WARP_SCANS, REDUCE_ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS (SCAN_ALGO / REDUCE_ALGO),
//   VEC_SIZE = 4 (std::gcd(16 / sizeof(float), d) = gcd(4, 4100)),
//   DETERMINISTIC = true (the Python default, flashinfer.sampling.top_p_sampling_from_probs(deterministic=True)),
//   DType = float, IdType = int (int32 output, no indices),
//   top_p given as a Python float (top_p_arr = nullptr, top_p_val = 0.9), indices = nullptr,
//   seed / offset reserved from the generator as scalars (seed_arr = offset_arr = nullptr, strides 0).
// Helpers inlined from the same commit: sampling.cuh (ieee_add, ieee_mul, SamplingTempStorage,
// DeterministicInclusiveSum, DeviceSamplingFromProb, MaxReduceOp), utils.cuh (ceil_div),
// vec_dtypes.cuh (FLASHINFER_INLINE, vec_t<float, 4>, cast_load_impl). CUB, cuda:: functional objects and
// curand stay as library calls (minimal declarations below). See NOTES.md for every change.
//
// Upstream launch: nblks = batch_size = 2, nthrs = BLOCK_THREADS = 1024,
// dynamic shared memory smem_size = sizeof(SamplingTempStorage<1024, BLOCK_SCAN_WARP_SCANS,
// BLOCK_REDUCE_WARP_REDUCTIONS>) = 2080 bytes with CCCL 2.8 (union of CUB temp storages, the largest being
// BlockAdjacentDifference<bool, 1024> = 2048 bytes, 32-byte aligned, then 20 bytes of fields, rounded to 32).
// The launch grammar has no dynamic-shared-memory field, so 2080 is recorded here only.
//
// lemma: shape probs 2 4100
// lemma: shape output 2
// lemma: shape valid 2
// lemma: launch TopPSamplingFromProbKernel grid 2 block 1024

#include <cstdint>

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit,
// CUB / libcu++ or curand headers. Each one is a blocker: a library call or a CUDA built-in that Lemma's
// prelude does not declare.
// ---------------------------------------------------------------------------------------------------
#define __host__ __attribute__((host))
#define __align__(n) __attribute__((aligned(n)))
typedef __SIZE_TYPE__ size_t;
__device__ float __shfl_sync(unsigned int mask, float var, int srcLane, int width = 32);
__device__ float __shfl_up_sync(unsigned int mask, float var, unsigned int delta, int width = 32);
__device__ float __shfl_xor_sync(unsigned int mask, float var, int laneMask, int width = 32);
__device__ int atomicMin(int* address, int val);
__device__ float4 make_float4(float x, float y, float z, float w);

// curand_kernel.h / curand_philox4x32_x.h
struct curandStatePhilox4_32_10_t {
  unsigned int ctr[4], output[4], key[2];
  unsigned int STATE;
  int boxmuller_flag, boxmuller_flag_double;
  float boxmuller_extra;
  double boxmuller_extra_double;
};
__device__ void curand_init(unsigned long long seed, unsigned long long subsequence,
                            unsigned long long offset, curandStatePhilox4_32_10_t* state);
__device__ float curand_uniform(curandStatePhilox4_32_10_t* state);

// libcu++ <cuda/functional>
namespace cuda {
template <class T = void>
struct maximum;
template <>
struct maximum<void> {
  template <class A, class B>
  __device__ auto operator()(A a, B b) const -> decltype(a < b ? b : a);
};
}  // namespace cuda

// CUB
namespace cub {
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };
enum BlockReduceAlgorithm {
  BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY,
  BLOCK_REDUCE_RAKING,
  BLOCK_REDUCE_WARP_REDUCTIONS
};
template <typename T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS>
class BlockReduce {
 public:
  struct TempStorage {
    unsigned char storage[1];
  };
  __device__ BlockReduce(TempStorage& temp_storage);
  __device__ T Sum(T input);
  template <int ITEMS_PER_THREAD>
  __device__ T Sum(T (&inputs)[ITEMS_PER_THREAD]);
  template <typename ReductionOp>
  __device__ T Reduce(T input, ReductionOp reduction_op);
};
template <typename T, int BLOCK_DIM_X, BlockScanAlgorithm ALGORITHM = BLOCK_SCAN_RAKING>
class BlockScan {
 public:
  struct TempStorage {
    unsigned char storage[1];
  };
  __device__ BlockScan(TempStorage& temp_storage);
  template <int ITEMS_PER_THREAD>
  __device__ void InclusiveSum(T (&input)[ITEMS_PER_THREAD], T (&output)[ITEMS_PER_THREAD]);
};
template <typename T, int BLOCK_DIM_X>
class BlockAdjacentDifference {
 public:
  struct TempStorage {
    unsigned char storage[1];
  };
  __device__ BlockAdjacentDifference(TempStorage& temp_storage);
  template <int ITEMS_PER_THREAD, typename OutputType, typename DifferenceOpT>
  __device__ void SubtractLeft(T (&input)[ITEMS_PER_THREAD], OutputType (&output)[ITEMS_PER_THREAD],
                               DifferenceOpT difference_op);
};
}  // namespace cub
// ---------------------------------------------------------------------------------------------------

// --- include/flashinfer/sampling.cuh lines 42, 49
using MaxReduceOp = cuda::maximum<>;
using namespace cub;

// --- include/flashinfer/vec_dtypes.cuh lines 36-40 (non-MSVC branch)
#define FLASHINFER_INLINE inline __attribute__((always_inline)) __device__

// --- include/flashinfer/utils.cuh lines 344-347: ceil_div<uint32_t, uint32_t>
__forceinline__ __device__ __host__ constexpr uint32_t ceil_div(const uint32_t x, const uint32_t y) noexcept {
  return (x + y - 1) / y;
}

// --- include/flashinfer/vec_dtypes.cuh lines 2295-2364: vec_t<float, 4> (members the kernel uses)
struct vec_t_float_4 {
  float4 data[4 / 4];

  FLASHINFER_INLINE float& operator[](size_t i) { return ((float*)(data))[i]; }
  FLASHINFER_INLINE const float& operator[](size_t i) const { return ((const float*)(data))[i]; }
  FLASHINFER_INLINE float* ptr() { return reinterpret_cast<float*>(&data); }
  FLASHINFER_INLINE void fill(float val) {
#pragma unroll
    for (size_t i = 0; i < 4 / 4; ++i) {
      data[i] = make_float4(val, val, val, val);
    }
  }
  FLASHINFER_INLINE void load(const float* ptr) {
#pragma unroll
    for (size_t i = 0; i < 4 / 4; ++i) {
      data[i] = ((float4*)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(float* ptr) const {
#pragma unroll
    for (size_t i = 0; i < 4 / 4; ++i) {
      ((float4*)ptr)[i] = data[i];
    }
  }
  FLASHINFER_INLINE void cast_load(const float* ptr);
};

// --- include/flashinfer/vec_dtypes.cuh lines 754-765: cast_load_impl<float, float, 4>
// (if constexpr (std::is_same_v<float, float>) resolved to its first branch)
FLASHINFER_INLINE void cast_load_impl(vec_t_float_4& dst, const float* src_ptr) {
  dst.load(src_ptr);
}

// --- include/flashinfer/vec_dtypes.cuh lines 2350-2353: vec_t<float, 4>::cast_load<float>
FLASHINFER_INLINE void vec_t_float_4::cast_load(const float* ptr) { cast_load_impl(*this, ptr); }

// --- include/flashinfer/sampling.cuh lines 54-63
__device__ __forceinline__ float ieee_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float ieee_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// --- include/flashinfer/sampling.cuh lines 114-126: ValueCount<float>
struct ValueCount_float {
  float value;
  int count;

  __device__ ValueCount_float operator+(const ValueCount_float& other) const {
    return {value + other.value, count + other.count};
  }
  __device__ ValueCount_float& operator+=(const ValueCount_float& other) {
    value += other.value;
    count += other.count;
    return *this;
  }
};

// --- include/flashinfer/sampling.cuh lines 129-134
struct BoolDiffOp {
  __device__ __forceinline__ bool operator()(const bool& lhs, const bool& rhs) const {
    return lhs != rhs;
  }
};

// --- include/flashinfer/sampling.cuh lines 145-167:
// SamplingTempStorage<1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS>
struct SamplingTempStorage_1024 {
  union {
    float deterministic_scan[1024 / 32];
    typename BlockScan<float, 1024, BLOCK_SCAN_WARP_SCANS>::TempStorage scan;
    typename BlockReduce<float, 1024, BLOCK_REDUCE_WARP_REDUCTIONS>::TempStorage reduce;
    typename BlockReduce<int, 1024, BLOCK_REDUCE_WARP_REDUCTIONS>::TempStorage reduce_int;
    typename BlockReduce<ValueCount_float, 1024, BLOCK_REDUCE_WARP_REDUCTIONS>::TempStorage
        reduce_value_count;
    typename BlockAdjacentDifference<bool, 1024>::TempStorage adj_diff;
  } block_prim;
  struct {
    int32_t sampled_id;
    int32_t last_valid_id;
    float max_val;
    union {
      float value;
      ValueCount_float pair;
    } block_aggregate;
  };
};

// --- include/flashinfer/sampling.cuh lines 191-269:
// DeterministicInclusiveSum<4, 1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS>
__device__ __forceinline__ void DeterministicInclusiveSum(
    const float* in_data, float* out_data,
    SamplingTempStorage_1024* temp_storage) {
  constexpr uint32_t VEC_SIZE = 4;
  constexpr uint32_t BLOCK_THREADS = 1024;
  float* smem_prefix_sum = temp_storage->block_prim.deterministic_scan;
  float thread_data[VEC_SIZE];
  float thread_sum = 0;
#pragma unroll
  for (uint32_t i = 0; i < VEC_SIZE; ++i) {
    thread_sum += in_data[i];
    thread_data[i] = thread_sum;
  }

  float thread_exclusive_prefix_sum = thread_sum;

#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset *= 2) {
    float tmp = __shfl_up_sync(0xffffffff, thread_exclusive_prefix_sum, offset);
    if ((threadIdx.x + 1) % (offset * 2) == 0) {
      thread_exclusive_prefix_sum += tmp;
    }
  }

  float warp_sum = __shfl_sync(0xffffffff, thread_exclusive_prefix_sum, threadIdx.x | 0xffffffff);
  if (threadIdx.x % 32 == 31) {
    thread_exclusive_prefix_sum = 0;
  }

#pragma unroll
  for (uint32_t offset = 16; offset >= 1; offset /= 2) {
    float tmp = __shfl_xor_sync(0xffffffff, thread_exclusive_prefix_sum, offset);
    if ((threadIdx.x + 1) % (offset * 2) == 0) {
      thread_exclusive_prefix_sum = tmp + thread_exclusive_prefix_sum;
    }
    if ((threadIdx.x + 1) % (offset * 2) == offset) {
      thread_exclusive_prefix_sum = tmp;
    }
  }

  smem_prefix_sum[threadIdx.x / 32] = warp_sum;
  __syncthreads();

  if (threadIdx.x < 32) {
    float warp_exclusive_prefix_sum =
        (threadIdx.x < BLOCK_THREADS / 32) ? smem_prefix_sum[threadIdx.x] : 0;

#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
      float tmp = __shfl_up_sync(0xffffffff, warp_exclusive_prefix_sum, offset);
      if ((threadIdx.x + 1) % (offset * 2) == 0) {
        warp_exclusive_prefix_sum += tmp;
      }
    }

    if (threadIdx.x % 32 == 31) {
      warp_exclusive_prefix_sum = 0;
    }

#pragma unroll
    for (uint32_t offset = 16; offset >= 1; offset /= 2) {
      float tmp = __shfl_xor_sync(0xffffffff, warp_exclusive_prefix_sum, offset);
      if ((threadIdx.x + 1) % (offset * 2) == 0) {
        warp_exclusive_prefix_sum = tmp + warp_exclusive_prefix_sum;
      }
      if ((threadIdx.x + 1) % (offset * 2) == offset) {
        warp_exclusive_prefix_sum = tmp;
      }
    }
    if (threadIdx.x < BLOCK_THREADS / 32) {
      smem_prefix_sum[threadIdx.x] = warp_exclusive_prefix_sum;
    }
  }
  __syncthreads();

#pragma unroll
  for (uint32_t i = 0; i < VEC_SIZE; ++i) {
    out_data[i] = smem_prefix_sum[threadIdx.x / 32] + thread_exclusive_prefix_sum + thread_data[i];
  }
}

// --- include/flashinfer/sampling.cuh lines 585-657:
// DeviceSamplingFromProb<4, 1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS, true, Predicate>
// (Predicate is the kernel's lambda, whose type cannot be named, so it stays a template parameter;
// `if constexpr (DETERMINISTIC)` resolved to its first branch)
template <typename Predicate>
__device__ __forceinline__ void DeviceSamplingFromProb(
    uint32_t i, uint32_t d, Predicate pred, float u, vec_t_float_4 prob_vec,
    float& aggregate, int& last_valid_index,
    SamplingTempStorage_1024* temp_storage) {
  constexpr uint32_t VEC_SIZE = 4;
  constexpr uint32_t BLOCK_THREADS = 1024;
  constexpr BlockReduceAlgorithm REDUCE_ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS;
  const uint32_t tx = threadIdx.x;
  float prob_greater_than_threshold[VEC_SIZE];
  float inclusive_cdf[VEC_SIZE];
  bool greater_than_u[VEC_SIZE], valid[VEC_SIZE];
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    prob_greater_than_threshold[j] = pred(prob_vec[j]) ? prob_vec[j] : 0;
    valid[j] = pred(prob_vec[j]) && (i * BLOCK_THREADS + tx) * VEC_SIZE + j < d;
  }
  float aggregate_local =
      BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage->block_prim.reduce)
          .template Sum<VEC_SIZE>(prob_greater_than_threshold);
  if (tx == 0) {
    temp_storage->block_aggregate.value = aggregate_local;
  }
  __syncthreads();
  aggregate_local = temp_storage->block_aggregate.value;

  if (aggregate + aggregate_local > u) {
    DeterministicInclusiveSum(prob_greater_than_threshold, inclusive_cdf, temp_storage);

#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      greater_than_u[j] = (inclusive_cdf[j] + aggregate > u) && valid[j];
    }

    bool greater_than_u_diff[VEC_SIZE];
    BlockAdjacentDifference<bool, BLOCK_THREADS>(temp_storage->block_prim.adj_diff)
        .template SubtractLeft<VEC_SIZE>(greater_than_u, greater_than_u_diff, BoolDiffOp());
    __syncthreads();

#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      if (greater_than_u_diff[j]) {
        atomicMin(&(temp_storage->sampled_id), (i * BLOCK_THREADS + tx) * VEC_SIZE + j);
      }
    }
    __syncthreads();
  }

  // Keep fallback candidates local until the scan ends without selecting a token.
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    if (valid[j]) {
      last_valid_index = (i * BLOCK_THREADS + tx) * VEC_SIZE + j;
    }
  }
  aggregate += aggregate_local;
  if (temp_storage->sampled_id == d &&
      (aggregate > u || i + 1 == ceil_div(d, BLOCK_THREADS * VEC_SIZE))) {
    int max_valid_index =
        BlockReduce<int, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage->block_prim.reduce_int)
            .Reduce(last_valid_index, MaxReduceOp{});
    if (tx == 0) {
      temp_storage->last_valid_id = max_valid_index;
    }
  }
  __syncthreads();
}

// --- include/flashinfer/sampling.cuh lines 997-1124:
// TopPSamplingFromProbKernel<1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS, 4, true, float, int>
__global__ void TopPSamplingFromProbKernel(
    float* probs, int* output, bool* valid) {
  int* indices = nullptr;
  float* top_p_arr = nullptr;
  const float top_p_val = 0.9f;
  const uint32_t d = 4100;
  uint64_t* seed_arr = nullptr;
  const uint64_t seed_val = 42;
  uint64_t* offset_arr = nullptr;
  const uint64_t offset_val = 0;
  const uint32_t seed_stride = 0;
  const uint32_t offset_stride = 0;
  constexpr uint32_t BLOCK_THREADS = 1024;
  constexpr uint32_t VEC_SIZE = 4;

  const uint32_t batch_size = gridDim.x;
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;

  // Resolve seed/offset from tensor or scalar
  uint64_t philox_seed = seed_arr ? seed_arr[bx * seed_stride] : seed_val;
  uint64_t philox_offset = offset_arr ? offset_arr[bx * offset_stride] : offset_val;

  curandStatePhilox4_32_10_t state;
  curand_init(philox_seed, bx, philox_offset, &state);
  const uint32_t row_idx = indices == nullptr ? bx : indices[bx];
  float top_p = (top_p_arr == nullptr) ? top_p_val : top_p_arr[row_idx];

  extern __shared__ __align__(
      alignof(SamplingTempStorage_1024))
      uint8_t smem_sampling[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage_1024&>(
          smem_sampling);

  vec_t_float_4 probs_vec;
  float aggregate;
  float q = 1;
  float low = 0, high = 1.f;
  int sampled_id;
  do {
    temp_storage.sampled_id = d;
    temp_storage.last_valid_id = -1;
    int last_valid_index = -1;
    __syncthreads();
    float u = curand_uniform(&state) * q;
    aggregate = 0;
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      probs_vec.fill(0);
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }

      DeviceSamplingFromProb(
          i, d, [&](float x) { return x > low; }, u, probs_vec, aggregate, last_valid_index,
          &temp_storage);
      if (aggregate > u) {
        break;
      }
    }
    __syncthreads();
    sampled_id = temp_storage.sampled_id;
    if (sampled_id == d) {
      // NOTE(Zihao): this would happen when u is very close to 1
      // and the sum of probabilities is smaller than u
      // In this case, we use the last valid index as the sampled id
      if (temp_storage.last_valid_id == -1) {
        if (tx == 0) {
          output[bx] = 0;
          valid[bx] = false;
        }
        return;
      }
      sampled_id = temp_storage.last_valid_id;
    }
    // IEEE-754 arithmetic (no FTZ) for pivot computation.  See #769 / #774.
    float pivot_0 = probs[row_idx * d + sampled_id];
    float pivot_1 = ieee_mul(ieee_add(pivot_0, high), 0.5f);

    float aggregate_gt_pivot_0 = 0, aggregate_gt_pivot_1 = 0;
    float threadlocal_aggregate_gt_pivot_0 = 0;
    float threadlocal_aggregate_gt_pivot_1 = 0;
#pragma unroll 2
    for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
      probs_vec.fill(0);
      if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
        probs_vec.cast_load(probs + row_idx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }

      float probs_gt_pivot_0[VEC_SIZE], probs_gt_pivot_1[VEC_SIZE];
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        probs_gt_pivot_0[j] = (probs_vec[j] > pivot_0) ? probs_vec[j] : 0;
        probs_gt_pivot_1[j] = (probs_vec[j] > pivot_1) ? probs_vec[j] : 0;
        threadlocal_aggregate_gt_pivot_0 += probs_gt_pivot_0[j];
        threadlocal_aggregate_gt_pivot_1 += probs_gt_pivot_1[j];
      }
    }
    aggregate_gt_pivot_0 += BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
                                .Sum(threadlocal_aggregate_gt_pivot_0);
    if (tx == 0) {
      temp_storage.block_aggregate.value = aggregate_gt_pivot_0;
    }
    __syncthreads();
    aggregate_gt_pivot_0 = temp_storage.block_aggregate.value;

    aggregate_gt_pivot_1 += BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
                                .Sum(threadlocal_aggregate_gt_pivot_1);
    if (tx == 0) {
      temp_storage.block_aggregate.value = aggregate_gt_pivot_1;
    }
    __syncthreads();
    aggregate_gt_pivot_1 = temp_storage.block_aggregate.value;

    if (aggregate_gt_pivot_0 < top_p) {
      // case 1: pivot_0 accepted
      break;
    }
    if (aggregate_gt_pivot_1 < top_p) {
      // case 2: pivot_0 rejected, pivot_1 accepted
      low = pivot_0;
      high = pivot_1;
      q = aggregate_gt_pivot_0;
    } else {
      // case 3: pivot_0 rejected, pivot_1 rejected
      low = pivot_1;
      q = aggregate_gt_pivot_1;
    }
  } while (low < high);
  __syncthreads();
  if (tx == 0) {
    output[bx] = sampled_id;
    valid[bx] = true;
  }
}
