// FlashInfer include/flashinfer/sampling.cuh @ f1d6774a7565e5fe4645d80833353ae399ef643a, lines 2320-2464
// (flashinfer::sampling::ChainSpeculativeSampling kernel), as launched by
// csrc/sampling.cu::chain_speculative_sampling (lines 348-392) -> sampling::ChainSpeculativeSampling<float, int>
// (sampling.cuh lines 2466-2505), instantiated for
//   BLOCK_THREADS = 1024 (DISPATCH_COMPUTE_CAP_NUM_THREADS, compute capability >= 8, e.g. sm_80/sm_90;
//     FLASHINFER_SAMPLING_LAUNCH_BOUNDS is empty below __CUDA_ARCH__ 1070),
//   SCAN_ALGORITHM = BLOCK_SCAN_WARP_SCANS, REDUCE_ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS (SCAN_ALGO / REDUCE_ALGO),
//   VEC_SIZE = 4 (std::gcd(16 / sizeof(float), d) = gcd(4, 4100)),
//   DETERMINISTIC = true (the Python default, flashinfer.sampling.chain_speculative_sampling(deterministic=True)),
//   DType = float, IdType = int (the only pair the binding instantiates),
//   seed / offset reserved from the generator as scalars (seed_arr = offset_arr = nullptr, strides 0 from
//   validate_seed_offset_tensors).
// Helpers inlined from the same commit: sampling.cuh (SamplingTempStorage, ValueCount, BoolDiffOp,
// DeterministicInclusiveSum, DeviceSamplingFromProb, MaxReduceOp), utils.cuh (ceil_div),
// vec_dtypes.cuh (FLASHINFER_INLINE, vec_t<float, 4>, cast_load_impl). CUB, cuda:: functional objects and
// curand stay as library calls (minimal declarations below). See NOTES.md for every change.
//
// Upstream launch: nblks = batch_size = 2, nthrs = BLOCK_THREADS = 1024,
// dynamic shared memory smem_size = sizeof(SamplingTempStorage<1024, BLOCK_SCAN_WARP_SCANS,
// BLOCK_REDUCE_WARP_REDUCTIONS>) = 2080 bytes with CCCL 2.8 (as computed for the flashinfer-sampling benchmark).
// The launch grammar has no dynamic-shared-memory field, so 2080 is recorded here only.
//
// lemma: shape draft_probs 2 2 4100
// lemma: shape draft_token_ids 2 2
// lemma: shape target_probs 2 3 4100
// lemma: shape output_token_ids 2 3
// lemma: shape output_accepted_token_num 2
// lemma: shape output_emitted_draft_token_num 2
// lemma: launch ChainSpeculativeSampling grid 2 block 1024

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit,
// CUB / libcu++ or curand headers. Each one is a blocker: a library call or a CUDA built-in that the Lemma
// prelude does not declare.
// ---------------------------------------------------------------------------------------------------
#define __host__ __attribute__((host))
#define __align__(n) __attribute__((aligned(n)))
// <cstdint> / <cstddef> (the CUDA toolkit headers provide these)
typedef unsigned long size_t;
typedef unsigned char uint8_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
__device__ float __shfl_sync(unsigned int mask, float var, int srcLane, int width = 32);
__device__ float __shfl_up_sync(unsigned int mask, float var, unsigned int delta, int width = 32);
__device__ float __shfl_xor_sync(unsigned int mask, float var, int laneMask, int width = 32);
__device__ int atomicMin(int* address, int val);
__device__ float4 make_float4(float x, float y, float z, float w);
__device__ float max(float a, float b);  // crt/math_functions.hpp overload of max for float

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
// (Predicate is the lambda of the kernel, whose type cannot be named, so it stays a template parameter;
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

// --- include/flashinfer/sampling.cuh lines 2320-2464:
// ChainSpeculativeSampling<1024, BLOCK_SCAN_WARP_SCANS, BLOCK_REDUCE_WARP_REDUCTIONS, 4, true, float, int>
__global__ void ChainSpeculativeSampling(
    float* draft_probs, int* draft_token_ids, float* target_probs, int* output_token_ids,
    int* output_accepted_token_num, int* output_emitted_draft_token_num) {
  const uint32_t num_speculative_tokens = 2;
  const uint32_t d = 4100;
  uint64_t* seed_arr = nullptr;
  const uint64_t seed_val = 42;
  uint64_t* offset_arr = nullptr;
  const uint64_t offset_val = 0;
  const uint32_t seed_stride = 0;
  const uint32_t offset_stride = 0;
  constexpr uint32_t BLOCK_THREADS = 1024;
  constexpr uint32_t VEC_SIZE = 4;
  constexpr BlockReduceAlgorithm REDUCE_ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS;
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;
  const uint32_t row_idx = bx;

  // Resolve seed/offset from tensor or scalar
  uint64_t philox_seed = seed_arr ? seed_arr[bx * seed_stride] : seed_val;
  uint64_t philox_offset = offset_arr ? offset_arr[bx * offset_stride] : offset_val;

  curandStatePhilox4_32_10_t curand_state;
  curand_init(philox_seed, bx, philox_offset, &curand_state);

  extern __shared__ __align__(
      alignof(SamplingTempStorage_1024))
      uint8_t smem_sampling[];
  auto& temp_storage =
      reinterpret_cast<SamplingTempStorage_1024&>(
          smem_sampling);

  uint32_t pos = num_speculative_tokens;
  for (uint32_t i = 0; i < num_speculative_tokens; ++i) {
    int draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
    float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
          p = draft_probs[(row_idx * num_speculative_tokens + i) * d + draft_id];
    float u = curand_uniform(&curand_state);
    if (u * p < q) {
      // accept the draft models output
      output_token_ids[row_idx * (num_speculative_tokens + 1) + i] = draft_id;
    } else {
      pos = i;
      break;
    }
  }

  uint32_t emitted_token_num = pos;
  uint32_t accepted_token_num = pos;
  for (uint32_t i = pos; i < num_speculative_tokens; ++i) {
    int draft_id = draft_token_ids[row_idx * num_speculative_tokens + i];
    float q = target_probs[(row_idx * (num_speculative_tokens + 1) + i) * d + draft_id],
          p = draft_probs[(row_idx * num_speculative_tokens + i) * d + draft_id];
    float u = curand_uniform(&curand_state);
    // The first rejected position was already sampled by the prefix loop. Consume this
    // draw to preserve the correction-sampling RNG sequence, but do not count it twice.
    if (i != pos && u * p < q) {
      ++accepted_token_num;
    }
  }

  if (tx == 0) {
    output_accepted_token_num[row_idx] += accepted_token_num;
    output_emitted_draft_token_num[row_idx] += emitted_token_num;
  }

  // sample from relu(target_probs - draft_probs)
  float sum_relu_q_minus_p = 0;
  vec_t_float_4 q_vec, p_vec;
  float relu_q_minus_p[VEC_SIZE];
  // Accumulate per thread across tiles and reduce once, as MinPSamplingFromProbKernel does.
  // Nothing in the loop reads the running total, so the per-tile reduction is not needed.
  float threadlocal_sum_relu_q_minus_p = 0;
#pragma unroll 2
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    q_vec.fill(0);
    p_vec.fill(0);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d +
                      i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      if (pos != num_speculative_tokens) {
        // there is no draft_probs for the bonus token
        p_vec.cast_load(draft_probs + (row_idx * num_speculative_tokens + pos) * d +
                        i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], 0.0f);
      threadlocal_sum_relu_q_minus_p += relu_q_minus_p[j];
    }
  }
  sum_relu_q_minus_p =
      BlockReduce<float, BLOCK_THREADS, REDUCE_ALGORITHM>(temp_storage.block_prim.reduce)
          .Sum(threadlocal_sum_relu_q_minus_p);
  if (tx == 0) {
    temp_storage.block_aggregate.value = sum_relu_q_minus_p;
  }
  // init the first rejected token to d
  temp_storage.sampled_id = d;
  __syncthreads();
  sum_relu_q_minus_p = temp_storage.block_aggregate.value;
  float u = curand_uniform(&curand_state) * sum_relu_q_minus_p;

  float aggregate_relu_q_minus_p(0);
  int last_valid_index = -1;
#pragma unroll 2
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    q_vec.fill(0);
    p_vec.fill(0);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < d) {
      q_vec.cast_load(target_probs + (row_idx * (num_speculative_tokens + 1) + pos) * d +
                      i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      if (pos != num_speculative_tokens) {
        // there is no draft_probs for the bonus token
        p_vec.cast_load(draft_probs + (row_idx * num_speculative_tokens + pos) * d +
                        i * BLOCK_THREADS * VEC_SIZE + tx * VEC_SIZE);
      }
    }

    vec_t_float_4 relu_q_minus_p_vec;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], 0.0f);
    }

    DeviceSamplingFromProb(
        i, d, [&](float x) { return x > 0; }, u, relu_q_minus_p_vec, aggregate_relu_q_minus_p,
        last_valid_index, &temp_storage);
    if (aggregate_relu_q_minus_p > u) {
      break;
    }
  }
  __syncthreads();
  int sampled_id = temp_storage.sampled_id;
  if (sampled_id == d) {
    // NOTE(Zihao): this would happen when u is very close to 1
    // and the sum of probabilities is smaller than u
    // In this case, we use the last valid index as the sampled id
    sampled_id = temp_storage.last_valid_id;
  }
  // set the first rejected token
  output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = sampled_id;
  // move to the next token
  pos++;

  // pad remaining tokens with -1
  for (; pos < num_speculative_tokens + 1; ++pos) {
    output_token_ids[row_idx * (num_speculative_tokens + 1) + pos] = -1;
  }
}
