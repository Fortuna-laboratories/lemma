// vLLM csrc/custom_all_reduce.cuh @ 8fd55d77fceec38d4d3367dbfca98f33733f88fc, lines 7-23
// (vllm::cross_device_reduce_1stage), as launched by all_reduce (csrc/custom_all_reduce.cu, Float case)
// -> CustomAllreduce::allreduce<float> -> REDUCE_CASE(2) -> KL(2, cross_device_reduce_1stage),
// instantiated for T = float, ngpus = 2 (world_size 2 always takes the one-stage kernel), CUDA (not
// USE_ROCM), device code for sm_80 (__CUDA_ARCH__ >= 700: st.release / ld.acquire branches; the
// final_sync barrier used here takes the volatile branch anyway).
// Helpers inlined from csrc/custom_collective_common.cuh at the same commit (lines 22, 35, 50, 58-70,
// 73-78, 82-88, 90, 109, 123-130, 132-144, 146-158, 186-196, 202-217, 223-244, 291-299). See NOTES.md.
//
// Upstream launch: input numel = 2052 floats, d = packed_t<float>::P::size = 4, size = 2052 / 4 = 513
// packed elements, threads = 512, blocks = min(36, (513 + 511) / 512) = 2, no dynamic shared memory.
//
// lemma: ranks tp 2
// lemma: split x 0 tp
// lemma: peers _dp x tp
// lemma: rank rank tp
// lemma: launch cross_device_reduce_1stage grid 2 block 512

// Port scaffolding (NOTES.md, NVRTC): no host headers (cuda.h pulls in stdlib.h); uint32_t is a typedef.
typedef unsigned int uint32_t;

// --- custom_collective_common.cuh line 22
constexpr int kMaxCustomCollectiveRanks = 16;

// --- custom_collective_common.cuh line 35
// Maximal number of blocks in allreduce kernel.
constexpr int kMaxBlocks = 36;

// --- custom_collective_common.cuh line 50
// Counter may overflow, but it's fine since unsigned int overflow is
// well-defined behavior.
using FlagType = uint32_t;

// --- custom_collective_common.cuh lines 58-70
// Two sets of peer counters are needed for two syncs: starting and ending an
// operation. The reason is that it's possible for peer GPU block to arrive at
// the second sync point while the current GPU block haven't passed the first
// sync point. Thus, peer GPU may write counter+1 while current GPU is busy
// waiting for counter. We use alternating counter array to avoid this
// possibility.
struct Signal {
  alignas(128) FlagType start[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType end[kMaxBlocks][kMaxCustomCollectiveRanks];
  alignas(128) FlagType _flag[kMaxBlocks];  // incremental flags for each rank
};

struct __align__(16) RankData {
  const void* ptrs[kMaxCustomCollectiveRanks];
};

struct __align__(16) RankSignals {
  Signal* signals[kMaxCustomCollectiveRanks];
};

// --- custom_collective_common.cuh lines 73-78: array_t<float, 4> (= packed_t<float>::P and ::A)
// like std::array, but aligned
struct __align__(alignof(float) * 4) array_t_float_4 {
  float data[4];
  using type = float;
  static constexpr int size = 4;
};

// --- custom_collective_common.cuh line 90
#define DINLINE __device__ __forceinline__

// --- custom_collective_common.cuh line 109
DINLINE float& assign_add(float& a, float b) { return a += b; }

// --- custom_collective_common.cuh lines 123-130: packed_assign_add<float, 4>
DINLINE array_t_float_4& packed_assign_add(array_t_float_4& a, array_t_float_4 b) {
#pragma unroll
  for (int i = 0; i < 4; i++) {
    assign_add(a.data[i], b.data[i]);
  }
  return a;
}

// --- custom_collective_common.cuh lines 132-144: upcast<float, 4> (if constexpr: T is float)
DINLINE array_t_float_4 upcast(array_t_float_4 val) {
  return val;
}

// --- custom_collective_common.cuh lines 146-158: downcast<array_t<float, 4>> (if constexpr: type is float)
DINLINE array_t_float_4 downcast(array_t_float_4 val) {
  return val;
}

// --- custom_collective_common.cuh lines 186-196
static DINLINE void st_flag_volatile(FlagType* flag_addr, FlagType flag) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(flag), "l"(flag_addr));
}

static DINLINE FlagType ld_flag_volatile(FlagType* flag_addr) {
  FlagType flag;
  asm volatile("ld.volatile.global.u32 %0, [%1];"
               : "=r"(flag)
               : "l"(flag_addr));
  return flag;
}

// --- custom_collective_common.cuh lines 202-217: barrier_at_start<2>
// This function is meant to be used as the first synchronization in the all
// reduce kernel. Thus, it doesn't need to make any visibility guarantees for
// prior memory accesses. Note: volatile writes will not be reordered against
// other volatile writes.
DINLINE void barrier_at_start(const RankSignals& sg, Signal* self_sg,
                              int rank) {
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < 2) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->start[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->start[blockIdx.x][threadIdx.x];
    // Write the expected counter value to peer and wait for correct value
    // from peer.
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }
  __syncthreads();
  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

// --- custom_collective_common.cuh lines 223-244: barrier_at_end<2, true> (if constexpr: final_sync)
// This function is meant to be used as the second or the final
// synchronization barrier in the all reduce kernel. If it's the final
// synchronization barrier, we don't need to make any visibility guarantees
// for prior memory accesses.
DINLINE void barrier_at_end(const RankSignals& sg, Signal* self_sg, int rank) {
  __syncthreads();
  uint32_t flag = self_sg->_flag[blockIdx.x] + 1;
  if (threadIdx.x < 2) {
    auto peer_counter_ptr = &sg.signals[threadIdx.x]->end[blockIdx.x][rank];
    auto self_counter_ptr = &self_sg->end[blockIdx.x][threadIdx.x];
    // Write the expected counter value to peer and wait for correct value from
    // peer.
    st_flag_volatile(peer_counter_ptr, flag);
    while (ld_flag_volatile(self_counter_ptr) != flag);
  }

  // use one thread to update flag
  if (threadIdx.x == 0) self_sg->_flag[blockIdx.x] = flag;
}

// --- custom_collective_common.cuh lines 291-299: packed_reduce<array_t<float, 4>, 2, array_t<float, 4>>
DINLINE array_t_float_4 packed_reduce(const array_t_float_4* ptrs[], int idx) {
  array_t_float_4 tmp = upcast(ptrs[0][idx]);
#pragma unroll
  for (int i = 1; i < 2; i++) {
    packed_assign_add(tmp, upcast(ptrs[i][idx]));
  }
  return downcast(tmp);
}

// --- custom_all_reduce.cuh lines 7-23: cross_device_reduce_1stage<float, 2>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               float* __restrict__ ret, int rank) {
  const int size = 513;
  using P = array_t_float_4;
  using A = array_t_float_4;
  // note: we don't reorder the address so the accumulation order is the same
  // for all ranks, ensuring bitwise identical results
  auto dp = *_dp;
  barrier_at_start(sg, self_sg, rank);
  // do the actual reduction
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)ret)[idx] = packed_reduce((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end(sg, self_sg, rank);
}
