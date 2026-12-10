// The operation is two launches, both ported here, in the order they run:
//
// Launch 1: grad_input.zero_()  (TORCH_IMPL_FUNC(nll_loss_backward_out_cuda), Loss.cu line 628)
//   zero_ (Fill.cpp 150-157) -> fill_(0) -> fill_out (Fill.cpp 25-37, TensorIterator with one output)
//   -> fill_stub -> fill_kernel_cuda (FillKernel.cu 21-25) -> gpu_kernel(iter, FillFunctor<float>(0))
//   -> gpu_kernel_impl -> gpu_kernel_impl_nocast (contiguous) -> launch_vectorized_kernel
//   (CUDALoops.cuh 478-604) -> vectorized_elementwise_kernel<4, FillFunctor<float>, std::array<char*, 1>>
//   (CUDALoops.cuh 289-325, CUDA (non-ROCm) build, vec_size = 4, use_128b_tws = false),
//   all at pytorch 7ae3cf1096b3714a72aba1faaaadda1f24dd4c90.
//   N = 165 (33 x 5 contiguous fp32), io_size = 4, tws = elems_per_thread<4>() = 8,
//   bws = 8 * num_threads() = 1024, grid = (165 + 1023) / 1024 = 1, block = num_threads() = 128.
//   Helpers inlined (instantiated) from the same commit: thread_constants.h (num_threads),
//   CUDALoops.cuh (sum_of_sizes, elems_per_thread, calc_io_size, vectorized_elementwise_kernel_impl),
//   Loops.cuh (elementwise_kernel_helper), MemoryAccess.cuh (static_unroll, LoadWithoutCast,
//   StoreWithoutCast, aligned_vector, policies::unroll_base / unroll, policies::vectorized),
//   OffsetCalculator.cuh (TrivialOffsetCalculator), FillKernel.cu (FillFunctor),
//   torch/headeronly/macros/Macros.h (C10_LAUNCH_BOUNDS_1, C10_MAX_THREADS_PER_BLOCK, C10_WARP_SIZE,
//   C10_HOST_DEVICE, CUDA_MAX_THREADS_PER_BLOCK, CUDA_THREADS_PER_BLOCK_FALLBACK).
//   Instantiated class templates are named Name_<args> (one instantiation each). See NOTES.md.
//
// Launch 2: nll_loss_backward_reduce_cuda_kernel_2d, below.
//
// lemma: shape ret 33 5
// lemma: shape grad_output 1
// lemma: shape target 33
// lemma: shape weight 5
// lemma: shape total_weight 1
// lemma: launch vectorized_elementwise_kernel grid 1 block 128
// lemma: launch nll_loss_backward_reduce_cuda_kernel_2d grid 1 block 32

// Port scaffolding (NOTES.md, NVRTC): no host headers. Fixed-width integers are typedefs; std::array,
// std::tuple and std::apply come from libcudacxx.
typedef long long int64_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#include <cuda/std/array>
#include <cuda/std/tuple>
namespace std { using namespace ::cuda::std; }

// ---------------------------------------------------------------- launch 1: grad_input.zero_()

// torch/headeronly/macros/Macros.h 288, 292
constexpr uint32_t CUDA_MAX_THREADS_PER_BLOCK = 1024;
constexpr uint32_t CUDA_THREADS_PER_BLOCK_FALLBACK = 256;

// Port scaffolding (NOTES.md, NVRTC): the four constexpr helpers below are __device__ here. Upstream
// leaves them unannotated and relies on nvcc --expt-relaxed-constexpr; NVRTC refuses an unannotated function.
// thread_constants.h, CUDA branch; C10_WARP_SIZE = 32 (!USE_ROCM)
__device__ constexpr uint32_t num_threads() {
  return 32 * 4;
}

// CUDALoops.cuh 75-83: sum_of_sizes<std::tuple<>> (sizeof...(Is) == 0: the if constexpr is resolved)
__device__ constexpr auto sum_of_sizes(std::tuple<> args) {
      return 0;
}

// CUDALoops.cuh 103-111: elems_per_thread<4>() (io_sizes == 1 is false: else branch)
__device__ constexpr auto elems_per_thread(){
    return 8;
}

// CUDALoops.cuh 170-183: calc_io_size<FillFunctor<float>>() (!USE_ROCM branch)
__device__ constexpr auto calc_io_size(){
  // using traits = function_traits<FillFunctor<float>>; using args_t = std::tuple<>;
  constexpr auto input_size = sum_of_sizes(std::tuple<>{});
  constexpr auto output_size = sizeof(float);
  return input_size + output_size;
}

// FillKernel.cu 12-20: FillFunctor<float>
// The constructor gains __host__ __device__ (upstream: host only), because the functor, a by-value
// kernel parameter built on the host upstream, is now built in the kernel as a local (rule 3; NOTES.md).
struct FillFunctor_float {
  __host__ __device__ FillFunctor_float(float v): value(v) {}
  __device__ __forceinline__ float operator() () const {
    return value;
  }
  private:
    float value;
};

// OffsetCalculator.cuh 93-110: TrivialOffsetCalculator<0, uint32_t> (traits::arity = 0)
struct TrivialOffsetCalculator_0 {
  // The offset for each argument. Wrapper around fixed-size array.
  // The offsets are in # of elements, not in bytes.
  // On CUDA, zero sized array is not allowed, so when we are handling nullary
  // operators, we need to create a size 1 offset to avoid compiler failure.
  // This size 1 offset is just a placeholder, and we will not use it.
  using offset_type = std::array<uint32_t, 1>;

  __host__ __device__ offset_type get(uint32_t linear_idx) const {
    offset_type offsets;
    #pragma unroll
    for (int arg = 0; arg < 0; arg++) {
      offsets[arg] = linear_idx;
    }
    return offsets;
  }
};

// OffsetCalculator.cuh 93-110: TrivialOffsetCalculator<1, uint32_t>
struct TrivialOffsetCalculator_1 {
  using offset_type = std::array<uint32_t, 1>;

  __host__ __device__ offset_type get(uint32_t linear_idx) const {
    offset_type offsets;
    #pragma unroll
    for (int arg = 0; arg < 1; arg++) {
      offsets[arg] = linear_idx;
    }
    return offsets;
  }
};

// MemoryAccess.cuh 122-127: LoadWithoutCast. Its member template load<scalar_t> is never
// instantiated (the functor has no inputs), so it is not copied.
struct LoadWithoutCast {
};

// MemoryAccess.cuh 153-158: StoreWithoutCast, store<float>
struct StoreWithoutCast {
  __device__ void store(float value, char *base_ptr, uint32_t offset, int arg = 0) {
    *(reinterpret_cast<float *>(base_ptr) + offset) = value;
  }
};

// MemoryAccess.cuh 210-213: aligned_vector<float, 4>
struct alignas(sizeof(float) * 4) aligned_vector_float_4 {
  float val[4];
};

struct unroll_base_128;
struct vectorized_4;

// MemoryAccess.cuh 52-56: static_unroll<unroll_load_helper, 0, 0>::with_args (end == current: the
// empty specialization), Args = unroll_base_128, std::tuple<>*, std::array<uint32_t, 1>,
// LoadWithoutCast, int, int (as unroll_base::load calls it)
struct static_unroll_unroll_load_helper_0_0 {
  static inline __host__ __device__ void with_args(unroll_base_128, std::tuple<> *, std::array<uint32_t, 1>,
                                                   LoadWithoutCast, int, int /*args*/);
};

// MemoryAccess.cuh 52-56: static_unroll<vectorized_load_helper, 0, 0>::with_args,
// Args = vectorized_4, std::tuple<>*, int, uint32_t (as vectorized::load calls it)
struct static_unroll_vectorized_load_helper_0_0 {
  static inline __host__ __device__ void with_args(vectorized_4, std::tuple<> *, int, uint32_t /*args*/);
};

// MemoryAccess.cuh 267-333: policies::unroll_base<num_threads = 128, std::array<char*, 1>,
// TrivialOffsetCalculator<0>, TrivialOffsetCalculator<1>, LoadWithoutCast, StoreWithoutCast,
// elems_per_thread = 8, num_outputs = 1>, which is policies::unroll<..., 8> (MemoryAccess.cuh 335-353)
struct unroll_base_128 {
  std::array<char*, 1> data;
  int remaining;
  TrivialOffsetCalculator_0 input_offset_calculator;
  TrivialOffsetCalculator_1 output_offset_calculator;
  LoadWithoutCast loader;
  StoreWithoutCast storer;
  static constexpr int tws = 8;
  static constexpr int block_work_size = 8 * 128;

  __device__ unroll_base_128(
      std::array<char*, 1> data,
      int remaining,
      TrivialOffsetCalculator_0 ic,
      TrivialOffsetCalculator_1 oc,
      LoadWithoutCast l,
      StoreWithoutCast s)
      : data(data),
        remaining(remaining),
        input_offset_calculator(ic),
        output_offset_calculator(oc),
        loader(l),
        storer(s) {}

  __device__ inline bool check_inbounds(int thread_work_elem) {
    return ((int)(threadIdx.x + thread_work_elem * 128) < remaining);
  }

  __device__ inline void load(std::tuple<> *args, int idx) {
    constexpr int arity = 0;
    int thread_idx = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      if (thread_idx < remaining) {
        int linear_idx = thread_idx + block_work_size * idx;
        auto offset = input_offset_calculator.get(linear_idx);
        static_unroll_unroll_load_helper_0_0::with_args(
            *this, args, offset, loader, i, 1);
        thread_idx += 128;
      }
    }
  }

  __device__ inline void store(float *from, int idx) {
    int thread_idx = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
      if (thread_idx < remaining) {
        int linear_idx = thread_idx + block_work_size * idx;
        int offset = output_offset_calculator.get(linear_idx)[0];
        storer.store(from[i], data[0], offset);
        thread_idx += 128;
      }
    }
  }
};

// MemoryAccess.cuh 355-406: policies::vectorized<vec_size = 4, std::array<char*, 1>, elems_per_thread = 8>.
// Its member template load_single_arg is never instantiated (no inputs), so it is not copied.
struct vectorized_4 {

  static_assert(8 % 4 == 0, "The workload per thread must be a multiple of vec_size");
  static constexpr int loop_size = 8 / 4;
  static constexpr int tws = 8;

  std::array<char*, 1> data;

  __device__ vectorized_4(std::array<char*, 1> data) : data(data) {}

  __device__ inline constexpr bool check_inbounds(int thread_work_elem) {
    return true;
  }

  __device__ inline void load(std::tuple<> *args, int idx) {
    constexpr int arity = 0;
    static_unroll_vectorized_load_helper_0_0::with_args(*this, args, idx, 8 * num_threads());
  }

  __device__ inline void store(float *from, int idx) {
    using vec_t = aligned_vector_float_4;
    float *to = reinterpret_cast<float *>(data[0]) + 8 * num_threads() * idx;
    vec_t *to_ = reinterpret_cast<vec_t *>(to);
    int thread_idx = threadIdx.x;
    #pragma unroll
    for (int i = 0; i < loop_size; i++) {
      int index = thread_idx + i * num_threads();
      vec_t v;
      for (int j = 0; j < 4; j++) {
        v.val[j] = from[4 * i + j];
      }
      to_[index] = v;
    }
  }
};

inline __host__ __device__ void static_unroll_unroll_load_helper_0_0::with_args(
    unroll_base_128, std::tuple<> *, std::array<uint32_t, 1>, LoadWithoutCast, int, int /*args*/) {}

inline __host__ __device__ void static_unroll_vectorized_load_helper_0_0::with_args(
    vectorized_4, std::tuple<> *, int, uint32_t /*args*/) {}

// Loops.cuh 44-74: elementwise_kernel_helper<reverted_idx = false, FillFunctor<float>, policy_t>,
// once per policy type it is called with (unroll and vectorized).
__device__ inline void elementwise_kernel_helper(FillFunctor_float f, unroll_base_128 policy) {
  // using traits = function_traits<FillFunctor<float>>; return_t = float; args_t = std::tuple<>
  constexpr int elems_per_thread = unroll_base_128::tws;

  int idx = blockIdx.x;
  // if constexpr (reverted_idx) idx = gridDim.x - blockIdx.x - 1;   (reverted_idx = false: dead)

  float results[elems_per_thread];
  std::tuple<> args[elems_per_thread];

  // load
  policy.load(args, idx);

  // compute
  #pragma unroll
  for (int i = 0; i < elems_per_thread; i++) {
    if (policy.check_inbounds(i)) {
      results[i] = std::apply(f, args[i]);
    }
  }

  // store
  policy.store(results, idx);
}

__device__ inline void elementwise_kernel_helper(FillFunctor_float f, vectorized_4 policy) {
  // using traits = function_traits<FillFunctor<float>>; return_t = float; args_t = std::tuple<>
  constexpr int elems_per_thread = vectorized_4::tws;

  int idx = blockIdx.x;
  // if constexpr (reverted_idx) idx = gridDim.x - blockIdx.x - 1;   (reverted_idx = false: dead)

  float results[elems_per_thread];
  std::tuple<> args[elems_per_thread];

  // load
  policy.load(args, idx);

  // compute
  #pragma unroll
  for (int i = 0; i < elems_per_thread; i++) {
    if (policy.check_inbounds(i)) {
      results[i] = std::apply(f, args[i]);
    }
  }

  // store
  policy.store(results, idx);
}

// CUDALoops.cuh 259-286: vectorized_elementwise_kernel_impl<vec_size = 4, tws = 8,
// FillFunctor<float>, std::array<char*, 1>>
__forceinline__ __device__ void vectorized_elementwise_kernel_impl(
    int N,
    FillFunctor_float f,
    std::array<char*, 1> data) {
  // using traits = function_traits<FillFunctor<float>>; traits::arity = 0
  static_assert(8 > 0, "Thread work size must be positive");
  constexpr int bws = 8 * num_threads();
  int remaining = N - bws * blockIdx.x;

  // The compiler generally preserves source order, so keep the hot path first
  // to improve instruction cache use.
  if (remaining >= bws) {
    elementwise_kernel_helper(
        f, vectorized_4(data));
  } else {
    auto input_calc = TrivialOffsetCalculator_0();
    auto output_calc = TrivialOffsetCalculator_1();
    auto loader = LoadWithoutCast();
    auto storer = StoreWithoutCast();
    auto policy = unroll_base_128(data, remaining, input_calc, output_calc, loader, storer);
    elementwise_kernel_helper(f, policy);
  }
}

// CUDALoops.cuh 289-325: vectorized_elementwise_kernel<vec_size = 4, FillFunctor<float>,
// std::array<char*, 1>, use_128b_tws = false>. Kernel parameters (int N, func_t f, array_t data)
// become: the output buffer `ret` (grad_input), and N, f, data as locals (see NOTES.md).
__global__ void __launch_bounds__((((num_threads()) <= CUDA_MAX_THREADS_PER_BLOCK) ? (num_threads())
                                         : CUDA_THREADS_PER_BLOCK_FALLBACK))
vectorized_elementwise_kernel(float* ret) {
  const int N = 165;
  const FillFunctor_float f(0.0f);
  const std::array<char*, 1> data = {reinterpret_cast<char*>(ret)};   // host: data[0] = (char*)iter.data_ptr(0)
  // if constexpr (vec_size == 8 && use_128b_tws) { ... } else if constexpr (vec_size == 8) { ... }:
  // dead for vec_size = 4 (removed); the else branch:
    constexpr auto io_size = calc_io_size();
    constexpr auto tws = elems_per_thread();
    vectorized_elementwise_kernel_impl(N, f, data);
}

// ---------------------------------------------------------------- launch 2: nll_loss backward
//
// PyTorch aten/src/ATen/native/cuda/Loss.cu @ 7ae3cf1096b3714a72aba1faaaadda1f24dd4c90,
// lines 457-485 (nll_loss_backward_reduce_cuda_kernel_2d), as launched by
// nll_loss_backward_out_cuda_template (lines 487-592, the `else` branch at 567-591), instantiated for
//   scalar_t = float (input float32), index_t = int64_t (target Long),
//   bwd_index_type<int64_t>::type = uint64_t (line 455), weight defined, reduction = Mean.
// Call: F.nll_loss(input [33, 5], target int64 [33], weight [5], reduction=mean).backward()
//   -> nll_loss_backward(grad_output [], input, target, weight, Mean, -100, total_weight []).
// Before this launch TORCH_IMPL_FUNC(nll_loss_backward_out_cuda) (lines 618-631) runs
// grad_input.zero_(): launch 1 above.
// Helper inlined from the same file: CHECK_INDEX_IN_CLASS (lines 157-162). See NOTES.md for every change.

__global__ void nll_loss_backward_reduce_cuda_kernel_2d(
    float* ret,
    const float* grad_output,
    const int64_t* target,
    const float* weight,
    const float* total_weight) {
  const bool size_average = true;
  const int nframe = 33;
  const int ndim = 5;
  const int64_t n_classes = 5;
  const int64_t ignore_index = -100;
  const auto grad = -(size_average ? *grad_output / *total_weight
                                   : *grad_output);

  for (int i = threadIdx.x; i < nframe; i += blockDim.x) {
    const int64_t t = target[i];
    if (t != ignore_index) {
      // CHECK_INDEX_IN_CLASS(t, n_classes): signed index_t -> CUDA_KERNEL_ASSERT(t >= 0 && t < n_classes), removed
      // NOTE(crcrpar): this index could overflow in int64_t as `t` itself can be close to the max.
      const uint64_t index = static_cast<uint64_t>(i) * ndim + t;
      // if constexpr(!std::is_unsigned_v<decltype(index)>) { CUDA_KERNEL_ASSERT(index >= 0); }: dead (uint64_t)
      ret[index] = weight != nullptr ? weight[t] * grad : grad;
    }
  }
}
