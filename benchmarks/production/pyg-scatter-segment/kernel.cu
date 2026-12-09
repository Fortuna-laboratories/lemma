// pytorch_scatter csrc/cuda/scatter_cuda.cu @ f514c10f920b5aeed2eb162092f0ad20d3edee52,
// lines 13-32 (scatter_kernel), as launched by scatter_cuda (lines 58-138) for
//   scalar_t = float (AT_DISPATCH_ALL_TYPES_AND2 with src.dtype = float32),
//   REDUCE = SUM (AT_DISPATCH_REDUCTION_TYPES, reduce = sum: torch_scatter::scatter_sum),
//   dim = 0, optional_out given (no out.fill_), index of shape [E] broadcast to [E, K].
// Reducer<float, SUM>::atomic_write (csrc/cuda/reducer.cuh:102-113) and
// atomAdd(float *, float) (csrc/cuda/atomics.cuh:166-168) are inlined.
// at::cuda::detail::TensorInfo / IndexToOffset are ATen (PyTorch), an external library:
// they stay as written, with only the declarations clang needs. See NOTES.md.
//
// lemma: shape src_data 40 8
// lemma: shape index 40
// lemma: shape out_data 12 8
// lemma: update ret out_data
// lemma: launch scatter_kernel grid 2 block 256

// ---- minimal declarations (not upstream code) ----
typedef long long int64_t;
__device__ float atomicAdd(float *address, float val);  // CUDA builtin (sm_20_atomic_functions.h)
namespace at { namespace cuda { namespace detail {
template <typename T, typename IndexType> struct TensorInfo {
  T *data;
  IndexType sizes[25];
  IndexType strides[25];
  int dims;
};
template <typename T, typename IndexType, int Dims> struct IndexToOffset;
template <typename T, typename IndexType> struct IndexToOffset<T, IndexType, -1> {
  static __device__ IndexType get(IndexType linearId,
                                const TensorInfo<T, IndexType> &info);
};
} } }
// ---- end of declarations ----

__global__ void
scatter_kernel(const float *src_data,
               const at::cuda::detail::TensorInfo<int64_t, int> index_info,
               float *out_data) {
  const int E = 40;
  const int K = 8;
  const int N = 12;
  const int numel = 320;

  int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;

  int b = thread_idx / (E * K);
  int k = thread_idx % K;

  if (thread_idx < numel) {
    int offset = at::cuda::detail::IndexToOffset<int64_t, int, -1>::get(
        thread_idx, index_info);
    int64_t idx = index_info.data[offset];

    atomicAdd(out_data + b * N * K + idx * K + k, src_data[thread_idx]);
  }
}
