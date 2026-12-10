// pytorch_scatter csrc/cuda/scatter_cuda.cu @ f514c10f920b5aeed2eb162092f0ad20d3edee52,
// lines 13-32 (scatter_kernel), as launched by scatter_cuda (lines 58-138) for
//   scalar_t = float (AT_DISPATCH_ALL_TYPES_AND2 with src.dtype = float32),
//   REDUCE = SUM (AT_DISPATCH_REDUCTION_TYPES, reduce = sum: torch_scatter::scatter_sum),
//   dim = 0, optional_out given (no out.fill_), index of shape [E] broadcast to [E, K].
// Reducer<float, SUM>::atomic_write (csrc/cuda/reducer.cuh:102-113) and
// atomAdd(float *, float) (csrc/cuda/atomics.cuh:166-168) are inlined.
// at::cuda::detail::TensorInfo / IndexToOffset are ATen (PyTorch) helpers of the same kind:
// inlined below from the pinned PyTorch commit (host-only members left out). See NOTES.md.
//
// lemma: shape src_data 40 8
// lemma: shape index 40
// lemma: shape out_data 12 8
// lemma: update ret out_data
// lemma: launch scatter_kernel grid 2 block 256

// Port scaffolding (NOTES.md, NVRTC): int64_t is a typedef, NVRTC has no host headers.
typedef long long int64_t;

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962 (PyTorch),
// lines 7-36 and 74-114, verbatim except that the host-only members (constructors, reduceDim,
// collapseDims, which need ATen and TORCH_CHECK) are left out.
#define MAX_TENSORINFO_DIMS 25

namespace at { namespace cuda { namespace detail {

// CUDA kernel argument that defines tensor layout
template <typename T, typename IndexType>
struct TensorInfo {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  T* data;
  IndexType sizes[MAX_TENSORINFO_DIMS];
  IndexType strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
template <typename T, typename IndexType, int Dims>
struct IndexToOffset {
  static __host__ __device__ IndexType get(
    IndexType linearId,
    const TensorInfo<T, IndexType>& info) {

    IndexType offset = 0;

    // Uses static dims
    for (int i = Dims - 1; i > 0; --i) {
      IndexType curDimIndex = linearId % info.sizes[i];
      IndexType curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// Uses dynamic (runtime) instead of static (compile time) dims
template <typename T, typename IndexType>
struct IndexToOffset<T, IndexType, -1> {
  static inline __host__ __device__ IndexType get(
    IndexType linearId,
    const TensorInfo<T, IndexType>& info) {

      IndexType offset = 0;

      for (int i = info.dims - 1; i > 0; --i) {
        IndexType curDimIndex = linearId % info.sizes[i];
        IndexType curDimOffset = curDimIndex * info.strides[i];
        offset += curDimOffset;
        linearId /= info.sizes[i];
      }

      return offset + linearId * info.strides[0];
  }
};

} } } // namespace at::cuda::detail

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
