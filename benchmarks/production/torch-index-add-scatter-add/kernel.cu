// PyTorch aten/src/ATen/native/cuda/Indexing.cu @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 1533-1578 (indexFuncSmallIndex), as launched by index_add_cuda_impl (lines 1949-2132)
// through SMALL_INDEX(scalar_t, index_t, unsigned int, 2, 2, -2), instantiated for
//   T = float (scalar_t, result.dtype = float32), IndicesType = int (index_t, index.dtype = int32),
//   IndexType = unsigned int (canUse32BitIndexMath), DstDim = SrcDim = 2, IdxDim = -2,
//   func_t = ReduceAdd (reduce_add), CUDA build (USE_ROCM not defined).
// Call: torch.index_add(self [129, 4], dim = 1, index int32 [5], source [129, 5], alpha = 0.5).
// Helpers inlined from the same commit: TensorInfo / IndexToOffset
// (aten/src/ATen/cuda/detail/TensorInfo.cuh), ReduceAdd (Indexing.cu lines 1040-1057),
// fastAtomicAdd / fastSpecializedAtomicAdd (torch/headeronly/cuda/KernelUtils.h lines 242-268),
// gpuAtomicAddNoReturn / gpuAtomicAdd for float (torch/headeronly/cuda/Atomic.h lines 268-270, 383-385).
// The TensorInfo kernel arguments are built as const locals from the values the host gives them
// at these shapes. See NOTES.md for every change.
//
// lemma: shape self 129 4
// lemma: shape index 5
// lemma: shape source 129 5
// lemma: update ret self
// lemma: launch indexFuncSmallIndex grid 2 block 128

// Port scaffolding (NOTES.md, NVRTC): no host headers; int64_t is a typedef.
typedef long long int64_t;

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh line 7
#define MAX_TENSORINFO_DIMS 25

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh lines 9-36: TensorInfo<float, unsigned int>
// (host-only constructors, reduceDim and collapseDims removed)
// CUDA kernel argument that defines tensor layout
struct TensorInfo_float_uint {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  float* data;
  unsigned int sizes[MAX_TENSORINFO_DIMS];
  unsigned int strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// --- same, TensorInfo<const float, unsigned int>
// CUDA kernel argument that defines tensor layout
struct TensorInfo_cfloat_uint {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  const float* data;
  unsigned int sizes[MAX_TENSORINFO_DIMS];
  unsigned int strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// --- same, TensorInfo<const int, unsigned int>
// CUDA kernel argument that defines tensor layout
struct TensorInfo_cint_uint {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  const int* data;
  unsigned int sizes[MAX_TENSORINFO_DIMS];
  unsigned int strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh lines 75-94: IndexToOffset<float, unsigned int, 2>
// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
struct IndexToOffset_float_uint_2 {
  static __host__ __device__ unsigned int get(
    unsigned int linearId,
    const TensorInfo_float_uint& info) {

    unsigned int offset = 0;

    // Uses static dims
    for (int i = 2 - 1; i > 0; --i) {
      unsigned int curDimIndex = linearId % info.sizes[i];
      unsigned int curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// --- same, IndexToOffset<const float, unsigned int, 2>
// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
struct IndexToOffset_cfloat_uint_2 {
  static __host__ __device__ unsigned int get(
    unsigned int linearId,
    const TensorInfo_cfloat_uint& info) {

    unsigned int offset = 0;

    // Uses static dims
    for (int i = 2 - 1; i > 0; --i) {
      unsigned int curDimIndex = linearId % info.sizes[i];
      unsigned int curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// --- same, IndexToOffset<const int, unsigned int, -2> (the primary template: there is no -2
// specialization at this commit)
// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
struct IndexToOffset_cint_uint_m2 {
  static __host__ __device__ unsigned int get(
    unsigned int linearId,
    const TensorInfo_cint_uint& info) {

    unsigned int offset = 0;

    // Uses static dims
    for (int i = -2 - 1; i > 0; --i) {
      unsigned int curDimIndex = linearId % info.sizes[i];
      unsigned int curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// --- torch/headeronly/cuda/Atomic.h lines 268-270
inline __device__ float gpuAtomicAdd(float* address, float val) {
  return atomicAdd(address, val);
}

// --- torch/headeronly/cuda/Atomic.h lines 383-385 (#else of USE_ROCM)
inline __device__ void gpuAtomicAddNoReturn(float* address, float val) {
  gpuAtomicAdd(address, val);
}

// --- torch/headeronly/cuda/KernelUtils.h lines 242-254:
// fastSpecializedAtomicAdd<float, int64_t> (the overload for neither Half nor BFloat16)
__device__ __forceinline__ void fastSpecializedAtomicAdd(
    float* tensor,
    int64_t index,
    const int64_t numel,
    float value) {
  gpuAtomicAddNoReturn(tensor + index, value);
}

// --- torch/headeronly/cuda/KernelUtils.h lines 256-268: fastAtomicAdd<float, int64_t>
__device__ __forceinline__ void fastAtomicAdd(
    float* tensor,
    int64_t index,
    const int64_t numel,
    float value,
    bool fast_atomics) {
  if (fast_atomics) {
    fastSpecializedAtomicAdd(tensor, index, numel, value);
  } else {
    gpuAtomicAddNoReturn(tensor + index, value);
  }
}

// --- aten/src/ATen/native/cuda/Indexing.cu lines 1040-1056 (operator() for scalar_t = float,
// #else of USE_ROCM)
class ReduceAdd {
 public:
  constexpr __device__ void operator() (float* self_data_start, int64_t index, int64_t numel, const float * src_data) const {
    fastAtomicAdd(self_data_start, index, numel, *src_data, true);
  }
};

// --- aten/src/ATen/native/cuda/Indexing.cu lines 1533-1578
// We prefer this kernel to avoid reloading index points if the number
// of indices is a small number.
// This kernel in fact works for all choices of problem size, but if
// the number of indices chosen is large, then the
// indexFuncLargeIndex kernel is a better choice to increase
// parallelism.
__global__ void indexFuncSmallIndex(float* self,
                                    const float* source,
                                    const int* index) {
  // Kernel arguments of the launch at these shapes (see NOTES.md), as const locals.
  const TensorInfo_float_uint dst = {self, {129, 1}, {4, 1}, 2};
  const TensorInfo_cfloat_uint src = {source, {129, 1}, {5, 1}, 2};
  const TensorInfo_cint_uint indices = {index, {5}, {1}, 1};
  const int dstAddDim = 1;
  const int srcAddDim = 1;
  const unsigned int innerSize = 129;
  const int64_t dstAddDimSize = 4;
  const int64_t dstNumel = 516;
  const ReduceAdd op = ReduceAdd();
  const float alpha = 0.5f;
  // In order to avoid reloading the index that we are copying, load
  // it once to handle all of the points that are being selected, so
  // it can be reused as much as possible. This kernel is chosen when
  // this is a good choice (small number of chosen indices), since
  // re-accessing indices in addition to src elements can be slow.
  for (unsigned int srcIndex = 0; srcIndex < indices.sizes[0]; ++srcIndex) {
    unsigned int dstIndex =
        indices.data[IndexToOffset_cint_uint_m2::get(srcIndex, indices)];

    // We stride over the output ignoring the indexed dimension
    // (innerSize), whose offset calculation is handled differently
    for (unsigned int linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
         linearIndex < innerSize;
         linearIndex += gridDim.x * blockDim.x) {
      unsigned int dstOffset =
          IndexToOffset_float_uint_2::get(linearIndex, dst);
      dstOffset += dstIndex * dst.strides[dstAddDim];

      unsigned int srcOffset =
          IndexToOffset_cfloat_uint_2::get(linearIndex, src);
      srcOffset += srcIndex * src.strides[srcAddDim];

      float val = src.data[srcOffset] * alpha;
      op(dst.data, dstOffset, dstNumel, &val);
    }

  }
}
