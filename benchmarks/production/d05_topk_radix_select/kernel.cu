// PyTorch aten/src/ATen/native/cuda/TensorTopK.cu @ 7ae3cf1096b3714a72aba1faaaadda1f24dd4c90,
// lines 39-183 (sbtopk::gatherTopK, the !USE_ROCM version), as launched by sbtopk::launch
// (lines 631-664) from launch_gather_topk_kernel (RUN_T(uint32_t) -> RUN_DIM -> RUN_MB(uint32_t, 2)
// -> sbtopk::launch, since should_use_multiblock(2, 40) is false), instantiated for
//   T = float, IndexType = uint32_t (canUse32BitIndexMath), Dim = 2, WithKthValues = false,
//   CUDA build (USE_ROCM not defined), device compilation (__CUDA_ARCH__ defined).
// Call: torch.topk(x [2, 40] fp32 contiguous, k = 4, dim = -1, largest = True, sorted = False).
// Helpers inlined from the same commit (see NOTES.md for files and line ranges):
//   SortingRadixSelect.cuh   TopKTypeConfig<float>, RADIX_*, countRadixUsingMask, findPattern,
//                            radixSelect (the !USE_ROCM paths)
//   ATen/cuda/ScanUtils.cuh  inclusiveBinaryPrefixScan, exclusiveBinaryPrefixScan
//   ATen/cuda/AsmUtils.cuh   Bitfield<unsigned int>, getLaneId, getLaneMaskLe (device asm)
//   ATen/cuda/DeviceUtils.cuh WARP_BALLOT, doLdg
//   ATen/cuda/detail/TensorInfo.cuh  TensorInfo, IndexToOffset
//   ATen/native/cuda/SortingCommon.cuh getLinearBlockId
//   ATen/ceil_div.h          ceil_div, round_up
//   torch/headeronly/macros/Macros.h C10_WARP_SIZE, C10_LAUNCH_BOUNDS_1
// The TensorInfo and scalar kernel arguments are built as const locals from the values the host
// gives them at these shapes. See NOTES.md for every change.
//
// lemma: shape x 2 40
// lemma: shape ret0 2 4
// lemma: shape ret1 2 4
// lemma: launch gatherTopK grid 2 block 64

// Port scaffolding (NOTES.md, NVRTC): no host headers; fixed-width integers are typedefs.
typedef long long int64_t;
typedef unsigned int uint32_t;

// --- torch/headeronly/macros/Macros.h line 412 (#else of USE_ROCM)
#define C10_WARP_SIZE 32

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh line 7
#define MAX_TENSORINFO_DIMS 25

// --- aten/src/ATen/ceil_div.h lines 10-13: ceil_div<uint32_t>
// (C10_ALWAYS_INLINE C10_HOST_DEVICE expanded, Macros.h lines 227 and 269)
__attribute__((__always_inline__)) inline __host__ __device__ uint32_t ceil_div_uint32(uint32_t a, uint32_t b) {
  return (a + b - 1) / b;
}

// --- same, ceil_div<int>
__attribute__((__always_inline__)) inline __host__ __device__ int ceil_div_int(int a, int b) {
  return (a + b - 1) / b;
}

// --- aten/src/ATen/ceil_div.h lines 19-22: round_up<uint32_t>
__attribute__((__always_inline__)) inline __host__ __device__ uint32_t round_up(uint32_t a, uint32_t b) {
  return ceil_div_uint32(a, b) * b;
}

// --- aten/src/ATen/cuda/DeviceUtils.cuh lines 28-37 (#else of USE_ROCM)
__device__ __forceinline__ unsigned int WARP_BALLOT(int predicate, unsigned int mask = 0xffffffff)
{
    return __ballot_sync(mask, predicate);
}

// --- aten/src/ATen/cuda/DeviceUtils.cuh lines 111-121: doLdg<float> (!USE_ROCM)
/**
 * For CC 3.5+, perform a load using __ldg
 */
__device__ __forceinline__ float doLdg(const float* p) {
  return __ldg(p);
}

// --- aten/src/ATen/cuda/AsmUtils.cuh lines 11-47: Bitfield<unsigned int> (__CUDA_ARCH__ branches)
struct Bitfield_uint {
  static __device__ __host__ __forceinline__
  unsigned int getBitfield(unsigned int val, int pos, int len) {
    unsigned int ret;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(ret) : "r"(val), "r"(pos), "r"(len));
    return ret;
  }

  static __device__ __host__ __forceinline__
  unsigned int setBitfield(unsigned int val, unsigned int toInsert, int pos, int len) {
    unsigned int ret;
    asm("bfi.b32 %0, %1, %2, %3, %4;" :
        "=r"(ret) : "r"(toInsert), "r"(val), "r"(pos), "r"(len));
    return ret;
  }
};

// --- aten/src/ATen/cuda/AsmUtils.cuh lines 87-95 (!USE_ROCM)
__device__ __forceinline__ int getLaneId() {
  int laneId;
  asm("mov.s32 %0, %%laneid;" : "=r"(laneId) );
  return laneId;
}

// --- aten/src/ATen/cuda/AsmUtils.cuh lines 110-121 (!USE_ROCM)
__device__ __forceinline__ unsigned getLaneMaskLe() {
  unsigned mask;
  asm("mov.u32 %0, %%lanemask_le;" : "=r"(mask));
  return mask;
}

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh lines 9-36: TensorInfo<const float, uint32_t>
// (host-only constructors, reduceDim and collapseDims removed)
// CUDA kernel argument that defines tensor layout
struct TensorInfo_cfloat_uint {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  const float* data;
  uint32_t sizes[MAX_TENSORINFO_DIMS];
  uint32_t strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// --- same, TensorInfo<float, uint32_t>
// CUDA kernel argument that defines tensor layout
struct TensorInfo_float_uint {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  float* data;
  uint32_t sizes[MAX_TENSORINFO_DIMS];
  uint32_t strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// --- same, TensorInfo<int64_t, uint32_t>
// CUDA kernel argument that defines tensor layout
struct TensorInfo_int64_uint {
  // Contiguous tensors of more than one dimension are collapsed down
  // to one tensor
  __host__ __device__ inline bool isContiguous() const {
    return (dims == 1 && strides[0] == 1);
  }

  int64_t* data;
  uint32_t sizes[MAX_TENSORINFO_DIMS];
  uint32_t strides[MAX_TENSORINFO_DIMS];
  int dims;
};

// --- aten/src/ATen/cuda/detail/TensorInfo.cuh lines 75-94: IndexToOffset<const float, uint32_t, 2>
// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
struct IndexToOffset_cfloat_uint_2 {
  static __host__ __device__ uint32_t get(
    uint32_t linearId,
    const TensorInfo_cfloat_uint& info) {

    uint32_t offset = 0;

    // Uses static dims
    for (int i = 2 - 1; i > 0; --i) {
      uint32_t curDimIndex = linearId % info.sizes[i];
      uint32_t curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// --- same, IndexToOffset<float, uint32_t, 2>
// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
struct IndexToOffset_float_uint_2 {
  static __host__ __device__ uint32_t get(
    uint32_t linearId,
    const TensorInfo_float_uint& info) {

    uint32_t offset = 0;

    // Uses static dims
    for (int i = 2 - 1; i > 0; --i) {
      uint32_t curDimIndex = linearId % info.sizes[i];
      uint32_t curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// --- same, IndexToOffset<int64_t, uint32_t, 2>
// Translate a linear index for the apply to a T* offset;
// specialized on `Dims` to reduce nvcc compilation time
struct IndexToOffset_int64_uint_2 {
  static __host__ __device__ uint32_t get(
    uint32_t linearId,
    const TensorInfo_int64_uint& info) {

    uint32_t offset = 0;

    // Uses static dims
    for (int i = 2 - 1; i > 0; --i) {
      uint32_t curDimIndex = linearId % info.sizes[i];
      uint32_t curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};

// --- aten/src/ATen/native/cuda/SortingCommon.cuh lines 62-66: getLinearBlockId<uint32_t>
__device__ __forceinline__ uint32_t getLinearBlockId() {
  return blockIdx.z * gridDim.y * gridDim.x + blockIdx.y * gridDim.x +
      blockIdx.x;
}

// --- aten/src/ATen/native/cuda/TensorTopK.cu lines 32-37: sbtopk::AddOp<uint32_t>
struct AddOp_uint {
  __device__ __forceinline__ uint32_t operator()(uint32_t const &lhs, uint32_t const &rhs) {
    return (lhs + rhs);
  }
};

// --- aten/src/ATen/cuda/ScanUtils.cuh lines 12-59:
// inclusiveBinaryPrefixScan<uint32_t, false, AddOp<uint32_t>> (!USE_ROCM)
// Inclusive prefix sum for binary vars using intra-warp voting +
// shared memory
__device__ void inclusiveBinaryPrefixScan_uint_false(uint32_t* smem, bool in, uint32_t* out, AddOp_uint binop) {
  // Within-warp, we use warp voting.
  uint32_t vote = WARP_BALLOT(in);
  uint32_t index = __popc(getLaneMaskLe() & vote);
  uint32_t carry = __popc(vote);

  int warp = threadIdx.x / C10_WARP_SIZE;

  // Per each warp, write out a value
  if (getLaneId() == 0) {
    smem[warp] = carry;
  }

  __syncthreads();

  // Sum across warps in one thread. This appears to be faster than a
  // warp shuffle scan for CC 3.0+
  if (threadIdx.x == 0) {
    int current = 0;
    for (int i = 0; i < blockDim.x / C10_WARP_SIZE; ++i) {
      uint32_t v = smem[i];
      smem[i] = binop(smem[i], current);
      current = binop(current, v);
    }
  }

  __syncthreads();

  // load the carry from the preceding warp
  if (warp >= 1) {
    index = binop(index, smem[warp - 1]);
  }

  *out = index;

  if (false) {
    __syncthreads();
  }
}

// --- aten/src/ATen/cuda/ScanUtils.cuh lines 61-76:
// exclusiveBinaryPrefixScan<uint32_t, true, AddOp<uint32_t>>
// Exclusive prefix sum for binary vars using intra-warp voting +
// shared memory
__device__ void exclusiveBinaryPrefixScan_uint_true(uint32_t* smem, bool in, uint32_t* out, uint32_t* carry, AddOp_uint binop) {
  inclusiveBinaryPrefixScan_uint_false(smem, in, out, binop);

  // Inclusive to exclusive
  *out -= (uint32_t) in;

  // The outgoing carry for all threads is the last warp's sum
  *carry = smem[ceil_div_int(blockDim.x, C10_WARP_SIZE) - 1];

  if (true) {
    __syncthreads();
  }
}

// --- aten/src/ATen/native/cuda/SortingRadixSelect.cuh lines 13-39: TopKTypeConfig<float>
struct TopKTypeConfig_float {
  typedef uint32_t RadixType;

  // Converts a float to an integer representation with the same
  // sorting; i.e., for floats f1, f2:
  // if f1 < f2 then convert(f1) < convert(f2)
  // We use this to enable radix selection of floating-point values.
  // This also gives a relative order for NaNs, but that's ok, as they
  // will all be adjacent
  // neg inf: signbit=1 exp=ff fraction=0 --> radix = 0 00 ff..
  // pos inf: signbit=0 exp=ff fraction=0 --> radix = 1 ff 00..
  // pos nan: signbit=0 exp=ff fraction>0 --> radix = 1 ff x>0
  // neg nan: signbit=1 exp=ff fraction>0 --> radix = 0 00 x<ff...
  static inline __device__ RadixType convert(float v) {
    RadixType x = __float_as_int(v);
    RadixType mask = (x & 0x80000000) ? 0xffffffff : 0x80000000;

    return (v == v) ? (x ^ mask) : 0xffffffff;
  }

  static inline __device__ float deconvert(RadixType v) {
    RadixType mask = (v & 0x80000000) ? 0x80000000 : 0xffffffff;

    return __int_as_float(v ^ mask);
  }
};

// --- aten/src/ATen/native/cuda/SortingRadixSelect.cuh lines 159-162
// Over what radix we are selecting values
constexpr int RADIX_BITS = 2; // digits are base-(2 ^ RADIX_BITS)
constexpr int RADIX_SIZE = 4; // 2 ^ RADIX_BITS
constexpr int RADIX_MASK = (RADIX_SIZE - 1);

// --- aten/src/ATen/native/cuda/SortingRadixSelect.cuh lines 165-242:
// countRadixUsingMask<float, uint32_t, uint32_t, uint32_t, 4, 2>
// This function counts the distribution of all input values in a
// slice we are selecting by radix digit at `radixDigitPos`, but only
// those that pass the filter `((v & desiredMask) == desired)`.
// This produces and broadcasts the seen counts for a single block only.
// `smem` must have at least `RadixSize` elements.
__device__ void countRadixUsingMask(
    uint32_t counts[4],
    uint32_t* smem,
    uint32_t desired,
    uint32_t desiredMask,
    int radixDigitPos,
    uint32_t sliceSize,
    uint32_t withinSliceStride,
    const float* data) {
  // Clear out per-thread counts from a previous round
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    counts[i] = 0;
  }

  if (threadIdx.x < 4) {
    smem[threadIdx.x] = 0;
  }
  __syncthreads();

  // Scan over all the data. Upon a read, the warp will accumulate
  // counts per each digit in the radix using warp voting.
  // Must be called outside of loop to ensure all threads participate
  unsigned mask = WARP_BALLOT(threadIdx.x < sliceSize);
  for (uint32_t i = threadIdx.x; i < sliceSize;) {
    uint32_t val =
        TopKTypeConfig_float::convert(doLdg(&data[i * withinSliceStride]));

    bool hasVal = ((val & desiredMask) == desired);
    uint32_t digitInRadix = Bitfield_uint::getBitfield(
        val, radixDigitPos, 2);

#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      bool vote = hasVal && (digitInRadix == j);
      counts[j] += __popc(WARP_BALLOT(vote, mask));
    }
    i += blockDim.x;
    mask = WARP_BALLOT(i < sliceSize, mask);
  }

  // Now, for each warp, sum values
  // Note: uint64_t on Linux is unsigned long, but CUDA atomicAdd expects
  // unsigned long long. We use reinterpret_cast for compatibility.
  if (getLaneId() == 0) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      atomicAdd(&smem[i], counts[i]);
    }
  }

  __syncthreads();

  // For each thread, read in the total counts
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    counts[i] = smem[i];
  }

  __syncthreads();
}

// --- aten/src/ATen/native/cuda/SortingRadixSelect.cuh lines 244-291:
// findPattern<float, uint32_t, uint32_t>
// This finds the unique value `v` that matches the pattern
// ((v & desired) == desiredMask) in our sorted int format
__device__ float findPattern(
    float* smem,
    const float* data,
    uint32_t sliceSize,
    uint32_t withinSliceStride,
    uint32_t desired,
    uint32_t desiredMask) {
  if (threadIdx.x < 2) {
    smem[threadIdx.x] = static_cast<float>(0);
  }
  __syncthreads();

  // All threads participate in the loop, in order to sync on the flag
  uint32_t numIterations = round_up(sliceSize, static_cast<uint32_t>(blockDim.x));
  for (uint32_t i = threadIdx.x; i < numIterations; i += blockDim.x) {
    bool inRange = (i < sliceSize);
    float v = inRange ? doLdg(&data[i * withinSliceStride])
                         : static_cast<float>(0);

    if (inRange &&
        ((TopKTypeConfig_float::convert(v) & desiredMask) == desired)) {
      // There should not be conflicts if we are using findPattern,
      // since the result is unique
      smem[0] = static_cast<float>(1);
      smem[1] = v; // can't use val as the flag, since it could be 0
    }

    __syncthreads();

    float found = smem[0];
    float val = smem[1];

    __syncthreads();

    // Check to see if a thread found the value
    if (found != static_cast<float>(0)) {
      // all threads return this value
      return val;
    }
  }

  // should not get here
  return static_cast<float>(0);
}

// --- aten/src/ATen/native/cuda/SortingRadixSelect.cuh lines 1860-2132:
// radixSelect<float, uint32_t, uint32_t> (the !USE_ROCM paths)
// Returns the top-Kth element found in the data using radix selection
__device__ void radixSelect(
    const float* data,
    uint32_t k,
    bool largest,
    uint32_t sliceSize,
    uint32_t withinSliceStride,
    uint32_t* smem,
    float* topK) {
  // Per-thread buckets into which we accumulate digit counts in our
  // radix
  //
  // counts must be index_t to safely handle sliceSize > INT_MAX.
  uint32_t counts[RADIX_SIZE];

  // We only consider elements x such that (x & desiredMask) == desired
  // Initially, we consider all elements of the array, so the above
  // statement is true regardless of input.
  uint32_t desired = 0;
  uint32_t desiredMask = 0;

  // We are looking for the top kToFind-th element when iterating over
  // digits; this count gets reduced by elimination when counting
  // successive digits
  uint32_t kToFind = k;

  // We start at the most significant digit in our radix, scanning
  // through to the least significant digit
  for (int digitPos = sizeof(float) * 8 - RADIX_BITS; digitPos >= 0;
       digitPos -= RADIX_BITS) {
    // Count radix distribution for the current position and reduce
    // across all threads

    countRadixUsingMask(
        counts,
        smem,
        desired,
        desiredMask,
        digitPos,
        sliceSize,
        withinSliceStride,
        data);

    auto found_unique = [&](int i, uint32_t count) -> bool {
      /* All threads have the same value in counts here, so all */
      /* threads will return from the function. */
      if (count == 1 && kToFind == 1) {
        /* There is a unique answer. */
        desired = Bitfield_uint::setBitfield(
            desired, i, digitPos, RADIX_BITS);
        desiredMask = Bitfield_uint::setBitfield(
            desiredMask, RADIX_MASK, digitPos, RADIX_BITS);

        /* The answer is now the unique element v such that: */
        /* (v & desiredMask) == desired */
        /* However, we do not yet know what the actual element is. We */
        /* need to perform a search through the data to find the */
        /* element that matches this pattern. */

        *topK = findPattern(
            (float*)smem,
            data,
            sliceSize,
            withinSliceStride,
            desired,
            desiredMask);

        return true;
      }
      return false;
    };
    auto found_non_unique = [&](int i, uint32_t count) -> bool {
      if (count >= kToFind) {
        desired = Bitfield_uint::setBitfield(
            desired, i, digitPos, RADIX_BITS);
        desiredMask = Bitfield_uint::setBitfield(
            desiredMask, RADIX_MASK, digitPos, RADIX_BITS);

        /* The top-Kth element v must now be one such that: */
        /* (v & desiredMask == desired) */
        /* but we haven't narrowed it down; we must check the next */
        /* least-significant digit */
        return true;
      }
      kToFind -= count;
      return false; // continue the loop
    };

    // All threads participate in the comparisons below to know the
    // final result
    if (largest) {
      // Process in descending order
#pragma unroll
      for (int i = RADIX_SIZE - 1; i >= 0; --i) {
        uint32_t count = counts[i];
        if (found_unique(i, count)) {
          return;
        }
        if (found_non_unique(i, count)) {
          break;
        }
      }
    } else {
      // Process in ascending order
#pragma unroll
      for (int i = 0; i < RADIX_SIZE; ++i) {
        uint32_t count = counts[i];
        if (found_unique(i, count)) {
          return;
        }
        if (found_non_unique(i, count)) {
          break;
        }
      }
    }
  } // end digitPos for

  // There is no unique result, but there is a non-unique result
  // matching `desired` exactly
  *topK = TopKTypeConfig_float::deconvert(desired);
}

// --- aten/src/ATen/native/cuda/TensorTopK.cu lines 41-183:
// sbtopk::gatherTopK<float, uint32_t, 2, false>
// (C10_LAUNCH_BOUNDS_1(1024) expanded, Macros.h lines 303-305 and 316-317, with
// CUDA_MAX_THREADS_PER_BLOCK = 1024 and CUDA_THREADS_PER_BLOCK_FALLBACK = 256, Macros.h lines 288 and 292)
__launch_bounds__((((1024) <= 1024) ? (1024) : 256))
__global__ void gatherTopK(const float* x, float* ret0, int64_t* ret1) {
  // Kernel arguments of the launch at these shapes (see NOTES.md), as const locals.
  const TensorInfo_cfloat_uint input = {x, {2, 1}, {40, 1}, 2};
  const uint32_t inputSliceSize = 40;
  const uint32_t outputSliceSize = 4; // aka `k`
  const bool largest = true;
  const uint32_t numInputSlices = 2;
  const uint32_t inputWithinSliceStride = 1;
  const TensorInfo_float_uint topK = {ret0, {2, 1}, {4, 1}, 2};
  const uint32_t topKWithinSliceStride = 1;
  const TensorInfo_int64_uint indices = {ret1, {2, 1}, {4, 1}, 2};
  const uint32_t indicesWithinSliceStride = 1;
  // smem is used for:
  // 1. radixSelect: radix bin counts (RADIX_SIZE=4 elements)
  // 2. exclusiveBinaryPrefixScan: warp prefix sums (≤32 elements)
  // 3. findPattern: flag and value (2 elements, cast to scalar_t*)
  //
  // Type must be IndexType to safely handle sliceSize > INT_MAX.
  // In radix selection, counts can exceed INT_MAX when billions of
  // elements fall into a single radix bin.
  __shared__ uint32_t smem[32];
  uint32_t slice = getLinearBlockId();
  if (slice >= numInputSlices) {
    return;
  }

  // Find the start offset for our slice
  uint32_t sliceStartIndex =
    IndexToOffset_cfloat_uint_2::get(slice, input);
  uint32_t topKSliceStartIndex =
    IndexToOffset_float_uint_2::get(slice, topK);
  uint32_t indicesSliceStartIndex =
    IndexToOffset_int64_uint_2::get(slice, indices);

  const float* inputSliceStart = &input.data[sliceStartIndex];
  float* topKSliceStart = &topK.data[topKSliceStartIndex];
  int64_t* indicesSliceStart = &indices.data[indicesSliceStartIndex];

  // Find the k-th highest element in our input
  float topKValue;
  {
    topKValue = static_cast<float>(0);
    radixSelect(
      inputSliceStart, outputSliceSize, largest,
      inputSliceSize, inputWithinSliceStride,
      smem, &topKValue);
  }
  const auto topKConverted = TopKTypeConfig_float::convert(topKValue);

  // Every value that is strictly less/greater than `pattern`
  // (depending on sort dir) in sorted int format is in the top-K.
  // The top-K value itself might not be unique.
  //
  // Since there are a variable number of elements that we see that
  // are within the top-k, we don't know at what index to write out
  // the resulting values.
  // In order to get this, we perform an exclusive prefix sum of
  // `hasTopK`. This will return the resulting index into which we
  // need to write the result, if a thread has a result.

  // All threads need to participate in the loop and the prefix sum,
  // but not necessarily in the load; hence loop bounds being rounded
  // up to a multiple of the block dim.
  uint32_t numIterations = round_up(inputSliceSize, (uint32_t) blockDim.x);
  uint32_t writeIndexStart = 0;

  for (uint32_t i = threadIdx.x; i < numIterations; i += blockDim.x) {
    bool inRange = (i < inputSliceSize);
    float v =
      inRange ? doLdg(&inputSliceStart[i * inputWithinSliceStride]) : static_cast<float>(0);
    const auto convertedV = TopKTypeConfig_float::convert(v);
    bool hasTopK;
    if (largest) {
      hasTopK = inRange && (convertedV > topKConverted);
    } else {
      hasTopK = inRange && (convertedV < topKConverted);
    }

    uint32_t index;
    uint32_t carry;
    exclusiveBinaryPrefixScan_uint_true(
        smem, hasTopK, &index, &carry, AddOp_uint());

    if (hasTopK) {
      uint32_t writeIndex = writeIndexStart + index;

      uint32_t topKOffset = writeIndex * topKWithinSliceStride;
      uint32_t indexOffset = writeIndex * indicesWithinSliceStride;

      topKSliceStart[topKOffset] = v;
      indicesSliceStart[indexOffset] = i;
    }

    writeIndexStart += carry;
  }

  // We need to fill in the rest with actual == top-K values.
  // The number that we need is outputSliceSize -
  // writeIndexStart. There might be more than that number available,
  // in which case we have to choose the first seen set. We do this
  // via a prefix sum to calculate indices for writing results.
  uint32_t topKRemaining = (outputSliceSize - writeIndexStart);

  for (uint32_t i = threadIdx.x; i < numIterations; i += blockDim.x) {
    bool inRange = (i < inputSliceSize);
    float v =
      inRange ? doLdg(&inputSliceStart[i * inputWithinSliceStride]) : static_cast<float>(0);
    const auto convertedV = TopKTypeConfig_float::convert(v);
    bool hasTopK = inRange && (convertedV == topKConverted);

    uint32_t index;
    uint32_t carry;
    exclusiveBinaryPrefixScan_uint_true(
        smem, hasTopK, &index, &carry, AddOp_uint());

    if (hasTopK && index < topKRemaining) {
      uint32_t writeIndex = writeIndexStart + index;

      uint32_t topKOffset = writeIndex * topKWithinSliceStride;
      uint32_t indexOffset = writeIndex * indicesWithinSliceStride;

      topKSliceStart[topKOffset] = v;
      indicesSliceStart[indexOffset] = i;
    }

    if (carry >= topKRemaining) {
      break;
    }

    topKRemaining -= carry;
    writeIndexStart += carry;
  }

}
