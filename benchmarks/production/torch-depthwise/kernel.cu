// PyTorch aten/src/ATen/native/cuda/DepthwiseConv2d.cu @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 32-138 (conv_depthwise2d_forward_kernel_generic), as launched by conv_depthwise2d_forward_out
// (lines 360-451), instantiated for
//   scalar_t = float, index_t = int (deduced from `int32_t n`), acc_t = at::acc_type<float, true> = float,
//   kernel 2 x 3 (kW = 3, kH = 2: not 5x5 / 3x3 / 1x1, so the generic kernel is launched),
//   stride 1, padding 0, dilation 1, depthwise multiplier 1, with bias.
// PackedTensorAccessor32 (torch/headeronly/core/TensorAccessor.h, aten/src/ATen/core/TensorAccessor.h),
// C10_LAUNCH_BOUNDS_1 / C10_HOST_DEVICE (torch/headeronly/macros/Macros.h) and CUDA_KERNEL_LOOP_TYPE
// (aten/src/ATen/cuda/detail/KernelUtils.h) inlined from the same commit. See NOTES.md.
//
// lemma: shape input 2 2 3 4
// lemma: shape weight 2 1 2 3
// lemma: shape bias 2
// lemma: shape ret 2 2 2 2
// lemma: launch conv_depthwise2d_forward_kernel_generic grid 1 block 1024

// Port scaffolding (NOTES.md, NVRTC): upstream takes int64_t from host headers (<cstdint> through
// the ATen include chain), which NVRTC does not have.
typedef long long int64_t;

// --- torch/headeronly/core/TensorAccessor.h: GenericPackedTensorAccessorBase<IndexBoundsCheck<4, int>,
// const float, 4, DefaultPtrTraits, int> (device members) and GenericPackedTensorAccessor<..., 4, ...>
// = at::PackedTensorAccessor32<const float, 4, DefaultPtrTraits>
class GenericPackedTensorAccessorBase_const_float_4_int {
 public:
  using PtrType = const float*;
  __host__ __device__ int stride(int i) const {
    return strides_[i];
  }
  __host__ __device__ int size(int i) const {
    return sizes_[i];
  }
  __host__ __device__ PtrType data() {
    return data_;
  }
  __host__ __device__ const PtrType data() const {
    return data_;
  }

 protected:
  PtrType data_;
  // NOLINTNEXTLINE(*c-arrays*)
  int sizes_[4];
  // NOLINTNEXTLINE(*c-arrays*)
  int strides_[4];
};

class PackedTensorAccessor32_const_float_4 : public GenericPackedTensorAccessorBase_const_float_4_int {
 public:
  using PtrType = const float*;
};

// --- same, for <float, 4> = at::PackedTensorAccessor32<float, 4, DefaultPtrTraits>
class GenericPackedTensorAccessorBase_float_4_int {
 public:
  using PtrType = float*;
  __host__ __device__ int stride(int i) const {
    return strides_[i];
  }
  __host__ __device__ int size(int i) const {
    return sizes_[i];
  }
  __host__ __device__ PtrType data() {
    return data_;
  }
  __host__ __device__ const PtrType data() const {
    return data_;
  }

 protected:
  PtrType data_;
  // NOLINTNEXTLINE(*c-arrays*)
  int sizes_[4];
  // NOLINTNEXTLINE(*c-arrays*)
  int strides_[4];
};

class PackedTensorAccessor32_float_4 : public GenericPackedTensorAccessorBase_float_4_int {
 public:
  using PtrType = float*;
};

// --- same, for <const float, 1> = at::PackedTensorAccessor32<const float, 1, DefaultPtrTraits>
class GenericPackedTensorAccessorBase_const_float_1_int {
 public:
  using PtrType = const float*;
  __host__ __device__ int stride(int i) const {
    return strides_[i];
  }
  __host__ __device__ int size(int i) const {
    return sizes_[i];
  }
  __host__ __device__ PtrType data() {
    return data_;
  }
  __host__ __device__ const PtrType data() const {
    return data_;
  }

 protected:
  PtrType data_;
  // NOLINTNEXTLINE(*c-arrays*)
  int sizes_[1];
  // NOLINTNEXTLINE(*c-arrays*)
  int strides_[1];
};

class PackedTensorAccessor32_const_float_1 : public GenericPackedTensorAccessorBase_const_float_1_int {
 public:
  using PtrType = const float*;
};

// --- aten/src/ATen/native/cuda/DepthwiseConv2d.cu: conv_depthwise2d_forward_kernel_generic<float, int>
__global__ void
__launch_bounds__((((1024) <= 1024) ? (1024) : 256))
conv_depthwise2d_forward_kernel_generic(
    const PackedTensorAccessor32_const_float_4 input,
    PackedTensorAccessor32_float_4 ret,
    const PackedTensorAccessor32_const_float_4 weight,
    const PackedTensorAccessor32_const_float_1 bias) {
  const bool biasEnabled = true;
  const int totalElements = 16;
  const int outputChannels = 2;
  const int depthwiseMultiplier = 1;
  const int inputWidth = 4, inputHeight = 3;
  const int outputWidth = 2, outputHeight = 2;
  const int kernelWidth = 3, kernelHeight = 2;
  const int strideWidth = 1, strideHeight = 1;
  const int padWidth = 0, padHeight = 0;
  const int dilationWidth = 1, dilationHeight = 1;
  using acc_t = float;

  int64_t _i_n_d_e_x = ((int64_t) blockIdx.x) * blockDim.x + threadIdx.x;
  for (int linearIndex=_i_n_d_e_x; _i_n_d_e_x < (totalElements); _i_n_d_e_x+=blockDim.x * gridDim.x, linearIndex=_i_n_d_e_x) {
    //calculate n,c,h,w indices, replacing modulos by divide and multiply add,
    //result is same as would be in the code below
    //const int n = linearIndex / batchStride; //batchStride = outputChannels * outputHeight * outputWidth
    //const int c = (linearIndex / channelStride) % outputChannels; //channelStride = outputHeight * outputWidth
    //const int h = (linearIndex / outputWidth) % outputHeight;
    //const int w = linearIndex % outputWidth;

    int indtmp1 = linearIndex/outputWidth;
    const int w = linearIndex - indtmp1 * outputWidth;
    int indtmp2 = indtmp1/outputHeight;
    const int h = indtmp1 - indtmp2 * outputHeight;
    indtmp1 = indtmp2;
    indtmp2 = indtmp1/outputChannels;
    const int c = indtmp1 - indtmp2 * outputChannels;
    const int n = indtmp2;

    int inputChannel = c;
    int inputChannels = outputChannels;
    if (depthwiseMultiplier !=1) {
      inputChannel /= depthwiseMultiplier;
      inputChannels /= depthwiseMultiplier;
    }

    int weightOffset = c * kernelHeight * kernelWidth;

    // By precisely computing the filtering boundaries, we avoid repeating several
    // expensive edge condition checks for every fetched item. If the input element is
    // resident in L1, then the extra branches and comparisons would have been
    // comparable in terms of cycles with the actual data fetch. Therefore computing
    // boundaries ahead of the loop showed significant performance boost.

    int kHmin = 0, kHmax = kernelHeight, kWmin = 0, kWmax = kernelWidth;

    // Top
    int h_in_min = -padHeight + h * strideHeight;
    if (h_in_min < 0) {
      kHmin =  -h_in_min / dilationHeight;
      if ((-h_in_min) % dilationHeight > 0) {
        kHmin++;
      }
    }

    // Bottom
    int h_in_max = h_in_min + (kernelHeight - 1) * dilationHeight - inputHeight + 1;
    if (h_in_max >= 0) {
      kHmax = kernelHeight - h_in_max / dilationHeight;
      if (h_in_max % dilationHeight > 0) {
        kHmax--;
      }
    }

    // Left
    int w_in_min = -padWidth + w * strideWidth;
    if (w_in_min < 0) {
      kWmin = -w_in_min / dilationWidth;
      if ((-w_in_min) % dilationWidth > 0) {
        kWmin++;
      }
    }

    // Right
    int w_in_max = w_in_min + (kernelWidth - 1) * dilationWidth - inputWidth + 1;
    if (w_in_max >= 0) {
      kWmax = kernelWidth - w_in_max / dilationWidth;
      if (w_in_max % dilationWidth > 0) {
        kWmax--;
      }
    }

    acc_t value = biasEnabled ? static_cast<acc_t>(bias.data()[c]) : acc_t(0);
    const int offset0 = (n * inputChannels + inputChannel) * inputHeight * inputWidth;

    for (int kH = kHmin; kH < kHmax; ++kH) {
      const int h_in = -padHeight + h * strideHeight + kH * dilationHeight;
      for (int kW = kWmin; kW < kWmax; ++kW) {
        const int w_in = -padWidth + w * strideWidth + kW * dilationWidth;
        const int offset = offset0 + h_in * inputWidth + w_in;
        value += (static_cast<acc_t>(weight.data()[weightOffset + kH * kernelWidth + kW]) *
                    static_cast<acc_t>(input.data()[offset]));
      }
    }
    ret.data()[linearIndex] = static_cast<float>(value);
  }
}
