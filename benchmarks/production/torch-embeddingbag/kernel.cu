// PyTorch aten/src/ATen/native/cuda/EmbeddingBag.cu @ 7c9dacc9f66c9b48da8b0d1acf5ec8824c91c962,
// lines 111-178 (EmbeddingBag_updateOutputKernel_sum_mean), as launched by _embedding_bag_cuda
// (lines 339-436, mode != MAX branch, !USE_ROCM), instantiated for
//   scalar_t = float, index_t = int, accscalar_t = acc_type<float, true> = float
//   (fp32 weight, int32 indices/offsets; mode = SUM, per_sample_weights = None,
//    padding_idx = -1 (None), include_last_offset = false)
// Helpers inlined at the same commit from:
//   aten/src/ATen/ceil_div.h                  (at::ceil_div<int64_t>)
//   aten/src/ATen/native/EmbeddingBag.h       lines 13-17 (EmbeddingBagMode)
// The MAX-mode kernel (lines 52-109, inside the pinned range) is not launched for mode = SUM.
// See NOTES.md for every change.
//
// Upstream launch: grid = 1024, block = dim3(32, 8) (!USE_ROCM), no dynamic shared memory.
// PLACEHOLDER: the lemma launch grammar takes only a 1-D block, so `block 256` below means
// blockDim = (256, 1, 1). That is a DIFFERENT launch from the upstream dim3(32, 8) (it would give
// chunksPerBag = 1, chunkStride = 1024), not an equivalent rewriting; the line stands in for
// dim3(32, 8) until the grammar can state a 2-D block (blocker: 2-D thread block).
//
// lemma: shape input 10
// lemma: shape offsets 5
// lemma: shape weight 10 40
// lemma: shape ret 5 40
// lemma: shape offset2bag 10
// lemma: shape bag_size 5
// lemma: launch EmbeddingBag_updateOutputKernel_sum_mean grid 1024 block 256

// Port scaffolding (NOTES.md, NVRTC): upstream takes int64_t from host headers (ATen), which NVRTC
// does not have.
typedef long long int64_t;

// --- aten/src/ATen/native/EmbeddingBag.h
enum class EmbeddingBagMode {
  SUM = 0,
  MEAN = 1,
  MAX = 2,
};

// --- aten/src/ATen/ceil_div.h, T = int64_t
__device__ int64_t ceil_div(int64_t a, int64_t b) {
  return (a + b - 1) / b;
}

// This kernel assumes that all input tensors except `weight` and
// per_sample_weights are contiguous.
__global__ void EmbeddingBag_updateOutputKernel_sum_mean(
    const int *input, const int *offsets, const float *weight, float *ret,
    int *offset2bag, int *bag_size) {
  const int64_t numIndices = 10;
  const int64_t numBags = 5;
  const int64_t featureSize = 40;
  const int64_t weight_stride0 = 40;
  const int64_t weight_stride1 = 1;
  const int mode = 0;
  const float* per_sample_weights = nullptr;
  const int64_t per_sample_weights_stride = 0;
  const int padding_idx = -1;
  const int64_t numRows = 10;

  // the strategy here is that each bag x feature is handled by a single thread

  using accscalar_t = float;
  int64_t chunksPerBag = ceil_div(featureSize, (int64_t)blockDim.x);
  int64_t numChunks = numBags * chunksPerBag;
  int64_t chunkOffset = blockIdx.x * blockDim.y + threadIdx.y;
  int64_t chunkStride = gridDim.x * blockDim.y;

  for (int64_t chunk = chunkOffset; chunk < numChunks; chunk += chunkStride) {
    int64_t featureDim = (chunk % chunksPerBag) * blockDim.x + threadIdx.x;
    if (featureDim < featureSize) {
      int64_t bag = chunk / chunksPerBag;
      const float *weightFeat = weight + featureDim * weight_stride1;
      int64_t begin = bag == 0 ? 0 : offsets[bag]; // forces first offset to be 0 instead of asserting on it
      int64_t end = (bag < numBags - 1) ? (offsets[bag + 1]) : numIndices;
      accscalar_t weightFeatSum = 0;
      int64_t bag_size_ = 0;

      // Separate validation loop reduces register pressure in the main loop below.
      // No early exit (break) on invalid input as benchmarking shows it degrades performance.
      bool has_invalid_index = false;
      for (int64_t emb = begin; emb < end; emb++) {
        int input_idx = input[emb];
        has_invalid_index = has_invalid_index || (input_idx < 0 || input_idx >= numRows);
      }

      for (int64_t emb = begin; emb < end; emb++) {
        int input_idx = input[emb];
        bool pad = (input_idx == padding_idx);
        const int64_t weightRow = input_idx * weight_stride0;
        float weightValue = weightFeat[weightRow];
        weightValue = pad ? static_cast<float>(0) : weightValue;
        if (per_sample_weights) {
          accscalar_t scaleWeightBy = static_cast<accscalar_t>(
              per_sample_weights[emb * per_sample_weights_stride]);
          weightFeatSum += scaleWeightBy * static_cast<accscalar_t>(weightValue);
        } else {
          weightFeatSum += static_cast<accscalar_t>(weightValue);
        }
        bag_size_ += pad ? 0 : 1;

        if (featureDim == 0) {
          offset2bag[emb] = bag;
        }
      }
      if (mode == static_cast<int64_t>(EmbeddingBagMode::MEAN)) {
        if (bag_size_ != 0) {
          weightFeatSum = weightFeatSum / static_cast<accscalar_t>(bag_size_);
        }
      }
      bag_size[bag] = bag_size_;
      ret[bag * featureSize + featureDim] = static_cast<float>(weightFeatSum);
    }
  }
}
