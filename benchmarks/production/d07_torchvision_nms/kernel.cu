// torchvision torchvision/csrc/ops/cuda/nms_kernel.cu @ 4174d08e42fb04453a373a1208bb086913347adf,
// lines 25 (threadsPerBlock), 40-53 (devIoU<T>), 55-102 (nms_kernel_impl<T>) and 104-147
// (gather_keep_from_mask), as launched by nms_kernel (lines 165-254) through
// launch_nms_kernel_impl (lines 152-163), instantiated for T = float (THO_DISPATCH_V2 over
// AT_FLOATING_TYPES + Half). AccType<float>::type = float (lines 31-38). ceil_div<int> inlined
// from torchvision/csrc/ops/cuda/cuda_helpers.h (lines 27-30) at the same commit.
// Runtime configuration: iou_threshold = 0.5, dets_num = n_boxes = 65.
// See NOTES.md for every change.
//
// Upstream launches for dets_num = 65 (col_blocks = ceil_div(65, 64) = 2):
//   nms_kernel_impl<float><<<dim3(2, 2), dim3(64), 0, stream>>>      (2-D grid: blockIdx.x, blockIdx.y)
//   gather_keep_from_mask<<<1, min(2, 64) = 2, 2 * sizeof(unsigned long long) = 16, stream>>>
// The `// lemma: launch` grammar has a 1-D grid and no dynamic shared memory: the first line below
// states the 2 * 2 = 4 blocks, not the (2, 2) shape the kernel reads through blockIdx.x / blockIdx.y,
// and the 16 bytes of dynamic shared memory `removed[]` are not stated (see NOTES.md, blockers).
// `ret` (upstream `keep`) is allocated by the host with new_zeros (zero-filled) before the second
// launch; the kernel only stores `true`.
//
// lemma: shape boxes 65 4
// lemma: shape dev_mask 130
// lemma: shape ret 65
// lemma: launch nms_kernel_impl grid 4 block 64
// lemma: launch gather_keep_from_mask grid 1 block 2

int const threadsPerBlock = sizeof(unsigned long long) * 8;

constexpr __host__ __device__ inline int ceil_div(int n, int m) {
  return (n + m - 1) / m;
}

__device__ inline bool devIoU(
    float const* const a,
    float const* const b,
    const float threshold) {
  float left = max(a[0], b[0]), right = min(a[2], b[2]);
  float top = max(a[1], b[1]), bottom = min(a[3], b[3]);
  float width = max(right - left, (float)0), height = max(bottom - top, (float)0);
  using acc_T = float;
  acc_T interS = (acc_T)width * height;
  acc_T Sa = ((acc_T)a[2] - a[0]) * (a[3] - a[1]);
  acc_T Sb = ((acc_T)b[2] - b[0]) * (b[3] - b[1]);
  return (interS / (Sa + Sb - interS)) > threshold;
}

__global__ void nms_kernel_impl(
    const float* boxes,
    unsigned long long* dev_mask) {
  const int n_boxes = 65;
  const double iou_threshold = 0.5;
  const auto row_start = blockIdx.y;
  const auto col_start = blockIdx.x;

  if (row_start > col_start)
    return;

  const int row_size =
      min(n_boxes - row_start * threadsPerBlock, threadsPerBlock);
  const int col_size =
      min(n_boxes - col_start * threadsPerBlock, threadsPerBlock);

  __shared__ float block_boxes[threadsPerBlock * 4];
  if (threadIdx.x < col_size) {
    block_boxes[threadIdx.x * 4 + 0] =
        boxes[(threadsPerBlock * col_start + threadIdx.x) * 4 + 0];
    block_boxes[threadIdx.x * 4 + 1] =
        boxes[(threadsPerBlock * col_start + threadIdx.x) * 4 + 1];
    block_boxes[threadIdx.x * 4 + 2] =
        boxes[(threadsPerBlock * col_start + threadIdx.x) * 4 + 2];
    block_boxes[threadIdx.x * 4 + 3] =
        boxes[(threadsPerBlock * col_start + threadIdx.x) * 4 + 3];
  }
  __syncthreads();

  if (threadIdx.x < row_size) {
    const auto cur_box_idx = threadsPerBlock * row_start + threadIdx.x;
    const float* cur_box = boxes + cur_box_idx * 4;
    int i = 0;
    unsigned long long t = 0;
    int start = 0;
    if (row_start == col_start) {
      start = threadIdx.x + 1;
    }
    for (i = start; i < col_size; i++) {
      if (devIoU(cur_box, block_boxes + i * 4, iou_threshold)) {
        t |= 1ULL << i;
      }
    }
    const int col_blocks = ceil_div(n_boxes, threadsPerBlock);
    dev_mask[cur_box_idx * col_blocks + col_start] = t;
  }
}

__global__ static void gather_keep_from_mask(
    bool* ret,
    const unsigned long long* dev_mask) {
  const int n_boxes = 65;
  // Taken and adapted from mmcv
  // https://github.com/open-mmlab/mmcv/blob/03ce9208d18c0a63d7ffa087ea1c2f5661f2441a/mmcv/ops/csrc/common/cuda/nms_cuda_kernel.cuh#L76
  const int col_blocks = ceil_div(n_boxes, threadsPerBlock);
  const auto thread_id = threadIdx.x;

  // Mark the bboxes which have been removed.
  extern __shared__ unsigned long long removed[];

  // Initialize removed.
  for (int i = thread_id; i < col_blocks; i += blockDim.x) {
    removed[i] = 0;
  }
  __syncthreads();

  for (int nblock = 0; nblock < col_blocks; nblock++) {
    auto removed_val = removed[nblock];
    __syncthreads();
    const int i_offset = nblock * threadsPerBlock;
#pragma unroll
    for (int inblock = 0; inblock < threadsPerBlock; inblock++) {
      const int i = i_offset + inblock;
      if (i >= n_boxes)
        break;
      // Select a candidate, check if it should kept.
      if (!(removed_val & (1ULL << inblock))) {
        if (thread_id == 0) {
          ret[i] = true;
        }
        auto p = dev_mask + i * col_blocks;
        // Remove all bboxes which overlap the candidate.
        for (int j = thread_id; j < col_blocks; j += blockDim.x) {
          if (j >= nblock)
            removed[j] |= p[j];
        }
        __syncthreads();
        removed_val = removed[nblock];
      }
    }
  }
}
