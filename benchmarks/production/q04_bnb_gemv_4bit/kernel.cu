// bitsandbytes csrc/kernels.cu @ 003a9ca6fd6f5b350aac40bd456f3a68d5cbd083,
// lines 1442-1559 (#define num_values_4bit on line 1442, kgemm_4bit_inference_naive 1444-1559), as launched by
// gemm_4bit_inference_naive<float, 32> (csrc/ops.cu lines 521-537) from
// cgemm_4bit_inference_naive_fp32 (bitsandbytes::gemv_4bit, A.dtype = float32):
//   kgemm_4bit_inference_naive<T = float, THREADS = 128, BITS = 32>
//   <<<num_blocks = (m + 3) / 4, 128, 0, stream>>>     (CUDA path: BNB_HIP = 0, BNB_WARP_SIZE = 32,
//   BNB_BF16_AVAILABLE = (__CUDA_ARCH__ >= 800) taken true: sm_80+)
// Python-side arguments (bitsandbytes/backends/cuda/ops.py _gemv_4bit_impl) for
// A [1, 64] fp32, shapeB = (8, 64), blocksize 64:  m = 8, n = 1, k = 64, lda = 8, ldb = 32, ldc = 8.
// CUB is kept as a call (minimal declarations below). See NOTES.md for every change.
//
// lemma: shape A 1 64
// lemma: shape B 256 1
// lemma: shape absmax 8
// lemma: shape datatype 16
// lemma: shape ret 1 8
// lemma: launch kgemm_4bit_inference_naive grid 2 block 128

// --- minimal declarations for CUDA builtins and the external CUB library (not upstream code; blockers) ---
struct alignas(16) int4 { int x, y, z, w; }; // CUDA vector type
__device__ float __ldg(const float* ptr);                          // CUDA builtin
__device__ int __clz(int x);                                       // CUDA builtin
namespace cub {
template <typename T, int LOGICAL_WARP_THREADS = 32>
class WarpReduce {
 public:
  struct TempStorage {
    T storage[LOGICAL_WARP_THREADS];
  };
  __device__ WarpReduce(TempStorage& temp_storage);
  __device__ T Sum(T input);
};
}  // namespace cub
namespace bnb_cub = cub;                                           // csrc/compat_device.cuh line 28 (CUDA)
#define BNB_WARP_SIZE 32                                           // csrc/common.cuh (CUDA)
// --- end of declarations ---

#define num_values_4bit 32

__global__ void kgemm_4bit_inference_naive(
    float* __restrict__ const A, unsigned char* B, float* absmax, const float* datatype, float* ret
) {
    const int M = 8;
    const int N = 1;
    const int K = 64;
    const int lda = 8;
    const int ldb = 32;
    const int ldc = 8;
    const int blocksize = 64;

    // per threadblock:
    // load step-by-step in chunks of [warp_size,warps]: 1xwarp_size * [warp_size,warps] -> [1,warps]
    // THREADS/BNB_WARP_SIZE warps -> that many loads per iter
    // 1xwarp_size * warp_size x warps -> 1 x warps outputs per thread block
    typedef bnb_cub::WarpReduce<float> WarpReduce;
    __shared__ typename WarpReduce::TempStorage temp_storage[128 / BNB_WARP_SIZE];

    const int warp_idx = threadIdx.x / BNB_WARP_SIZE;
    const int warp_lane = threadIdx.x % BNB_WARP_SIZE;
    const int row_B = (128 / BNB_WARP_SIZE) * blockIdx.x + warp_idx;
    const int offset_B = ldb * row_B;
    const int num_values_8bit = num_values_4bit / 2;
    float local_C = 0.0f;

    unsigned char local_B_4bit[num_values_8bit];
    float local_B[num_values_4bit / 4];
    float local_A[num_values_4bit / 4];
    __shared__ float quant_map[16];
    float local_absmax = float(0.0f);

    if (threadIdx.x < 16)
        quant_map[threadIdx.x] = float(__ldg(&datatype[threadIdx.x]));
    // for(int i = threadIdx.x; i < 16; i++)
    // quant_map[i] = T(__ldg(&datatype[i]));
    __syncthreads();

    // A: [1, K]
    // B: [N, K]
    for (int inner_idx = warp_lane * num_values_4bit; inner_idx < K; inner_idx += BNB_WARP_SIZE * num_values_4bit) {
        const int inner_idx_halved = inner_idx / 2;

        // Since blocksize will always be a power-of-2, we avoid more expensive
        // division by the blocksize and instead use a shift operation.
        // This is equivalent to (i+threadId.x*NUM_PER_TH)/blocksize.
        const int absidx = ((2 * offset_B) + inner_idx) >> (31 - __clz(blocksize));

        local_absmax = __ldg(&(absmax[absidx]));

        if (row_B < M) {
            if ((inner_idx_halved + num_values_8bit) < (K / 2)) {
                // this is the most important for performance considerations
                reinterpret_cast<int4(&)[num_values_8bit]>(local_B_4bit)[0] =
                    reinterpret_cast<int4*>(B)[(offset_B + (inner_idx_halved)) / (num_values_8bit)];
            } else {
#pragma unroll
                for (int j = 0; j < (num_values_8bit); j++)
                    if ((inner_idx_halved) + j < (K / 2))
                        local_B_4bit[j] = B[offset_B + inner_idx_halved + j];
                    else
                        local_B_4bit[j] = 0b01110111;
            }
        } else {
#pragma unroll
            for (int j = 0; j < (num_values_8bit); j++)
                local_B_4bit[j] = 0b01110111;
        }

        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int k = 0; k < num_values_8bit / 4; k++) {
                local_B[k * 2] = quant_map[local_B_4bit[(i * num_values_8bit / 4) + k] >> 4] * local_absmax;
                local_B[k * 2 + 1] = quant_map[local_B_4bit[(i * num_values_8bit / 4) + k] & 0x0F] * local_absmax;
            }

            if (inner_idx + (num_values_4bit / 4) + (i * num_values_4bit / 4) < K) {
                // this is also relatively important for performance
                {
                    reinterpret_cast<int4(&)[num_values_4bit]>(local_A)[0] =
                        reinterpret_cast<int4*>(A)[inner_idx / (num_values_4bit / 8) + (2 * i) + 0];
                    reinterpret_cast<int4(&)[num_values_4bit]>(local_A)[1] =
                        reinterpret_cast<int4*>(A)[inner_idx / (num_values_4bit / 8) + (2 * i) + 1];
                }

            } else
#pragma unroll
                for (int k = 0; k < num_values_4bit / 4; k++)
                    if (inner_idx + (i * num_values_4bit / 4) + k < K)
                        local_A[k] = A[inner_idx + k + (i * num_values_4bit / 4)];
                    else
                        local_A[k] = float(0.0f);

// accumulate in float; small performance hit for Ampere, but lower error for outputs
#pragma unroll
            for (int k = 0; k < num_values_4bit / 4; k++) {
                local_C += (float)(local_A[k] * local_B[k]);
            }
        }
    }

    local_C = WarpReduce(temp_storage[warp_idx]).Sum(local_C);

    if (row_B < M && warp_lane == 0)
        ret[row_B] = float(local_C);
}
