// causal-conv1d csrc/causal_conv1d_fwd.cu @ cd81f0413cad2fc1e6f17e785ac39f59aae690cd, lines 46-137
// (causal_conv1d_fwd_kernel<Ktraits>), as launched by causal_conv1d_fwd_launch (lines 139-159)
// through causal_conv1d_fwd_cuda (lines 161-170), instantiated for
//   Ktraits = Causal_conv1d_fwd_kernel_traits<kNThreads = 128, kWidth = 4, kIsVecLoad = true,
//                                             input_t = float, weight_t = float>
//   (kNElts = 4, vec_t = BytesToType<16>::Type = uint4, kSmemIOSize = 0, kSmemSize = 2048)
// The ConvParamsBase struct argument (csrc/causal_conv1d.h) is flattened: its pointer fields are
// kernel parameters, its scalar fields const locals with the values the host sets at these shapes.
// CUB BlockLoad / BlockStore stay calls (minimal declarations below). See NOTES.md.
//
// Upstream launch: grid dim3(batch = 2, dim = 2), block 128, dynamic shared memory 2048 bytes.
// The launch grammar has a 1-D grid and no dynamic shared memory size, so the line below states
// the x extent (2) only; the y extent (2) and the 2048 bytes are given here (blocker, NOTES.md).
//
// lemma: shape x_ptr 2 2 516
// lemma: shape weight_ptr 2 4
// lemma: shape bias_ptr 2
// lemma: shape ret 2 2 516
// lemma: launch causal_conv1d_fwd_kernel grid 2 block 128

#include <cstdint>

// --- minimal declarations for the external CUB library (not upstream code; blocker) ---
namespace cub {
enum BlockLoadAlgorithm { BLOCK_LOAD_DIRECT, BLOCK_LOAD_WARP_TRANSPOSE };
enum BlockStoreAlgorithm { BLOCK_STORE_DIRECT, BLOCK_STORE_WARP_TRANSPOSE };
template <typename T, int BLOCK_DIM_X, int ITEMS_PER_THREAD, BlockLoadAlgorithm ALGORITHM>
class BlockLoad {
 public:
  struct TempStorage {
    T storage[BLOCK_DIM_X * ITEMS_PER_THREAD];
  };
  __device__ BlockLoad(TempStorage& temp_storage);
  template <typename InputIteratorT>
  __device__ void Load(InputIteratorT block_itr, T (&items)[ITEMS_PER_THREAD], int valid_items);
};
template <typename T, int BLOCK_DIM_X, int ITEMS_PER_THREAD, BlockStoreAlgorithm ALGORITHM>
class BlockStore {
 public:
  struct TempStorage {
    T storage[BLOCK_DIM_X * ITEMS_PER_THREAD];
  };
  __device__ BlockStore(TempStorage& temp_storage);
  template <typename OutputIteratorT>
  __device__ void Store(OutputIteratorT block_itr, T (&items)[ITEMS_PER_THREAD], int valid_items);
};
}  // namespace cub

// --- csrc/causal_conv1d_fwd.cu lines 46-137: causal_conv1d_fwd_kernel<Ktraits>
__global__ __launch_bounds__(128)
void causal_conv1d_fwd_kernel(void *__restrict__ x_ptr, void *__restrict__ weight_ptr,
                              void *__restrict__ bias_ptr, void *__restrict__ ret) {
    const int seqlen = 516;
    const bool silu_activation = true;
    const uint32_t x_batch_stride = 1032;
    const uint32_t x_c_stride = 516;
    const uint32_t weight_c_stride = 4;
    const uint32_t weight_width_stride = 1;
    const uint32_t out_batch_stride = 1032;
    const uint32_t out_c_stride = 516;
    constexpr int kWidth = 4;
    constexpr int kNThreads = 128;
    constexpr int kNElts = 4;
    static constexpr bool kIsVecLoad = true;
    using input_t = float;
    using vec_t = uint4;
    using weight_t = float;

    // Shared memory.
    extern __shared__ char smem_[];
    auto& smem_load = reinterpret_cast<typename cub::BlockLoad<float, 128, 4, cub::BLOCK_LOAD_WARP_TRANSPOSE>::TempStorage&>(smem_);
    auto& smem_load_vec = reinterpret_cast<typename cub::BlockLoad<uint4, 128, 1, cub::BLOCK_LOAD_DIRECT>::TempStorage&>(smem_);
    auto& smem_store = reinterpret_cast<typename cub::BlockStore<float, 128, 4, cub::BLOCK_STORE_WARP_TRANSPOSE>::TempStorage&>(smem_);
    auto& smem_store_vec = reinterpret_cast<typename cub::BlockStore<uint4, 128, 1, cub::BLOCK_STORE_DIRECT>::TempStorage&>(smem_);
    vec_t *smem_exchange = reinterpret_cast<vec_t *>(smem_ + 0);

    const int tidx = threadIdx.x;
    const int batch_id = blockIdx.x;
    const int channel_id = blockIdx.y;
    input_t *x = reinterpret_cast<input_t *>(x_ptr) + batch_id * x_batch_stride
        + channel_id * x_c_stride;
    weight_t *weight = reinterpret_cast<weight_t *>(weight_ptr) + channel_id * weight_c_stride;
    input_t *out = reinterpret_cast<input_t *>(ret) + batch_id * out_batch_stride
        + channel_id * out_c_stride;
    float bias_val = bias_ptr == nullptr ? 0.f : float(reinterpret_cast<weight_t *>(bias_ptr)[channel_id]);

    // Thread 0 will load the last elements of the previous chunk, so we initialize those to 0.
    if (tidx == 0) {
        input_t zeros[kNElts] = {0};
        smem_exchange[kNThreads - 1] = reinterpret_cast<vec_t *>(zeros)[0];
    }

    float weight_vals[kWidth];
    #pragma unroll
    for (int i = 0; i < kWidth; ++i) { weight_vals[i] = float(weight[i * weight_width_stride]); }

    constexpr int kChunkSize = kNThreads * kNElts;
    const int n_chunks = (seqlen + kChunkSize - 1) / kChunkSize;
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        input_t x_vals_load[2 * kNElts] = {0};
        typename cub::BlockLoad<uint4, 128, 1, cub::BLOCK_LOAD_DIRECT>(smem_load_vec).Load(reinterpret_cast<vec_t*>(x), *reinterpret_cast<vec_t (*)[1]>(&x_vals_load[kNElts]), (seqlen - chunk * kChunkSize) / kNElts);
        x += kChunkSize;
        __syncthreads();
        // Thread kNThreads - 1 don't write yet, so that thread 0 can read
        // the last elements of the previous chunk.
        if (tidx < kNThreads - 1) { smem_exchange[tidx] = reinterpret_cast<vec_t *>(x_vals_load)[1]; }
        __syncthreads();
        reinterpret_cast<vec_t *>(x_vals_load)[0] = smem_exchange[tidx > 0 ? tidx - 1 : kNThreads - 1];
        __syncthreads();
        // Now thread kNThreads - 1 can write the last elements of the current chunk.
        if (tidx == kNThreads - 1) { smem_exchange[tidx] = reinterpret_cast<vec_t *>(x_vals_load)[1]; }

        float x_vals[2 * kNElts];
        #pragma unroll
        for (int i = 0; i < 2 * kNElts; ++i) { x_vals[i] = float(x_vals_load[i]); }

        float out_vals[kNElts];
        #pragma unroll
        for (int i = 0; i < kNElts; ++i) {
            out_vals[i] = bias_val;
            #pragma unroll
            for (int w = 0; w < kWidth; ++w) {
                out_vals[i] += weight_vals[w] * x_vals[kNElts + i - (kWidth - w - 1)];
            }
        }

        if (silu_activation) {
            #pragma unroll
            for (int i = 0; i < kNElts; ++i) {
                out_vals[i] = out_vals[i] / (1 + expf(-out_vals[i]));
            }
        }

        input_t out_vals_store[kNElts];
        #pragma unroll
        for (int i = 0; i < kNElts; ++i) { out_vals_store[i] = out_vals[i]; }
        typename cub::BlockStore<uint4, 128, 1, cub::BLOCK_STORE_DIRECT>(smem_store_vec).Store(reinterpret_cast<vec_t*>(out), reinterpret_cast<vec_t (&)[1]>(out_vals_store), (seqlen - chunk * kChunkSize) / kNElts);
        out += kChunkSize;
    }
}
