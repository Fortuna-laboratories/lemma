// state-spaces/mamba @ e9594ce1c732d97440f0332fdc43170a2294dbfa
//   csrc/selective_scan/selective_scan_fwd_kernel.cuh lines 24-70 (Selective_Scan_fwd_kernel_traits) and
//   72-308 (selective_scan_fwd_kernel), as launched by selective_scan_fwd_launch (lines 310-348) from
//   selective_scan_fwd_cuda (lines 350-376, the CUDA branch: seqlen <= 128 -> <kNThreads 32, kNItems 4>),
//   instantiated for
//     input_t = float, weight_t = float (selective_scan_fwd_fp32.cu: selective_scan_fwd_cuda<float, float>),
//     kNThreads = 32, kNItems = 4, kNRows = 1, kIsEvenLen = true (128 % (32 * 4) == 0),
//     kIsVariableB = true, kIsVariableC = true, kHasZ = true
//   (selective_scan_fn(u, delta, A, B, C, D, z, delta_bias, delta_softplus=True) with B, C of shape
//   [batch, 1, dstate, seqlen], the Mamba-1 call).
// Helpers from csrc/selective_scan/selective_scan_common.h and the params struct from
// csrc/selective_scan/selective_scan.h at the same commit. CUB is kept as calls (minimal declarations
// below). See NOTES.md for every change.
//
// Buffers (spec names): u_ptr, delta_ptr, z_ptr [batch 2, dim 2, seqlen 128]; A_ptr [dim 2, dstate 2];
// B_ptr, C_ptr [batch 2, n_groups 1, dstate 2, seqlen 128]; D_ptr, delta_bias_ptr [dim 2];
// ret0 = out [2, 2, 128]; ret1 = x [2, 2, n_chunks 1, dstate 2, 2] (float2 running prefixes (.x, .y),
// i.e. upstream's [2, 2, 1, 2 * dstate 4] floats); ret2 = out_z [2, 2, 128] (upstream result order out, x, out_z).
//
// lemma: shape u_ptr 2 2 128
// lemma: shape delta_ptr 2 2 128
// lemma: shape A_ptr 2 2
// lemma: shape B_ptr 2 1 2 128
// lemma: shape C_ptr 2 1 2 128
// lemma: shape D_ptr 2
// lemma: shape z_ptr 2 2 128
// lemma: shape delta_bias_ptr 2
// lemma: shape ret0 2 2 128
// lemma: shape ret1 2 2 1 2 2
// lemma: shape ret2 2 2 128
//
// Upstream launch: grid dim3(params.batch, params.dim / kNRows) = dim3(2, 2), block kNThreads = 32,
// dynamic shared memory kSmemSize = Ktraits::kSmemSize + kNRows * MAX_DSTATE * sizeof(float2)
// = (kSmemIOSize + sizeof(BlockScanT::TempStorage)) + 2048 bytes (3096 with the CUB sizes declared
// below; see NOTES.md). The launch line is 1-D: grid 4 stands for dim3(2, 2).
// lemma: launch selective_scan_fwd_kernel grid 4 block 32

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <initializer_list>

// --- minimal declarations of what the CUDA toolkit headers provide (not upstream code; nvcc includes
// --- cuda_runtime.h implicitly, math.h gives M_LOG2E). Blocker: not in Lemma prelude.
struct alignas(8) float2 { float x, y; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
__device__ float2 make_float2(float x, float y);
__device__ float exp2f(float);
__device__ float log1pf(float);
#define M_LOG2E 1.44269504088896340736

// --- minimal declarations for the external CUB library (not upstream code; blocker) ---
namespace cub {
enum BlockLoadAlgorithm { BLOCK_LOAD_DIRECT, BLOCK_LOAD_STRIPED, BLOCK_LOAD_VECTORIZE, BLOCK_LOAD_TRANSPOSE,
                          BLOCK_LOAD_WARP_TRANSPOSE, BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED };
enum BlockStoreAlgorithm { BLOCK_STORE_DIRECT, BLOCK_STORE_STRIPED, BLOCK_STORE_VECTORIZE, BLOCK_STORE_TRANSPOSE,
                           BLOCK_STORE_WARP_TRANSPOSE, BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED };
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };
template <typename T, int BLOCK_DIM_X, int ITEMS_PER_THREAD, BlockLoadAlgorithm ALGORITHM>
class BlockLoad {
 public:
  struct TempStorage {
    unsigned char storage[ALGORITHM == BLOCK_LOAD_DIRECT ? 1 : sizeof(T) * BLOCK_DIM_X * ITEMS_PER_THREAD];
  };
  __device__ BlockLoad(TempStorage& temp_storage);
  template <typename InputIteratorT>
  __device__ void Load(InputIteratorT block_itr, T (&items)[ITEMS_PER_THREAD]);
};
template <typename T, int BLOCK_DIM_X, int ITEMS_PER_THREAD, BlockStoreAlgorithm ALGORITHM>
class BlockStore {
 public:
  struct TempStorage {
    unsigned char storage[ALGORITHM == BLOCK_STORE_DIRECT ? 1 : sizeof(T) * BLOCK_DIM_X * ITEMS_PER_THREAD];
  };
  __device__ BlockStore(TempStorage& temp_storage);
  template <typename OutputIteratorT>
  __device__ void Store(OutputIteratorT block_itr, T (&items)[ITEMS_PER_THREAD]);
};
template <typename T, int BLOCK_DIM_X, BlockScanAlgorithm ALGORITHM>
class BlockScan {
 public:
  struct TempStorage {
    T warp_aggregates[BLOCK_DIM_X / 32];
    unsigned char warp_scan[BLOCK_DIM_X / 32];
    T block_prefix;
  };
  __device__ BlockScan(TempStorage& temp_storage);
  template <int ITEMS_PER_THREAD, typename ScanOp, typename BlockPrefixCallbackOp>
  __device__ void InclusiveScan(T (&input)[ITEMS_PER_THREAD], T (&output)[ITEMS_PER_THREAD], ScanOp scan_op,
                                BlockPrefixCallbackOp& block_prefix_callback_op);
};
}  // namespace cub

// --- csrc/selective_scan/selective_scan.h lines 7-50 (SSMParamsBase)
struct SSMParamsBase {
    using index_t = uint64_t;

    int batch, dim, seqlen, dstate, n_groups, n_chunks;
    int dim_ngroups_ratio;
    bool is_variable_B;
    bool is_variable_C;

    bool delta_softplus;

    index_t A_d_stride;
    index_t A_dstate_stride;
    index_t B_batch_stride;
    index_t B_d_stride;
    index_t B_dstate_stride;
    index_t B_group_stride;
    index_t C_batch_stride;
    index_t C_d_stride;
    index_t C_dstate_stride;
    index_t C_group_stride;
    index_t u_batch_stride;
    index_t u_d_stride;
    index_t delta_batch_stride;
    index_t delta_d_stride;
    index_t z_batch_stride;
    index_t z_d_stride;
    index_t out_batch_stride;
    index_t out_d_stride;
    index_t out_z_batch_stride;
    index_t out_z_d_stride;

    // Common data pointers.
    void *__restrict__ A_ptr;
    void *__restrict__ B_ptr;
    void *__restrict__ C_ptr;
    void *__restrict__ D_ptr;
    void *__restrict__ u_ptr;
    void *__restrict__ delta_ptr;
    void *__restrict__ delta_bias_ptr;
    void *__restrict__ out_ptr;
    void *__restrict__ x_ptr;
    void *__restrict__ z_ptr;
    void *__restrict__ out_z_ptr;
};

// --- csrc/selective_scan/selective_scan_common.h lines 18-26 (CUDA branch, not USE_ROCM)
    constexpr size_t custom_max(std::initializer_list<size_t> ilist) 
    {
        return std::max(ilist);
    }

    constexpr int constexpr_min(int a, int b) {
        return std::min(a, b);
    }

#define MAX_DSTATE 256

// --- selective_scan_common.h lines 88-94: Converter<scalar_t, N>, for <float, 4>
template<typename scalar_t, int N> struct Converter;

template<>
struct Converter<float, 4>{
    static inline __device__ void to_float(const float (&src)[4], float (&dst)[4]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { dst[i] = src[i]; }
    }
};

// --- selective_scan_common.h lines 138-145: SSMScanOp<float>
template<typename scalar_t> struct SSMScanOp;

template<>
struct SSMScanOp<float> {
    __device__ __forceinline__ float2 operator()(const float2 &ab0, const float2 &ab1) const {
        return make_float2(ab1.x * ab0.x, ab1.x * ab0.y + ab1.y);
    }
};

// --- selective_scan_common.h lines 160-174: SSMScanPrefixCallbackOp<scalar_t>, for float
// A stateful callback functor that maintains a running prefix to be applied
// during consecutive scan operations.
template <typename scalar_t> struct SSMScanPrefixCallbackOp;

template <> struct SSMScanPrefixCallbackOp<float> {
    using scan_t = float2;
    scan_t running_prefix;
    // Constructor
    __device__ SSMScanPrefixCallbackOp(scan_t running_prefix_) : running_prefix(running_prefix_) {}
    // Callback operator to be entered by the first warp of threads in the block.
    // Thread-0 is responsible for returning a value for seeding the block-wide scan.
    __device__ scan_t operator()(scan_t block_aggregate) {
        scan_t old_prefix = running_prefix;
        running_prefix = SSMScanOp<float>()(running_prefix, block_aggregate);
        return old_prefix;
    }
};

// --- selective_scan_fwd_kernel.cuh lines 24-70: Selective_Scan_fwd_kernel_traits<32, 4, 1, true, true,
// --- true, true, float, float>
struct Ktraits {
    static_assert(4 % 4 == 0);
    using input_t = float;
    using weight_t = float;
    static constexpr int kNThreads = 32;
    // Setting MinBlocksPerMP to be 3 (instead of 2) for 128 threads improves occupancy.
    static constexpr int kMinBlocks = kNThreads < 128 ? 5 : 3;
    static constexpr int kNItems = 4;
    static constexpr int kNRows = 1;
    static constexpr int kNBytes = sizeof(input_t);
    static_assert(kNBytes == 2 || kNBytes == 4);
    static constexpr int kNElts = kNBytes == 4 ? 4 : constexpr_min(8, kNItems);
    static_assert(kNItems % kNElts == 0);
    static constexpr int kNLoads = kNItems / kNElts;
    static constexpr bool kIsComplex = false;
    static constexpr bool kIsEvenLen = true;
    static constexpr bool kIsVariableB = true;
    static constexpr bool kIsVariableC = true;
    static constexpr bool kHasZ = true;

    static constexpr bool kDirectIO = kIsEvenLen && kNLoads == 1;

    using vec_t = uint4;
    using scan_t = float2;
    using BlockLoadT = cub::BlockLoad<input_t, kNThreads, kNItems, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    using BlockLoadVecT = cub::BlockLoad<vec_t, kNThreads, kNLoads,
        !kDirectIO ? cub::BLOCK_LOAD_WARP_TRANSPOSE : cub::BLOCK_LOAD_DIRECT>;
    using BlockLoadWeightT = cub::BlockLoad<input_t, kNThreads, !kIsComplex ? kNItems : kNItems * 2, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
    using BlockLoadWeightVecT = cub::BlockLoad<vec_t, kNThreads, !kIsComplex ? kNLoads : kNLoads * 2,
        !kDirectIO ? cub::BLOCK_LOAD_WARP_TRANSPOSE  : cub::BLOCK_LOAD_DIRECT>;
    using BlockStoreT = cub::BlockStore<input_t, kNThreads, kNItems, cub::BLOCK_STORE_WARP_TRANSPOSE>;
    using BlockStoreVecT = cub::BlockStore<vec_t, kNThreads, kNLoads,
        !kDirectIO ? cub::BLOCK_STORE_WARP_TRANSPOSE : cub::BLOCK_STORE_DIRECT>;
    // using BlockScanT = cub::BlockScan<scan_t, kNThreads, cub::BLOCK_SCAN_RAKING_MEMOIZE>;
    // using BlockScanT = cub::BlockScan<scan_t, kNThreads, cub::BLOCK_SCAN_RAKING>;
    using BlockScanT = cub::BlockScan<scan_t, kNThreads, cub::BLOCK_SCAN_WARP_SCANS>;
    static constexpr int kSmemIOSize = custom_max({sizeof(typename BlockLoadT::TempStorage),
                                                 sizeof(typename BlockLoadVecT::TempStorage),
                                                 (int(kIsVariableB) + int(kIsVariableC)) * sizeof(typename BlockLoadWeightT::TempStorage),
                                                 (int(kIsVariableB) + int(kIsVariableC)) * sizeof(typename BlockLoadWeightVecT::TempStorage),
                                                 sizeof(typename BlockStoreT::TempStorage),
                                                 sizeof(typename BlockStoreVecT::TempStorage)});
    static constexpr int kSmemSize = kSmemIOSize + sizeof(typename BlockScanT::TempStorage);
};

// --- selective_scan_common.h lines 178-197: load_input<Ktraits> (kIsEvenLen branch, not USE_ROCM)
inline __device__ void load_input(typename Ktraits::input_t *u,
                                  typename Ktraits::input_t (&u_vals)[Ktraits::kNItems],
                                  typename Ktraits::BlockLoadT::TempStorage &smem_load,
                                  int seqlen) {
        auto& smem_load_vec = reinterpret_cast<typename Ktraits::BlockLoadVecT::TempStorage&>(smem_load);
        using vec_t = typename Ktraits::vec_t;
        typename Ktraits::BlockLoadVecT(smem_load_vec).Load(
            reinterpret_cast<vec_t*>(u),
            reinterpret_cast<vec_t(&)[Ktraits::kNLoads]>(u_vals)
       );
}

// --- selective_scan_common.h lines 199-235: load_weight<Ktraits> (!kIsComplex, kIsEvenLen branches)
inline __device__ void load_weight(typename Ktraits::input_t *Bvar,
                                   typename Ktraits::weight_t (&B_vals)[Ktraits::kNItems],
                                   typename Ktraits::BlockLoadWeightT::TempStorage &smem_load_weight,
                                   int seqlen) {
    constexpr int kNItems = Ktraits::kNItems;
        typename Ktraits::input_t B_vals_load[kNItems];
            auto& smem_load_weight_vec = reinterpret_cast<typename Ktraits::BlockLoadWeightVecT::TempStorage&>(smem_load_weight);
            using vec_t = typename Ktraits::vec_t;
            typename Ktraits::BlockLoadWeightVecT(smem_load_weight_vec).Load(
                reinterpret_cast<vec_t*>(Bvar),
                reinterpret_cast<vec_t(&)[Ktraits::kNLoads]>(B_vals_load)
          );
        // #pragma unroll
        // for (int i = 0; i < kNItems; ++i) { B_vals[i] = B_vals_load[i]; }
        Converter<typename Ktraits::input_t, kNItems>::to_float(B_vals_load, B_vals);
}

// --- selective_scan_common.h lines 237-255: store_output<Ktraits> (kIsEvenLen branch)
inline __device__ void store_output(typename Ktraits::input_t *out,
                                    const float (&out_vals)[Ktraits::kNItems],
                                    typename Ktraits::BlockStoreT::TempStorage &smem_store,
                                    int seqlen) {
    typename Ktraits::input_t write_vals[Ktraits::kNItems];
    #pragma unroll
    for (int i = 0; i < Ktraits::kNItems; ++i) { write_vals[i] = out_vals[i]; }
        auto& smem_store_vec = reinterpret_cast<typename Ktraits::BlockStoreVecT::TempStorage&>(smem_store);
        using vec_t = typename Ktraits::vec_t;
        typename Ktraits::BlockStoreVecT(smem_store_vec).Store(
            reinterpret_cast<vec_t*>(out),
            reinterpret_cast<vec_t(&)[Ktraits::kNLoads]>(write_vals)
       );
}

// --- selective_scan_fwd_kernel.cuh lines 72-308: selective_scan_fwd_kernel<Ktraits>
__global__ __launch_bounds__(Ktraits::kNThreads, Ktraits::kMinBlocks)
void selective_scan_fwd_kernel(const float* u_ptr, const float* delta_ptr, const float* A_ptr,
                               const float* B_ptr, const float* C_ptr, const float* D_ptr,
                               const float* z_ptr, const float* delta_bias_ptr,
                               float* ret0, float* ret1, float* ret2) {
    // The kernel argument SSMParamsBase params, as set_ssm_params_fwd (selective_scan.cpp) fills it for
    // these shapes (memset to 0 first; the fields not set below stay 0).
    SSMParamsBase params = {};
    params.batch = 2;
    params.dim = 2;
    params.seqlen = 128;
    params.dstate = 2;
    params.n_groups = 1;
    params.n_chunks = 1;
    params.dim_ngroups_ratio = 2;
    params.delta_softplus = true;
    params.is_variable_B = true;
    params.is_variable_C = true;
    params.u_ptr = const_cast<float *>(u_ptr);
    params.delta_ptr = const_cast<float *>(delta_ptr);
    params.A_ptr = const_cast<float *>(A_ptr);
    params.B_ptr = const_cast<float *>(B_ptr);
    params.C_ptr = const_cast<float *>(C_ptr);
    params.D_ptr = const_cast<float *>(D_ptr);
    params.delta_bias_ptr = const_cast<float *>(delta_bias_ptr);
    params.out_ptr = ret0;
    params.x_ptr = ret1;
    params.z_ptr = const_cast<float *>(z_ptr);
    params.out_z_ptr = ret2;
    params.A_d_stride = 2;
    params.A_dstate_stride = 1;
    params.B_batch_stride = 256;
    params.B_group_stride = 256;
    params.B_dstate_stride = 128;
    params.C_batch_stride = 256;
    params.C_group_stride = 256;
    params.C_dstate_stride = 128;
    params.u_batch_stride = 256;
    params.u_d_stride = 128;
    params.delta_batch_stride = 256;
    params.delta_d_stride = 128;
    params.z_batch_stride = 256;
    params.z_d_stride = 128;
    params.out_z_batch_stride = 256;
    params.out_z_d_stride = 128;
    params.out_batch_stride = 256;
    params.out_d_stride = 128;

    constexpr bool kIsComplex = Ktraits::kIsComplex;
    constexpr bool kIsVariableB = Ktraits::kIsVariableB;
    constexpr bool kIsVariableC = Ktraits::kIsVariableC;
    constexpr bool kHasZ = Ktraits::kHasZ;
    constexpr int kNThreads = Ktraits::kNThreads;
    constexpr int kNItems = Ktraits::kNItems;
    constexpr int kNRows = Ktraits::kNRows;
    constexpr bool kDirectIO = Ktraits::kDirectIO;
    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;
    using scan_t = typename Ktraits::scan_t;

    // Shared memory.
    extern __shared__ char smem_[];
    // cast to lvalue reference of expected type
    // char *smem_loadstorescan = smem_ + 2 * MAX_DSTATE * sizeof(weight_t);
    // auto& smem_load = reinterpret_cast<typename BlockLoadT::TempStorage&>(smem_ + 2 * MAX_DSTATE * sizeof(weight_t));
    // auto& smem_load = reinterpret_cast<typename BlockLoadT::TempStorage&>(smem_loadstorescan);
    auto& smem_load = reinterpret_cast<typename Ktraits::BlockLoadT::TempStorage&>(smem_);
    auto& smem_load_weight = reinterpret_cast<typename Ktraits::BlockLoadWeightT::TempStorage&>(smem_);
    auto& smem_load_weight1 = *reinterpret_cast<typename Ktraits::BlockLoadWeightT::TempStorage*>(smem_ + sizeof(typename Ktraits::BlockLoadWeightT::TempStorage));
    auto& smem_store = reinterpret_cast<typename Ktraits::BlockStoreT::TempStorage&>(smem_);
    auto& smem_scan = *reinterpret_cast<typename Ktraits::BlockScanT::TempStorage*>(smem_ + Ktraits::kSmemIOSize);
    // weight_t *smem_a = reinterpret_cast<weight_t *>(smem_ + smem_loadstorescan_size);
    // weight_t *smem_bc = reinterpret_cast<weight_t *>(smem_a + MAX_DSTATE);
    scan_t *smem_running_prefix = reinterpret_cast<scan_t *>(smem_ + Ktraits::kSmemSize);

    const int batch_id = blockIdx.x;
    const int dim_id = blockIdx.y;
    const int group_id = dim_id / (params.dim_ngroups_ratio);
    input_t *u = reinterpret_cast<input_t *>(params.u_ptr) + batch_id * params.u_batch_stride
        + dim_id * kNRows * params.u_d_stride;
    input_t *delta = reinterpret_cast<input_t *>(params.delta_ptr) + batch_id * params.delta_batch_stride
        + dim_id * kNRows * params.delta_d_stride;
    weight_t *A = reinterpret_cast<weight_t *>(params.A_ptr) + dim_id * kNRows * params.A_d_stride;
    weight_t *B = reinterpret_cast<weight_t *>(params.B_ptr) + dim_id * kNRows * params.B_d_stride;
    input_t *Bvar = reinterpret_cast<input_t *>(params.B_ptr) + batch_id * params.B_batch_stride + group_id * params.B_group_stride;
    weight_t *C = reinterpret_cast<weight_t *>(params.C_ptr) + dim_id * kNRows * params.C_d_stride;
    input_t *Cvar = reinterpret_cast<input_t *>(params.C_ptr) + batch_id * params.C_batch_stride + group_id * params.C_group_stride;
    scan_t *x = reinterpret_cast<scan_t *>(params.x_ptr) + (batch_id * params.dim + dim_id * kNRows) * params.n_chunks * params.dstate;

    float D_val[kNRows] = {0};
    if (params.D_ptr != nullptr) {
        #pragma unroll
        for (int r = 0; r < kNRows; ++r) {
            D_val[r] = reinterpret_cast<float *>(params.D_ptr)[dim_id * kNRows + r];
        }
    }
    float delta_bias[kNRows] = {0};
    if (params.delta_bias_ptr != nullptr) {
        #pragma unroll
        for (int r = 0; r < kNRows; ++r) {
            delta_bias[r] = reinterpret_cast<float *>(params.delta_bias_ptr)[dim_id * kNRows + r];
        }
    }

    // for (int state_idx = threadIdx.x; state_idx < params.dstate; state_idx += blockDim.x) {
    //     smem_a[state_idx] = A[state_idx * params.A_dstate_stride];
    //     smem_bc[state_idx] = B[state_idx * params.B_dstate_stride] * C[state_idx * params.C_dstate_stride];
    // }

    constexpr int kChunkSize = kNThreads * kNItems;
    for (int chunk = 0; chunk < params.n_chunks; ++chunk) {
        input_t u_vals[kNRows][kNItems], delta_vals_load[kNRows][kNItems];
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < kNRows; ++r) {
            load_input(u + r * params.u_d_stride, u_vals[r], smem_load, params.seqlen - chunk * kChunkSize);
            load_input(delta + r * params.delta_d_stride, delta_vals_load[r], smem_load, params.seqlen - chunk * kChunkSize);
        }
        u += kChunkSize;
        delta += kChunkSize;
    
        float delta_vals[kNRows][kNItems], delta_u_vals[kNRows][kNItems], out_vals[kNRows][kNItems];
        #pragma unroll
        for (int r = 0; r < kNRows; ++r) {
            #pragma unroll
            for (int i = 0; i < kNItems; ++i) {
                float u_val = float(u_vals[r][i]);
                delta_vals[r][i] = float(delta_vals_load[r][i]) + delta_bias[r];
                if (params.delta_softplus) {
                    delta_vals[r][i] = delta_vals[r][i] <= 20.f ? log1pf(expf(delta_vals[r][i])) : delta_vals[r][i];
                }
                delta_u_vals[r][i] = delta_vals[r][i] * u_val;
                out_vals[r][i] = D_val[r] * u_val;
            }
        }

        __syncthreads();
        for (int state_idx = 0; state_idx < params.dstate; ++state_idx) {
            weight_t A_val[kNRows];
            #pragma unroll
            for (int r = 0; r < kNRows; ++r) {
                A_val[r] = A[state_idx * params.A_dstate_stride + r * params.A_d_stride];
                // Multiply the real part of A with LOG2E so we can use exp2f instead of expf.
                constexpr float kLog2e = M_LOG2E;
                    A_val[r] *= kLog2e;
            }
            // This variable holds B * C if both B and C are constant across seqlen. If only B varies
            // across seqlen, this holds C. If only C varies across seqlen, this holds B.
            // If both B and C vary, this is unused.
            weight_t BC_val[kNRows];
            weight_t B_vals[kNItems], C_vals[kNItems];
                load_weight(Bvar + state_idx * params.B_dstate_stride, B_vals,
                    smem_load_weight, (params.seqlen - chunk * kChunkSize) * (!kIsComplex ? 1 : 2));
                auto &smem_load_weight_C = !kIsVariableB ? smem_load_weight : smem_load_weight1;
                load_weight(Cvar + state_idx * params.C_dstate_stride, C_vals,
                    smem_load_weight_C, (params.seqlen - chunk * kChunkSize) * (!kIsComplex ? 1 : 2));

            #pragma unroll
            for (int r = 0; r < kNRows; ++r) {
                if (r > 0) { __syncthreads(); }  // Scan could be using the same smem
                scan_t thread_data[kNItems];
                #pragma unroll
                for (int i = 0; i < kNItems; ++i) {
                        thread_data[i] = make_float2(exp2f(delta_vals[r][i] * A_val[r]),
                                                     !kIsVariableB ? delta_u_vals[r][i] : B_vals[i] * delta_u_vals[r][i]);
                }
                // Initialize running total
                scan_t running_prefix;
                    // If we use WARP_SCAN then all lane 0 of all warps (not just thread 0) needs to read
                    running_prefix = chunk > 0 && threadIdx.x % 32 == 0 ? smem_running_prefix[state_idx + r * MAX_DSTATE] : make_float2(1.f, 0.f);
                    // running_prefix = chunk > 0 && threadIdx.x == 0 ? smem_running_prefix[state_idx] : make_float2(1.f, 0.f);
                SSMScanPrefixCallbackOp<weight_t> prefix_op(running_prefix);
                typename Ktraits::BlockScanT(smem_scan).InclusiveScan(
                    thread_data, thread_data, SSMScanOp<weight_t>(), prefix_op
                );
                // There's a syncthreads in the scan op, so we don't need to sync here.
                // Unless there's only 1 warp, but then it's the same thread (0) reading and writing.
                if (threadIdx.x == 0) {
                    smem_running_prefix[state_idx + r * MAX_DSTATE] = prefix_op.running_prefix;
                    x[(r * params.n_chunks + chunk) * params.dstate + state_idx] = prefix_op.running_prefix;
                }
                #pragma unroll
                for (int i = 0; i < kNItems; ++i) {
                    const weight_t C_val = !kIsVariableC
                        ? BC_val[r]
                        : (!kIsVariableB ? BC_val[r] * C_vals[i] : C_vals[i]);
                        out_vals[r][i] += thread_data[i].y * C_val;
                }
            }
        }
        
        input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + batch_id * params.out_batch_stride
            + dim_id * kNRows * params.out_d_stride + chunk * kChunkSize;
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < kNRows; ++r) {
            store_output(out + r * params.out_d_stride, out_vals[r], smem_store, params.seqlen - chunk * kChunkSize);
        }

        {
            input_t *z = reinterpret_cast<input_t *>(params.z_ptr) + batch_id * params.z_batch_stride
                + dim_id * kNRows * params.z_d_stride + chunk * kChunkSize;
            input_t *out_z = reinterpret_cast<input_t *>(params.out_z_ptr) + batch_id * params.out_z_batch_stride
                + dim_id * kNRows * params.out_z_d_stride + chunk * kChunkSize;
            #pragma unroll
            for (int r = 0; r < kNRows; ++r) {
                input_t z_vals[kNItems];
                __syncthreads();
                load_input(z + r * params.z_d_stride, z_vals, smem_load, params.seqlen - chunk * kChunkSize);
                #pragma unroll
                for (int i = 0; i < kNItems; ++i) {
                    float z_val = z_vals[i];
                    out_vals[r][i] *= z_val / (1 + expf(-z_val));
                }
                __syncthreads();
                store_output(out_z + r * params.out_z_d_stride, out_vals[r], smem_store, params.seqlen - chunk * kChunkSize);
            }
        }

        Bvar += kChunkSize * (!kIsComplex ? 1 : 2);
        Cvar += kChunkSize * (!kIsComplex ? 1 : 2);
    }
}
