// tiny-cuda-nn fully fused MLP, inference forward pass.
// NVlabs/tiny-cuda-nn @ 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38 (BSD-3-Clause, Copyright (c) 2020-2025 NVIDIA CORPORATION)
//   src/fully_fused_mlp.cu lines 499-557 (kernel_mlp_fused) with its device helpers from the same file
//   (threadblock_layer 47-129, threadblock_load_input_static 131-148, threadblock_last_layer_forward 421-476)
//   and include/tiny-cuda-nn/common_device.h lines 47-49 and 93-206 (logistic, relu, K_ACT, warp_activation),
//   as launched by mlp_fused_forward<WIDTH=32, __half, Activation::ReLU, INFERENCE=true> (src/fully_fused_mlp.cu
//   lines 572-633) from FullyFusedMLP<__half, 32>::inference_mixed_precision_impl (lines 681-704).
// Instantiation: kernel_mlp_fused<WIDTH 32, N_ITERS 8, OUT_T __half, ACTIVATION ReLU, INFERENCE true>, sm80:
//   FullyFusedMLP<__half, 32>(input_width 32, output_width 16, n_hidden_layers 2, ReLU, output activation None),
//   input and output in tcnn's column-major (CM) layout, batch 256.
// See NOTES.md for every change made while flattening.
//
// Buffers (spec names): input [batch 256, in 32] fp16 (CM 32 x 256 in tcnn), weights [2560] fp16
// (W0 32x32 | W1 32x32 | W2 16x32, each row-major, contiguous), ret [batch 256, out 16] fp16 (CM 16 x 256).
// lemma: shape input 256 32
// lemma: shape weights 2560
// lemma: shape ret 256 16
// lemma: launch kernel_mlp_fused grid 2 block 64
//
// Upstream launch (mlp_fused_forward): blocks dim3(n_blocks = 256 / (16 * N_ITERS) = 2, 1, 1),
// threads dim3(32, N_BLOCK_ROWS = WIDTH / 16 = 2, 1) (two warps, threadIdx.y is the warp index),
// dynamic shared memory sizeof(__half) * (16 + 16 * N_ITERS) * (WIDTH + SKEW) = 2 * 144 * 40 = 11520 bytes
// (in_width == WIDTH and the input is CM, so the max with the dynamic-input size is not taken).
// The lemma launch line has one-dimensional blocks and no dynamic shared memory field: block 64 = 32 x 2.

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA
// toolkit or tiny-cuda-nn headers. Each library item is a blocker. Bodies are omitted.
// ---------------------------------------------------------------------------------------------------
#define __host__ __attribute__((host))

#include <cstdint>
#include <type_traits>

// CUDA vector type (vector_types.h) and math built-ins outside Lemma's prelude
struct __attribute__((aligned(16))) int4 { int x, y, z, w; };
__device__ float max(float, float);
__device__ float sinf(float);
__device__ float tanhf(float);

// CUDA toolkit mma.h (nvcuda::wmma): only the fragment types and functions this kernel uses
namespace nvcuda {
namespace wmma {
struct row_major;
struct col_major;
struct matrix_a;
struct matrix_b;
struct accumulator;
enum layout_t { mem_row_major, mem_col_major };
template <typename T, int size> struct __frag_base { T x[size]; enum { num_elements = size }; };
template <typename Use, int m, int n, int k, typename T, typename Layout = void> class fragment;
template <> class fragment<matrix_a, 16, 16, 16, __half, row_major> : public __frag_base<__half, 16> {};
template <> class fragment<matrix_b, 16, 16, 16, __half, col_major> : public __frag_base<__half, 16> {};
template <> class fragment<accumulator, 16, 16, 16, __half> : public __frag_base<__half, 8> {};
__device__ void fill_fragment(fragment<accumulator, 16, 16, 16, __half>& a, const __half& v);
__device__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __half, row_major>& a, const __half* p, unsigned ldm);
__device__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, col_major>& a, const __half* p, unsigned ldm);
__device__ void store_matrix_sync(__half* p, const fragment<accumulator, 16, 16, 16, __half>& a, unsigned ldm, layout_t layout);
__device__ void mma_sync(fragment<accumulator, 16, 16, 16, __half>& d, const fragment<matrix_a, 16, 16, 16, __half, row_major>& a,
                         const fragment<matrix_b, 16, 16, 16, __half, col_major>& b, const fragment<accumulator, 16, 16, 16, __half>& c);
} // namespace wmma
} // namespace nvcuda

// ---------------------------------------------------------------------------------------------------
// Upstream code (tiny-cuda-nn namespace `tcnn` flattened away)
// ---------------------------------------------------------------------------------------------------

// --- include/tiny-cuda-nn/common.h lines 133-144 (enum class Activation)
enum class Activation {
	ReLU,
	LeakyReLU,
	SiLU,
	Exponential,
	Sine,
	Sigmoid,
	Squareplus,
	Softplus,
	Tanh,
	None,
};

// --- include/tiny-cuda-nn/common_device.h lines 47-49 (logistic)
__host__ __device__ inline float logistic(const float x) {
	return 1.0f / (1.0f + expf(-x));
}

// --- include/tiny-cuda-nn/common_device.h lines 93-206 (relu, K_ACT, warp_activation); #if resolved for sm80

template <typename T>
__host__ __device__ T relu(T val) {
	return (T)max((float)val, 0.0f);
}

template <>
inline __host__ __device__ half relu(half val) {
	return __hmax(val, (half)0.0f);
}

static constexpr float K_ACT = 10.0f;

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::None, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	result = frag;
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::ReLU, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = relu((T)frag.x[t]);
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::LeakyReLU, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = frag.x[t] * (T)((T)frag.x[t] > (T)0.0f ? 1.0f : 0.01f);
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::SiLU, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = (T)((float)frag.x[t] * logistic((float)frag.x[t]));
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::Exponential, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = (T)(expf((float)frag.x[t]));
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::Sine, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = (T)(sinf((float)frag.x[t]));
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::Sigmoid, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = (T)(logistic((float)frag.x[t]));
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::Squareplus, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		float x = (float)frag.x[t] * K_ACT;
		result.x[t] = (T)(0.5f * (x + sqrtf(x * x + 4)) / K_ACT);
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::Softplus, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = (T)(logf(expf((float)frag.x[t] * K_ACT) + 1.0f) / K_ACT);
	}
}

template <typename T, typename fragment_t, Activation activation, std::enable_if_t<activation == Activation::Tanh, int> = 0>
__host__ __device__ void warp_activation(const fragment_t& frag, fragment_t& result) {
	#pragma unroll
	for (int t=0; t < result.num_elements; t++) {
		result.x[t] = (T)(tanhf((float)frag.x[t]));
	}
}

template <typename T, typename fragment_t>
__host__ __device__ void warp_activation(Activation activation, const fragment_t& frag, fragment_t& result) {
	switch (activation) {
		case Activation::ReLU: warp_activation<T, fragment_t, Activation::ReLU>(frag, result); return;
		case Activation::LeakyReLU: warp_activation<T, fragment_t, Activation::LeakyReLU>(frag, result); return;
		case Activation::SiLU: warp_activation<T, fragment_t, Activation::SiLU>(frag, result); return;
		case Activation::Exponential: warp_activation<T, fragment_t, Activation::Exponential>(frag, result); return;
		case Activation::Sine: warp_activation<T, fragment_t, Activation::Sine>(frag, result); return;
		case Activation::Sigmoid: warp_activation<T, fragment_t, Activation::Sigmoid>(frag, result); return;
		case Activation::Squareplus: warp_activation<T, fragment_t, Activation::Squareplus>(frag, result); return;
		case Activation::Softplus: warp_activation<T, fragment_t, Activation::Softplus>(frag, result); return;
		case Activation::Tanh: warp_activation<T, fragment_t, Activation::Tanh>(frag, result); return;
		case Activation::None: warp_activation<T, fragment_t, Activation::None>(frag, result); return;
		default:
			// Unsupported activation
			// assert(false); // Commented out due to isolated strange side-effects on Windows
			return;
	}
}

// --- src/fully_fused_mlp.cu lines 47-129 (threadblock_layer<WIDTH=32, N_ITERS=8, OUT_T=__half, BACKWARD=false>)
__device__ void threadblock_layer(Activation activation, __half* __restrict__ act_shmem, const __half* __restrict__ weights_this_layer, __half* __restrict__ out_intermediate_threadblock_this_layer, const __half* __restrict__ activation_aux = nullptr) {
	constexpr uint32_t WIDTH = 32;
	constexpr uint32_t N_ITERS = 8;
	using OUT_T = __half;

	// act_shmem contains the intermediate activations (shared memory) of the thread block's chunk of the batch.
	//           Can be forward activations or backward activations, depending on caller.
	// weights_this_layer points to the weight matrix of the current layer.
	// out_intermediate_threadblock_this_layer points to the location where intermediate activations produced by the thread block should be written to.
	//                  Can be nullptr if nothing should be written.
	// activation_aux points to additional arguments that the activation function may depend on. Points to the hidden forward activations when computing backward activations.

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;

	using namespace nvcuda;

	// If we're performing the backward pass, weights must be loaded in transposed form, which
	// is achieved by interpreting the memory in row_major instead of col_major order.
	using weights_layout_t = wmma::col_major;

	// Fragments
	wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> act_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, weights_layout_t> weights_frag[N_BLOCKS];
	wmma::fragment<wmma::accumulator, 16, 16, 16, OUT_T> result_frag[N_ITERS];

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	const uint32_t weights_col = 16 * wi;

	__syncthreads();

	// Load N_BLOCKS chunks of weights from global memory into registers.
	#pragma unroll
	for (uint32_t i = 0; i < N_BLOCKS; ++i) {
		wmma::load_matrix_sync(weights_frag[i], weights_this_layer + 16 * i + weights_col * WIDTH, WIDTH);
	}

	#pragma unroll
	for (uint32_t l = 0; l < N_ITERS; ++l) {
		wmma::fill_fragment(result_frag[l], 0.0f);

		#pragma unroll
		for (uint32_t i = 0; i < N_BLOCKS; ++i) {
			// Load a chunk of intermediate activations from shared memory and multiply with chunk of weights
			wmma::load_matrix_sync(act_frag, act_shmem + 16 * i + (16 * l) * (WIDTH + SKEW), WIDTH + SKEW);
			wmma::mma_sync(result_frag[l], act_frag, weights_frag[i], result_frag[l]);
		}

		// Activation
		warp_activation<__half>(activation, result_frag[l], result_frag[l]);
	}

	__syncthreads();

	#pragma unroll
	for (uint32_t l = 0; l < N_ITERS; ++l) {
		wmma::store_matrix_sync(act_shmem + weights_col + l * 16 * (WIDTH + SKEW), result_frag[l], WIDTH + SKEW, wmma::mem_row_major);
	}

	if (out_intermediate_threadblock_this_layer != nullptr) {
		__syncthreads();

		#pragma unroll
		for (uint32_t l = 0; l < N_ITERS; ++l) {
			*(int4*)&out_intermediate_threadblock_this_layer[lane_offset + (row + 16 * l) * WIDTH] = *(int4*)&act_shmem[lane_offset + (row + 16 * l) * (WIDTH + SKEW)];
		}
	}
}

// --- src/fully_fused_mlp.cu lines 131-148 (threadblock_load_input_static<WIDTH=32, N_ITERS=8>)
__device__ void threadblock_load_input_static(__half* __restrict__ act_shmem, const __half* __restrict__ input_threadblock) {
	constexpr uint32_t WIDTH = 32;
	constexpr uint32_t N_ITERS = 8;

	// act_shmem will be filled by the thread block's chunk of input_threadblock

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	const uint32_t lane_offset = (8 * li) % WIDTH;
	const uint32_t row = (8 * li + wi * 8 * 32) / WIDTH;

	#pragma unroll
	for (uint32_t i = 0; i < N_ITERS; ++i) {
		*(int4*)&act_shmem[lane_offset + (row + 16 * i) * (WIDTH + SKEW)] = *(int4*)&input_threadblock[lane_offset + (row + 16 * i) * WIDTH];
	}
}

// --- src/fully_fused_mlp.cu lines 421-476 (threadblock_last_layer_forward<WIDTH=32, N_ITERS=8, OUT_T=__half>)
__device__ void threadblock_last_layer_forward(Activation activation, __half* __restrict__ act_shmem, const __half* __restrict__ weights_this_layer, __half* __restrict__ out, const uint32_t output_stride, const nvcuda::wmma::layout_t output_layout) {
	constexpr uint32_t WIDTH = 32;
	constexpr uint32_t N_ITERS = 8;
	using OUT_T = __half;

	// act_shmem contains the intermediate activations (shared memory) of the thread block's chunk of the batch
	// weights_this_layer points to the weight matrix of the current layer
	// out points to the location where the result produced by the thread block should be written to.
	//   Can be nullptr if nothing should be written.

	constexpr uint32_t SKEW = WIDTH % 16 == 0 ? 8 : 0;
	constexpr uint32_t N_BLOCKS = WIDTH / 16;

	using namespace nvcuda;

	// Fragments
	wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> act_frag;
	wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> weights_frag[N_BLOCKS];
	wmma::fragment<wmma::accumulator, 16, 16, 16, OUT_T> result_frag;

	// Indices
	const uint32_t li = threadIdx.x; // index in warp ("lane index")
	const uint32_t wi = threadIdx.y; // index in block ("warp index")

	__half* __restrict__ weights_shmem = act_shmem + N_ITERS * 16 * (WIDTH + SKEW);

	const uint32_t weights_row = (8 * li) % WIDTH;
	const uint32_t weights_col = (8 * li + 8 * 32 * wi) / WIDTH;

	// Load weight matrix into shared memory for the last multiplication.
	// Loading into shared memory as opposed to directly into registers is faster
	// because unlike in the previous layers, each warp uses the same entries of the weight matrix.
	*(int4*)&weights_shmem[weights_row + weights_col * (WIDTH + SKEW)] = *(int4*)&weights_this_layer[weights_row + weights_col * WIDTH];

	__syncthreads();

	#pragma unroll
	for (uint32_t i = 0; i < N_BLOCKS; ++i)
		wmma::load_matrix_sync(weights_frag[i], weights_shmem + 16 * i, WIDTH + SKEW);

	// Perform last layer by parallelizing over iters
	for (uint32_t idx = wi; idx < N_ITERS; idx += N_BLOCKS) {
		wmma::fill_fragment(result_frag, 0.0f);
		#pragma unroll
		for (uint32_t i = 0; i < N_BLOCKS; ++i) {
			// Load a chunk of intermediate activations from shared memory and multiply with chunk of the weight matrix
			wmma::load_matrix_sync(act_frag, act_shmem + 16 * i + (16 * idx) * (WIDTH + SKEW), WIDTH + SKEW);
			wmma::mma_sync(result_frag, act_frag, weights_frag[i], result_frag);
		}

		warp_activation<__half>(activation, result_frag, result_frag);

		if (output_layout == wmma::mem_row_major) {
			wmma::store_matrix_sync(out + idx * 16 * output_stride, result_frag, output_stride, output_layout);
		} else {
			wmma::store_matrix_sync(out + idx * 16, result_frag, output_stride, output_layout);
		}
	}
}

// --- src/fully_fused_mlp.cu lines 499-557 (kernel_mlp_fused<WIDTH=32, N_ITERS=8, OUT_T=__half, ACTIVATION=ReLU, INFERENCE=true>)
__global__ void kernel_mlp_fused(const __half* __restrict__ input, const __half* __restrict__ weights, __half* __restrict__ ret) {
	constexpr uint32_t WIDTH = 32;
	constexpr uint32_t N_ITERS = 8;
	using OUT_T = __half;
	constexpr Activation ACTIVATION = Activation::ReLU;
	constexpr bool INFERENCE = true;
	const Activation output_activation = Activation::None;
	OUT_T* __restrict__ out_intermediate = nullptr;
	const uint32_t output_stride = 16;
	const uint32_t batch_size = 256;
	const uint32_t in_width = 32;
	const uint32_t out_width = 16;
	const uint32_t n_hidden_matmuls = 1;
	const nvcuda::wmma::layout_t input_layout = nvcuda::wmma::mem_row_major;
	const nvcuda::wmma::layout_t output_layout = nvcuda::wmma::mem_row_major;

	// `input` points to the input matrix. Can be any width.
	// `weights` points to the weight matrices (contiguous in memory).
	// `out_intermediate` points to the memory where intermediate activations should be written. When performing inference, a value of nullptr is expected (intermediate results are not written).
	// `out` points to the memory where the network output should be written. (Output width is assumed to be 16 neurons.)

	// Commented out due to isolated strange side-effects on Windows
	// if (INFERENCE) {
	// 	assert(out_intermediate == nullptr);
	// } else {
	// 	assert(out_intermediate);
	// }

	// Shared memory contains the intermediate activations of blockDim.y*16 elements.
	// In some cases, it also contains the weight matrix for the first and last layer.
	extern __shared__ __half shmem[];
	__half* act_shmem = shmem;

	// Each block computes exactly one 16-element chunk of the batch.
	const uint32_t elem_idx = 16 * blockIdx.x * N_ITERS;

	// First layer
	// If the input has the same width & layout as the hidden layers, we can simply use the network's regular layer routine (with static size)
	// instead of using the slower dynamic input layer routine.
	threadblock_load_input_static(act_shmem, input + elem_idx * WIDTH);
	threadblock_layer(ACTIVATION, act_shmem, weights, !INFERENCE ? (out_intermediate + elem_idx * WIDTH) : nullptr);

	const uint32_t first_weights_stride = WIDTH * in_width;
	const uint32_t weights_stride = WIDTH * WIDTH;
	const uint32_t layer_stride = WIDTH * batch_size;

	// Hidden layers
	for (uint32_t k = 0; k < n_hidden_matmuls; ++k) {
		threadblock_layer(ACTIVATION, act_shmem, weights + first_weights_stride + weights_stride * k, !INFERENCE ? (out_intermediate + layer_stride * (k + 1) + elem_idx * WIDTH) : nullptr);
	}

	if (ret) {
		// Last layer
		threadblock_last_layer_forward(output_activation, act_shmem, weights + first_weights_stride + weights_stride * n_hidden_matmuls, ret + elem_idx * output_stride, output_stride, output_layout);
	}
}
