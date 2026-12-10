// tiny-cuda-nn include/tiny-cuda-nn/encodings/grid.h @ 3daa6e5b8b8e0fa17971a1a20acfbb3754494b38,
// lines 48-212 (tcnn::kernel_grid<T, N_POS_DIMS, N_FEATURES_PER_LEVEL, HASH_TYPE>), as launched by
// GridEncodingTemplated::forward_impl (same file, lines 739-814), instantiated for
//   T = float, N_POS_DIMS = 3, N_FEATURES_PER_LEVEL = 2, HASH_TYPE = HashType::CoherentPrime
//   (the only compiled hash type, n_features_per_level = 2 the default, 3-D input),
//   PARAMS_ALIGNED = true (TCNN_PARAMS_UNALIGNED undefined),
// runtime configuration: interpolation_type = Linear, grid_type = Hash, n_levels = 2, base_resolution = 2,
//   per_level_scale = 2 (log2_per_level_scale = 1), log2_hashmap_size = 4 (offset table {0, 8, 24}:
//   level 0 dense 2^3 = 8 entries, level 1 hashed, 4^3 = 64 > 16 entries), max_level = 1000 (default),
//   max_level_gpu = nullptr, forward without input gradients (dy_dx = nullptr), SoA output
//   (GridEncoding preferred_output_layout, so no transpose launch), input positions column-major [3 x N]
//   (input.view() = {data, 1, 3}).
// Helpers inlined from the same commit (see NOTES.md for the line ranges and every change):
//   common.h, multi_level_interface.h, vec.h, common_device.h.
//
// Buffers (spec names): positions [N = 4, 3] (the tcnn CM matrix 3 x N), grid [24, 2] (the encoding
// 48 parameters), ret = encoded_positions [n_features = 4, N = 4] (SoA).
// lemma: shape positions 4 3
// lemma: shape grid 24 2
// lemma: shape ret 4 4
// lemma: launch kernel_grid grid 1 block 512
//
// Upstream launch: blocks_hashgrid = dim3{div_round_up(num_elements, 512) = 1, m_n_levels = 2, 1},
// N_THREADS_HASHGRID = 512 threads, no dynamic shared memory. The kernel takes its level from
// blockIdx.y. The `// lemma: launch` grammar has a 1-D grid only, so the line above can state the
// x extent (1) but not the y extent (2): see NOTES.md (blocker).

// ---------------------------------------------------------------------------------------------------
// Port scaffolding (NOTES.md, NVRTC): no host headers. uint32_t is a typedef (size_t is NVRTC's own);
// std::true_type, std::conditional_t, std::enable_if_t, std::is_same, std::make_signed_t, std::remove_const_t
// and std::ptrdiff_t come from libcudacxx. __host__, __restrict__, exp2f, ceilf and floorf are NVRTC builtins
// and are not declared here.
// ---------------------------------------------------------------------------------------------------
typedef unsigned int uint32_t;
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>
namespace std { using namespace ::cuda::std; }

// common.h lines 52-54 (the __CUDA_ARCH__ branch, device compilation) define TCNN_PRAGMA_UNROLL as
// _Pragma with the string unroll; each use below is that macro expanded, written `#pragma unroll`.

// --- common.h lines 69-70 (the __CUDACC__ branch)
#define TCNN_HOST_DEVICE __host__ __device__

// --- common.h lines 97-102 (the #else branch: TCNN_PARAMS_UNALIGNED undefined)
static constexpr bool PARAMS_ALIGNED = true;

// --- common.h lines 146-164
enum class GridType {
	Hash,
	Dense,
	Tiled,
};

enum class HashType {
	Prime,
	CoherentPrime,
	ReversedPrime,
	Rng,
	BaseConvert,
};

enum class InterpolationType {
	Nearest,
	Linear,
	Smoothstep,
};

// --- common.h lines 287-299, 312-316 and 370-372 (MatrixView: the constructors, the index types, the two
//     operator() and the data members; the advance*, row/col, set_row/set_col and operator bool members,
//     unused here, are not copied)
template <typename T, typename STRIDE_T=uint32_t>
struct MatrixView {
	TCNN_HOST_DEVICE MatrixView() : data{nullptr}, stride_i{0}, stride_j{0} {}
	TCNN_HOST_DEVICE MatrixView(T* data, STRIDE_T stride_i, STRIDE_T stride_j) : data{data}, stride_i{stride_i}, stride_j{stride_j} {}
	TCNN_HOST_DEVICE MatrixView(const MatrixView<std::remove_const_t<T>>& other) : data{other.data}, stride_i{other.stride_i}, stride_j{other.stride_j} {}

	using signed_index_t = std::make_signed_t<STRIDE_T>;
	using unsigned_index_t = std::make_unsigned_t<STRIDE_T>;

	// Signed indexing
	TCNN_HOST_DEVICE T& operator()(signed_index_t i, signed_index_t j = 0) const {
		return data[i * (std::ptrdiff_t)stride_i + j * (std::ptrdiff_t)stride_j];
	}

	// Unsigned indexing
	TCNN_HOST_DEVICE T& operator()(unsigned_index_t i, unsigned_index_t j = 0) const {
		return data[i * (size_t)stride_i + j * (size_t)stride_j];
	}

	T* data;
	STRIDE_T stride_i, stride_j;
};

// --- encodings/multi_level_interface.h lines 84-88
static constexpr uint32_t MAX_N_LEVELS = 128;
struct ParamsOffsetTable {
	uint32_t data[MAX_N_LEVELS+1] = {};
	uint32_t size = 0;
};

// --- vec.h lines 40-45, 117-124 (tvec), 133-155 (tvec<T, 2>, tvec<T, 3>); the TVEC_BODY macro (lines 47-115)
//     expanded in place in each of the three structs (its line continuations removed), #undef dropped
template <class...> struct conjunction : std::true_type {};
template <class B1> struct conjunction<B1> : B1 {};
template <class B1, class... Bn> struct conjunction<B1, Bn...> : std::conditional_t<bool(B1::value), conjunction<Bn...>, B1> {};

template <uint32_t N, typename T, typename... Ts>
using enable_if_size_and_type_match_t = std::enable_if_t<sizeof...(Ts) == N && conjunction<std::is_same<Ts, T>...>::value>;


template <typename T, uint32_t N, size_t ALIGNMENT=sizeof(T)>
struct alignas(ALIGNMENT) tvec {
	// TVEC_BODY (vec.h lines 47-115), expanded
	using underlying_type = T;

	tvec() = default;

	TCNN_HOST_DEVICE tvec(T scalar) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = scalar;
		}
	}

	TCNN_HOST_DEVICE static constexpr tvec<T, N> ones() { return tvec<T, N>((T)1); }
	TCNN_HOST_DEVICE static constexpr tvec<T, N> zero() { return tvec<T, N>((T)0); }

	TCNN_HOST_DEVICE tvec(const T* coeffs) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = coeffs[i];
		}
	}

	template <typename U, uint32_t M, size_t A>
	TCNN_HOST_DEVICE tvec(const tvec<U, M, A>& other) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = i < M ? (T)other[i] : (T)0;
		}
	}

	TCNN_HOST_DEVICE void to_array(T* coeffs) const {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			coeffs[i] = (*this)[i];
		}
	}

 	TCNN_HOST_DEVICE T* data() { return (T*)this; }
	TCNN_HOST_DEVICE const T* data() const { return (const T*)this; }

	TCNN_HOST_DEVICE T& operator[](uint32_t idx) { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE const T& operator[](uint32_t idx) const { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE T& operator()(uint32_t idx) { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE const T& operator()(uint32_t idx) const { return ((T*)this)[idx]; }

	template <uint32_t OFFSET, uint32_t M>
	TCNN_HOST_DEVICE tvec<T, M>& slice() {
		return *(tvec<T, M>*)(data() + OFFSET);
	}

	template <uint32_t OFFSET, uint32_t M>
	TCNN_HOST_DEVICE const tvec<T, M>& slice() const {
		return *(tvec<T, M>*)(data() + OFFSET);
	}

	TCNN_HOST_DEVICE tvec<T, 2>& xy() { return slice<0, 2>(); }
	TCNN_HOST_DEVICE const tvec<T, 2>& xy() const { return slice<0, 2>(); }
	TCNN_HOST_DEVICE tvec<T, 2>& yz() { return slice<1, 2>(); }
	TCNN_HOST_DEVICE const tvec<T, 2>& yz() const { return slice<1, 2>(); }
	TCNN_HOST_DEVICE tvec<T, 3>& xyz() { return slice<0, 3>(); }
	TCNN_HOST_DEVICE const tvec<T, 3>& xyz() const { return slice<0, 3>(); }
	TCNN_HOST_DEVICE tvec<T, 3>& rgb() { return slice<0, 3>(); }
	TCNN_HOST_DEVICE const tvec<T, 3>& rgb() const { return slice<0, 3>(); }
	TCNN_HOST_DEVICE tvec<T, 4>& xyzw() { return slice<0, 4>(); }
	TCNN_HOST_DEVICE const tvec<T, 4>& rgba() const { return slice<0, 4>(); }

	TCNN_HOST_DEVICE static constexpr uint32_t size() { return N; }
	T elems[N];

	template <typename... Ts, typename = enable_if_size_and_type_match_t<N, T, Ts...>>
	TCNN_HOST_DEVICE tvec(Ts... coeffs) : elems{coeffs...} {}
};

template <typename T, size_t ALIGNMENT>
struct alignas(ALIGNMENT) tvec<T, 2, ALIGNMENT> {
	static constexpr uint32_t N = 2;
	// TVEC_BODY (vec.h lines 47-115), expanded
	using underlying_type = T;

	tvec() = default;

	TCNN_HOST_DEVICE tvec(T scalar) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = scalar;
		}
	}

	TCNN_HOST_DEVICE static constexpr tvec<T, N> ones() { return tvec<T, N>((T)1); }
	TCNN_HOST_DEVICE static constexpr tvec<T, N> zero() { return tvec<T, N>((T)0); }

	TCNN_HOST_DEVICE tvec(const T* coeffs) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = coeffs[i];
		}
	}

	template <typename U, uint32_t M, size_t A>
	TCNN_HOST_DEVICE tvec(const tvec<U, M, A>& other) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = i < M ? (T)other[i] : (T)0;
		}
	}

	TCNN_HOST_DEVICE void to_array(T* coeffs) const {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			coeffs[i] = (*this)[i];
		}
	}

 	TCNN_HOST_DEVICE T* data() { return (T*)this; }
	TCNN_HOST_DEVICE const T* data() const { return (const T*)this; }

	TCNN_HOST_DEVICE T& operator[](uint32_t idx) { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE const T& operator[](uint32_t idx) const { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE T& operator()(uint32_t idx) { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE const T& operator()(uint32_t idx) const { return ((T*)this)[idx]; }

	template <uint32_t OFFSET, uint32_t M>
	TCNN_HOST_DEVICE tvec<T, M>& slice() {
		return *(tvec<T, M>*)(data() + OFFSET);
	}

	template <uint32_t OFFSET, uint32_t M>
	TCNN_HOST_DEVICE const tvec<T, M>& slice() const {
		return *(tvec<T, M>*)(data() + OFFSET);
	}

	TCNN_HOST_DEVICE tvec<T, 2>& xy() { return slice<0, 2>(); }
	TCNN_HOST_DEVICE const tvec<T, 2>& xy() const { return slice<0, 2>(); }
	TCNN_HOST_DEVICE tvec<T, 2>& yz() { return slice<1, 2>(); }
	TCNN_HOST_DEVICE const tvec<T, 2>& yz() const { return slice<1, 2>(); }
	TCNN_HOST_DEVICE tvec<T, 3>& xyz() { return slice<0, 3>(); }
	TCNN_HOST_DEVICE const tvec<T, 3>& xyz() const { return slice<0, 3>(); }
	TCNN_HOST_DEVICE tvec<T, 3>& rgb() { return slice<0, 3>(); }
	TCNN_HOST_DEVICE const tvec<T, 3>& rgb() const { return slice<0, 3>(); }
	TCNN_HOST_DEVICE tvec<T, 4>& xyzw() { return slice<0, 4>(); }
	TCNN_HOST_DEVICE const tvec<T, 4>& rgba() const { return slice<0, 4>(); }

	TCNN_HOST_DEVICE static constexpr uint32_t size() { return N; }
	union { T x, r; };
	union { T y, g; };

	TCNN_HOST_DEVICE tvec(T a, T b) : x{a}, y{b} {}
};

template <typename T, size_t ALIGNMENT>
struct alignas(ALIGNMENT) tvec<T, 3, ALIGNMENT> {
	static constexpr uint32_t N = 3;
	// TVEC_BODY (vec.h lines 47-115), expanded
	using underlying_type = T;

	tvec() = default;

	TCNN_HOST_DEVICE tvec(T scalar) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = scalar;
		}
	}

	TCNN_HOST_DEVICE static constexpr tvec<T, N> ones() { return tvec<T, N>((T)1); }
	TCNN_HOST_DEVICE static constexpr tvec<T, N> zero() { return tvec<T, N>((T)0); }

	TCNN_HOST_DEVICE tvec(const T* coeffs) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = coeffs[i];
		}
	}

	template <typename U, uint32_t M, size_t A>
	TCNN_HOST_DEVICE tvec(const tvec<U, M, A>& other) {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			(*this)[i] = i < M ? (T)other[i] : (T)0;
		}
	}

	TCNN_HOST_DEVICE void to_array(T* coeffs) const {
		#pragma unroll
		for (uint32_t i = 0; i < N; ++i) {
			coeffs[i] = (*this)[i];
		}
	}

 	TCNN_HOST_DEVICE T* data() { return (T*)this; }
	TCNN_HOST_DEVICE const T* data() const { return (const T*)this; }

	TCNN_HOST_DEVICE T& operator[](uint32_t idx) { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE const T& operator[](uint32_t idx) const { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE T& operator()(uint32_t idx) { return ((T*)this)[idx]; }
	TCNN_HOST_DEVICE const T& operator()(uint32_t idx) const { return ((T*)this)[idx]; }

	template <uint32_t OFFSET, uint32_t M>
	TCNN_HOST_DEVICE tvec<T, M>& slice() {
		return *(tvec<T, M>*)(data() + OFFSET);
	}

	template <uint32_t OFFSET, uint32_t M>
	TCNN_HOST_DEVICE const tvec<T, M>& slice() const {
		return *(tvec<T, M>*)(data() + OFFSET);
	}

	TCNN_HOST_DEVICE tvec<T, 2>& xy() { return slice<0, 2>(); }
	TCNN_HOST_DEVICE const tvec<T, 2>& xy() const { return slice<0, 2>(); }
	TCNN_HOST_DEVICE tvec<T, 2>& yz() { return slice<1, 2>(); }
	TCNN_HOST_DEVICE const tvec<T, 2>& yz() const { return slice<1, 2>(); }
	TCNN_HOST_DEVICE tvec<T, 3>& xyz() { return slice<0, 3>(); }
	TCNN_HOST_DEVICE const tvec<T, 3>& xyz() const { return slice<0, 3>(); }
	TCNN_HOST_DEVICE tvec<T, 3>& rgb() { return slice<0, 3>(); }
	TCNN_HOST_DEVICE const tvec<T, 3>& rgb() const { return slice<0, 3>(); }
	TCNN_HOST_DEVICE tvec<T, 4>& xyzw() { return slice<0, 4>(); }
	TCNN_HOST_DEVICE const tvec<T, 4>& rgba() const { return slice<0, 4>(); }

	TCNN_HOST_DEVICE static constexpr uint32_t size() { return N; }
	union { T x, r; };
	union { T y, g; };
	union { T z, b; };

	TCNN_HOST_DEVICE tvec(T a, T b, T c) : x{a}, y{b}, z{c} {}
	template <size_t A> TCNN_HOST_DEVICE tvec(const tvec<T, 2, A>& a, T b) : x{a.x}, y{a.y}, z{b} {}
	template <size_t A> TCNN_HOST_DEVICE tvec(T a, const tvec<T, 2, A>& b) : x{a}, y{b.x}, z{b.y} {}
};



// --- vec.h line 209
inline TCNN_HOST_DEVICE float fma(float a, float b, float c) { return fmaf(a, b, c); }

// --- vec.h lines 223-232 (CWISE_OP) and 254 (`CWISE_OP(fma, TVEC, fma(a, b[i], c[i]), T a, const TVEC& b,
//     const TVEC& c)`), the macro expanded for T = float, N = 2, A = 8 (the one use in kernel_grid)
TCNN_HOST_DEVICE tvec<float, 2, 8> fma(float a, const tvec<float, 2, 8>& b, const tvec<float, 2, 8>& c) {
	tvec<float, 2, 8> result;
	#pragma unroll
	for (uint32_t i = 0; i < 2; ++i) {
		result[i] = fma(a, b[i], c[i]);
	}
	return result;
}

// --- vec.h lines 495-496 and 503, 507 (DEF_NON_TEMPLATED_VECTOR_TYPES(vec, float) and (uvec, unsigned int),
//     the macro expanded: only its first line, the template alias, is used)
template <uint32_t N> using vec = tvec<float, N>;
template <uint32_t N> using uvec = tvec<unsigned int, N>;

// --- common_device.h lines 767-779 (lcg_hash<N_DIMS = 3, N_PRIMES = 7>)
__device__ uint32_t lcg_hash(const uvec<3>& pos_grid, const uint32_t primes[7]) {
	uint32_t result = 0;

	#pragma unroll
	for (uint32_t i = 0; i < 3; ++i) {
		result ^= pos_grid[i] * primes[i];
	}

	return result;
}

// --- common_device.h lines 787-791 (coherent_prime_hash<N_DIMS = 3>)
__device__ uint32_t coherent_prime_hash(const uvec<3>& pos_grid) {
	constexpr uint32_t factors[7] = { 1u, 2654435761u, 805459861u, 3674653429u, 2097192037u, 1434869437u, 2165219737u };
	return lcg_hash(pos_grid, factors);
}

// --- common_device.h lines 826-838 (grid_hash<N_DIMS = 3, HASH_TYPE = CoherentPrime>; the enable_if return
//     type resolved to uint32_t, the cases of the switch for the other hash types dropped)
__device__
uint32_t
grid_hash(const uvec<3>& pos_grid) {
	switch (HashType::CoherentPrime) {
		case HashType::CoherentPrime: return coherent_prime_hash(pos_grid);
	}

	return 0;
}

// --- common_device.h lines 847-884 (grid_index<N_DIMS = 3, HASH_TYPE = CoherentPrime>)
__device__ uint32_t grid_index(const GridType grid_type, const uint32_t hashmap_size, const uint32_t grid_resolution, const uvec<3>& pos_grid) {
	uint32_t stride = 1;
	uint32_t index = 0;

	// Maximum grid resolution for each possible value of N_DIMS that does not cause overflow. The table is used to efficiently avoid
	// overflow when calculating the index in very fine hash grids.
	constexpr uint32_t MAX_BASES[] = {
		0x0,
		0xFFFFFFFF,
		0xFFFF,
		0x659,
		0xFF,
		0x54,
		0x28,
		0x17,
		0xF,
		0xB,
		0x9,
	};

	if (grid_resolution <= MAX_BASES[3]) {
		#pragma unroll
		for (uint32_t dim = 0; dim < 3; ++dim) {
			index += pos_grid[dim] * stride;
			stride *= grid_resolution;
		}
	} else {
		stride = 0xFFFFFFFF;
	}

	if (grid_type == GridType::Hash && hashmap_size < stride) {
		index = grid_hash(pos_grid);
	}

	return index % hashmap_size;
}

// --- common_device.h lines 886-895
__host__ __device__ inline float grid_scale(uint32_t level, float log2_per_level_scale, uint32_t base_resolution) {
	// The -1 means that `base_resolution` refers to the number of grid _vertices_ rather
	// than the number of cells. This is slightly different from the notation in the paper,
	// but results in nice, power-of-2-scaled parameter grids that fit better into cache lines.
	return exp2f(level * log2_per_level_scale) * base_resolution - 1.0f;
}

__host__ __device__ inline uint32_t grid_resolution(float scale) {
	return (uint32_t)ceilf(scale) + 1;
}

// --- common_device.h lines 976-994
__device__ inline float smoothstep(float val) {
	return val*val*(3.0f - 2.0f * val);
}

__device__ inline float smoothstep_derivative(float val) {
	return 6*val*(1.0f - val);
}

__device__ inline float smoothstep_2nd_derivative(float val) {
	return 6.0f - 12.0f * val;
}

__device__ inline float identity_fun(float val) {
	return val;
}

__device__ inline float identity_derivative(float val) {
	return 1.0f;
}

// --- common_device.h lines 1016-1029 (pos_fract, the 7-argument overload; kept a template: the kernel
//     calls it with two functor pairs, identity_fun/identity_derivative and smoothstep/smoothstep_derivative)
template <typename F, typename FPRIME>
__device__ inline void pos_fract(const float input, float* pos, float* pos_derivative, uint32_t* pos_grid, float scale, F interpolation_fun, FPRIME interpolation_fun_derivative) {
	// The offset of 0.5 causes different scales to be staggered with respect to each other, thus
	// preventing spurious alignment of fractional coordinates upon integer scales (or powers thereof).
	// This is mentioned in Appendix A of the Instant Neural Graphics Primitives paper.
	// The offset can cause wraparound indexing in dense grids, which did not negatively impact
	// the approximation quality in any of our tests.
	*pos = fmaf(scale, input, 0.5f);
	float tmp = floorf(*pos);
	*pos_grid = (uint32_t)(int)tmp;
	*pos -= tmp;
	*pos_derivative = interpolation_fun_derivative(*pos);
	*pos = interpolation_fun(*pos);
}

// --- encodings/grid.h lines 48-212 (kernel_grid), instantiated; see NOTES.md
__global__ void kernel_grid(
	const float* __restrict__ grid,
	const float* __restrict__ positions,
	float* __restrict__ ret
) {
	const uint32_t num_elements = 4;
	const uint32_t num_grid_features = 4;
	const ParamsOffsetTable offset_table = {{0, 8, 24}, 3};
	const uint32_t base_resolution = 2;
	const float log2_per_level_scale = 1.0f;
	float max_level = 1000.f;
	const float* __restrict__ max_level_gpu = nullptr;
	const InterpolationType interpolation_type = InterpolationType::Linear;
	const GridType grid_type = GridType::Hash;
	MatrixView<const float> positions_in = {positions, 1u, 3u};
	float* __restrict__ dy_dx = nullptr;

	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= num_elements) return;

	const uint32_t level = blockIdx.y; // <- the level is the same for all threads

	if (max_level_gpu) {
		max_level = (max_level_gpu[i] * num_grid_features) / 2;
	} else {
		max_level = (max_level * num_grid_features) / 2;
	}

	if (level >= max_level + 1e-3f) {
		if (ret) {
			#pragma unroll
			for (uint32_t f = 0; f < 2; ++f) {
				ret[i + (level * 2 + f) * num_elements] = (float)0.0f;
			}
		}

		// Gradient is zero for zeroed-out dimensions.
		if (dy_dx) {
			#pragma unroll
			for (uint32_t f = 0; f < 2; ++f) {
				((vec<3>*)dy_dx)[i + (level * 2 + f) * num_elements] = {0.0f};
			}
		}

		return;
	}

	grid += offset_table.data[level] * 2;
	const uint32_t hashmap_size = offset_table.data[level + 1] - offset_table.data[level];

	const float scale = grid_scale(level, log2_per_level_scale, base_resolution);
	const uint32_t resolution = grid_resolution(scale);

	float pos[3];
	float pos_derivative[3];
	uvec<3> pos_grid;

	if (interpolation_type == InterpolationType::Nearest || interpolation_type == InterpolationType::Linear) {
		#pragma unroll
		for (uint32_t dim = 0; dim < 3; ++dim) {
			pos_fract(positions_in(dim, i), &pos[dim], &pos_derivative[dim], &pos_grid[dim], scale, identity_fun, identity_derivative);
		}
	} else {
		#pragma unroll
		for (uint32_t dim = 0; dim < 3; ++dim) {
			pos_fract(positions_in(dim, i), &pos[dim], &pos_derivative[dim], &pos_grid[dim], scale, smoothstep, smoothstep_derivative);
		}
	}

	auto grid_val = [&](const uvec<3>& local_pos) {
		const uint32_t index = grid_index(grid_type, hashmap_size, resolution, local_pos) * 2;
		return *(tvec<float, 2, PARAMS_ALIGNED ? sizeof(float) * 2 : sizeof(float)>*)&grid[index];
	};

	if (interpolation_type == InterpolationType::Nearest) {
		auto result = grid_val(pos_grid);

		if (ret) {
			#pragma unroll
			for (uint32_t f = 0; f < 2; ++f) {
				ret[i + (level * 2 + f) * num_elements] = result[f];
			}
		}

		// Gradient is zero when there is no interpolation.
		if (dy_dx) {
			#pragma unroll
			for (uint32_t f = 0; f < 2; ++f) {
				((vec<3>*)dy_dx)[i + (level * 2 + f) * num_elements] = {0.0f};
			}
		}

		return;
	}

	if (ret) {
		// N-linear interpolation
		tvec<float, 2, PARAMS_ALIGNED ? sizeof(float) * 2 : sizeof(float)> result = {};

		#pragma unroll
		for (uint32_t idx = 0; idx < (1 << 3); ++idx) {
			float weight = 1;
			uvec<3> pos_grid_local;

			#pragma unroll
			for (uint32_t dim = 0; dim < 3; ++dim) {
				if ((idx & (1<<dim)) == 0) {
					weight *= 1 - pos[dim];
					pos_grid_local[dim] = pos_grid[dim];
				} else {
					weight *= pos[dim];
					pos_grid_local[dim] = pos_grid[dim] + 1;
				}
			}

			result = fma((float)weight, grid_val(pos_grid_local), result);
		}

		#pragma unroll
		for (uint32_t f = 0; f < 2; ++f) {
			ret[i + (level * 2 + f) * num_elements] = result[f];
		}
	}

	// Gradient
	if (dy_dx) {
		vec<3> grads[2] = {0.0f};

		#pragma unroll
		for (uint32_t grad_dim = 0; grad_dim < 3; ++grad_dim) {
			#pragma unroll
			for (uint32_t idx = 0; idx < (1 << (3-1)); ++idx) {
				float weight = scale;
				uvec<3> pos_grid_local;

				#pragma unroll
				for (uint32_t non_grad_dim = 0; non_grad_dim < 3-1; ++non_grad_dim) {
					const uint32_t dim = non_grad_dim >= grad_dim ? (non_grad_dim+1) : non_grad_dim;

					if ((idx & (1<<non_grad_dim)) == 0) {
						weight *= 1 - pos[dim];
						pos_grid_local[dim] = pos_grid[dim];
					} else {
						weight *= pos[dim];
						pos_grid_local[dim] = pos_grid[dim] + 1;
					}
				}

				pos_grid_local[grad_dim] = pos_grid[grad_dim];
				auto val_left = grid_val(pos_grid_local);
				pos_grid_local[grad_dim] = pos_grid[grad_dim] + 1;
				auto val_right = grid_val(pos_grid_local);

				#pragma unroll
				for (uint32_t feature = 0; feature < 2; ++feature) {
					grads[feature][grad_dim] += weight * ((float)val_right[feature] - (float)val_left[feature]) * pos_derivative[grad_dim];
				}
			}
		}

		#pragma unroll
		for (uint32_t f = 0; f < 2; ++f) {
			((vec<3>*)dy_dx)[i + (level * 2 + f) * num_elements] = grads[f];
		}
	}
}
