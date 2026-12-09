// gsplat gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu @ 512d366b67073d77ca099ede742683c165dfc23b,
// lines 41-323 (gsplat::rasterize_to_pixels_3dgs_bwd_kernel), as launched by
// launch_rasterize_to_pixels_3dgs_bwd_kernel (same file, lines 325-434; called by rasterize_to_pixels_3dgs_bwd in
// gsplat/cuda/csrc/Rasterization.cpp), instantiated for
//   CDIM = 3, scalar_t = float, tile_size = 8 (block {8, 8, 1}: two full warps), non-packed (means2d [I, N, 2]),
//   backgrounds given, masks = None (nullptr), absgrad = False (v_means2d_abs = nullptr), block_offset = 0.
// Helpers inlined from the same commit: gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh lines 37-55
// (GaussianWeight, eval_gaussian_weight), gsplat/cuda/include/Utils.cuh lines 153-191 (warpSum overloads,
// WarpT = cg::thread_block_tile<32>) and gsplat/cuda/include/Common.h lines 64-65 (vec2, vec3), 97, 105 and
// 112-114 (ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA). See NOTES.md for every change.
//
// Buffers (spec names): means2d [I*N = 16, 2], conics [16, 3], colors [16, 3], opacities [16],
// backgrounds [I = 2, 3], isect_offsets [2, 2, 2] int64, flatten_ids [85] int32,
// render_alphas [2, 9, 12, 1], last_ids [2, 9, 12] int32, v_render_colors [2, 9, 12, 3],
// v_render_alphas [2, 9, 12, 1]; outputs ret0 = v_means2d [16, 2], ret1 = v_conics [16, 3],
// ret2 = v_colors [16, 3], ret3 = v_opacities [16] (zeroed by the host, at::zeros_like, before the launch;
// the kernel only atomically adds into them).
// lemma: shape means2d 16 2
// lemma: shape conics 16 3
// lemma: shape colors 16 3
// lemma: shape opacities 16
// lemma: shape backgrounds 2 3
// lemma: shape isect_offsets 2 2 2
// lemma: shape flatten_ids 85
// lemma: shape render_alphas 2 9 12 1
// lemma: shape last_ids 2 9 12
// lemma: shape v_render_colors 2 9 12 3
// lemma: shape v_render_alphas 2 9 12 1
// lemma: shape ret0 16 2
// lemma: shape ret1 16 3
// lemma: shape ret2 16 3
// lemma: shape ret3 16
// lemma: launch rasterize_to_pixels_3dgs_bwd_kernel grid 8 block 64
//
// Upstream launch: grid {n_tiles = I * tile_height * tile_width = 2 * 2 * 2 = 8, 1, 1},
// threads {tile_size, tile_size, 1} = {8, 8, 1} (64 threads; the lemma launch line has one block dimension),
// dynamic shared memory shmem_size = tile_size * tile_size * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3)
// + sizeof(float) * CDIM) = 64 * 40 = 2560 bytes (the lemma launch line has no field for it).

// ---------------------------------------------------------------------------------------------------
// Minimal declarations (NOT upstream code) so that clang can parse the kernel without the CUDA toolkit,
// GLM or cooperative_groups. Each is a blocker: a library type/call or a CUDA built-in outside the Lemma
// prelude. No bodies: library calls stay calls.
// ---------------------------------------------------------------------------------------------------
#include <cstdint>
#define __restrict__ __restrict
// CUDA built-ins (device_functions, sm_60 system-scope atomics) outside the Lemma prelude
__device__ float __expf(float);
__device__ float min(float, float);
__device__ unsigned int min(unsigned int, unsigned int);
__device__ float abs(float);
__device__ float atomicAdd_system(float *address, float val);
// GLM (glm/detail/type_vec2.hpp, type_vec3.hpp): data members only
namespace glm {
template <int L, typename T> struct vec;
template <> struct vec<2, float> { float x, y; };
template <> struct vec<3, float> { float x, y, z; };
}  // namespace glm
// cooperative_groups (cooperative_groups.h, cooperative_groups/reduce.h): the members this kernel uses
namespace cooperative_groups {
class thread_block {
  public:
    __device__ dim3 group_index() const;
    __device__ dim3 thread_index() const;
    __device__ unsigned int size() const;
    __device__ unsigned int thread_rank() const;
    __device__ void sync() const;
};
__device__ thread_block this_thread_block();
template <unsigned int Size, typename ParentT = void> class thread_block_tile {
  public:
    __device__ unsigned int thread_rank() const;
    __device__ int any(int predicate) const;
};
template <unsigned int Size, typename ParentT>
__device__ thread_block_tile<Size> tiled_partition(const ParentT &g);
template <typename T> struct plus { __device__ T operator()(const T &a, const T &b) const; };
template <typename T> struct greater { __device__ T operator()(const T &a, const T &b) const; };
template <typename TyGroup, typename TyVal, typename TyFn>
__device__ TyVal reduce(const TyGroup &group, TyVal &&val, TyFn &&op);
template <typename TyGroup, typename TyVal, typename TyFn>
__device__ TyVal reduce(const TyGroup &group, const TyVal &val, TyFn &&op);
}  // namespace cooperative_groups

// --- gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu line 39
namespace cg = cooperative_groups;

// --- gsplat/cuda/include/Common.h lines 64-65
using vec2   = glm::vec<2, float>;
using vec3   = glm::vec<3, float>;

// --- gsplat/cuda/include/Common.h line 97
#define ALPHA_THRESHOLD         (1.f / 255.f)
// --- gsplat/cuda/include/Common.h line 105
#define MAX_ALPHA               0.99f
// --- gsplat/cuda/include/Common.h lines 112-114
// Floor for (1 - alpha) when computing 1/(1-alpha) in backward rasterization.
// Prevents gradient explosion when alpha approaches 1.0.
#define MIN_ONE_MINUS_ALPHA 1e-6f

// --- gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh lines 37-55
struct GaussianWeight
{
    float vis;   // __expf(-sigma)
    float alpha; // min(MAX_ALPHA, opac * vis)
    bool valid;  // sigma >= 0 and alpha >= ALPHA_THRESHOLD
};

__device__ __forceinline__ GaussianWeight
    eval_gaussian_weight(const vec3 &conic, const float dx, const float dy, const float opac)
{
    const float sigma = 0.5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
    const float vis   = __expf(-sigma);
    const float alpha = min(MAX_ALPHA, opac * vis);
    GaussianWeight out;
    out.vis   = vis;
    out.alpha = alpha;
    out.valid = !(sigma < 0.f || alpha < ALPHA_THRESHOLD);
    return out;
}

// --- gsplat/cuda/include/Utils.cuh lines 153-191 (the overloads this kernel calls), WarpT = cg::thread_block_tile<32>
inline __device__ void warpSum(float *val, cg::thread_block_tile<32> &warp)
{
#    pragma unroll
    for(uint32_t i = 0; i < 3; i++)
    {
        val[i] = cg::reduce(warp, val[i], cg::plus<float>());
    }
}

inline __device__ void warpSum(float &val, cg::thread_block_tile<32> &warp)
{
    val = cg::reduce(warp, val, cg::plus<float>());
}

inline __device__ void warpSum(vec3 &val, cg::thread_block_tile<32> &warp)
{
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
}

inline __device__ void warpSum(vec2 &val, cg::thread_block_tile<32> &warp)
{
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
}

// --- gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchBwd.cu lines 41-323,
// rasterize_to_pixels_3dgs_bwd_kernel<CDIM = 3, scalar_t = float>
__global__ void rasterize_to_pixels_3dgs_bwd_kernel(
    // fwd inputs
    const vec2 *__restrict__ means2d,         // [..., N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,          // [..., N, 3] or [nnz, 3]
    const float *__restrict__ colors,      // [..., N, CDIM] or [nnz, CDIM]
    const float *__restrict__ opacities,   // [..., N] or [nnz]
    const float *__restrict__ backgrounds, // [..., CDIM] or [nnz, CDIM]
    const int64_t *__restrict__ isect_offsets, // [..., tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,  // [n_isects]
    // fwd outputs
    const float *__restrict__ render_alphas, // [..., image_height, image_width, 1]
    const int32_t *__restrict__ last_ids,       // [..., image_height, image_width]
    // grad outputs
    const float *__restrict__ v_render_colors, // [..., image_height,
                                                  // image_width, CDIM]
    const float *__restrict__ v_render_alphas, // [..., image_height, image_width, 1]
    // grad inputs
    vec2 *__restrict__ ret0,      // [..., N, 2] or [nnz, 2]
    vec3 *__restrict__ ret1,       // [..., N, 3] or [nnz, 3]
    float *__restrict__ ret2,   // [..., N, CDIM] or [nnz, CDIM]
    float *__restrict__ ret3 // [..., N] or [nnz]
)
{
    const uint32_t I = 2;
    const uint32_t N = 8;
    const int64_t n_isects = 85;
    const bool packed = false;
    const bool *__restrict__ masks = nullptr; // [..., tile_height, tile_width]
    const uint32_t image_width = 12;
    const uint32_t image_height = 9;
    const uint32_t tile_size = 8;
    const uint32_t tile_width = 2;
    const uint32_t tile_height = 2;
    const uint32_t block_offset = 0;
    vec2 *__restrict__ v_means2d_abs = nullptr; // [..., N, 2] or [nnz, 2]

    auto block              = cg::this_thread_block();
    auto linear_block_index = block.group_index().x + block_offset;
    dim3 block_index(
        linear_block_index / (tile_width * tile_height),
        (linear_block_index / tile_width) % tile_height,
        linear_block_index % tile_width
    );

    uint32_t image_id = block_index.x;
    uint32_t tile_id  = block_index.y * tile_width + block_index.z;
    uint32_t i        = block_index.y * tile_size + block.thread_index().y;
    uint32_t j        = block_index.z * tile_size + block.thread_index().x;

    isect_offsets    += image_id * tile_height * tile_width;
    render_alphas   += image_id * image_height * image_width;
    last_ids        += image_id * image_height * image_width;
    v_render_colors += image_id * image_height * image_width * 3;
    v_render_alphas += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * 3;
    }
    if(masks != nullptr)
    {
        masks += image_id * tile_height * tile_width;
    }

    // when the mask is provided, do nothing and return if
    // this tile is labeled as False
    if(masks != nullptr && !masks[tile_id])
    {
        return;
    }

    const float px       = (float)j + 0.5f;
    const float py       = (float)i + 0.5f;
    // clamp this value to the last pixel
    const int32_t pix_id = min(i * image_width + j, image_width * image_height - 1);

    // keep not rasterizing threads around for reading data
    bool inside = (i < image_height && j < image_width);

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    const int64_t range_start = isect_offsets[tile_id];
    const int64_t range_end
        = (image_id == I - 1) && (tile_id == tile_width * tile_height - 1) ? n_isects : isect_offsets[tile_id + 1];
    const uint32_t block_size       = block.size();
    const int64_t num_intersections = range_end - range_start;
    const int64_t num_batches       = (num_intersections + block_size - 1) / block_size;

    extern __shared__ int s[];
    int32_t *id_batch      = (int32_t *)s;                                            // [block_size]
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[block_size]);         // [block_size]
    vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[block_size]); // [block_size]
    float *rgbs_batch      = (float *)&conic_batch[block_size];                       // [block_size * CDIM]

    // this is the T AFTER the last gaussian in this pixel
    float T_final           = 1.0f - render_alphas[pix_id];
    float T                 = T_final;
    // the contribution from gaussians behind the current one
    float buffer[3]      = {0.f};
    // index of last gaussian to contribute to this pixel
    const int32_t bin_final = inside ? last_ids[pix_id] : 0;

    // df/d_out for this pixel
    float v_render_c[3];
#    pragma unroll
    for(uint32_t k = 0; k < 3; ++k)
    {
        v_render_c[k] = v_render_colors[pix_id * 3 + k];
    }
    const float v_render_a = v_render_alphas[pix_id];

    // collect and process batches of gaussians
    // each thread loads one gaussian at a time before rasterizing
    const uint32_t tr              = block.thread_rank();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    const int32_t warp_bin_final   = cg::reduce(warp, bin_final, cg::greater<int>());
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // resync all threads before writing next batch of shared mem
        block.sync();

        // each thread fetch 1 gaussian from back to front
        // 0 index will be furthest back in batch
        // index of gaussian to load
        // batch_end_offset is relative to this tile's first intersection.
        const int64_t batch_end_offset = num_intersections - 1 - block_size * b;
        const int64_t remaining        = batch_end_offset + 1;
        const uint32_t batch_size      = static_cast<uint32_t>(remaining < block_size ? remaining : block_size);
        const int64_t idx              = range_start + batch_end_offset - tr;
        if(idx >= range_start)
        {
            int32_t g            = flatten_ids[idx]; // flatten index in [I * N] or [nnz]
            id_batch[tr]         = g;
            const vec2 xy        = means2d[g];
            const float opac     = opacities[g];
            xy_opacity_batch[tr] = {xy.x, xy.y, opac};
            conic_batch[tr]      = conics[g];
#    pragma unroll
            for(uint32_t k = 0; k < 3; ++k)
            {
                rgbs_batch[tr * 3 + k] = colors[g * 3 + k];
            }
        }
        // wait for other threads to collect the gaussians in batch
        block.sync();
        // process gaussians in the current batch for this pixel
        // 0 index is the furthest back gaussian in the batch
        const int64_t first_t64 = batch_end_offset > warp_bin_final ? batch_end_offset - warp_bin_final : 0;
        const uint32_t first_t  = first_t64 < batch_size ? static_cast<uint32_t>(first_t64) : batch_size;
        for(uint32_t t = first_t; t < batch_size; ++t)
        {
            bool valid = inside;
            if(batch_end_offset - t > bin_final)
            {
                valid = 0;
            }
            float alpha;
            float opac;
            vec2 delta;
            vec3 conic;
            float vis;

            if(valid)
            {
                conic                   = conic_batch[t];
                vec3 xy_opac            = xy_opacity_batch[t];
                opac                    = xy_opac.z;
                delta                   = {xy_opac.x - px, xy_opac.y - py};
                const GaussianWeight gw = eval_gaussian_weight(conic, delta.x, delta.y, opac);
                vis                     = gw.vis;
                alpha                   = gw.alpha;
                if(!gw.valid)
                {
                    valid = false;
                }
            }

            // if all threads are inactive in this warp, skip this loop
            if(!warp.any(valid))
            {
                continue;
            }
            float v_rgb_local[3] = {0.f};
            vec3 v_conic_local      = {0.f, 0.f, 0.f};
            vec2 v_xy_local         = {0.f, 0.f};
            vec2 v_xy_abs_local     = {0.f, 0.f};
            float v_opacity_local   = 0.f;
            // initialize everything to 0, only set if the lane is valid
            if(valid)
            {
                // compute the current T for this gaussian
                float ra         = 1.0f / fmaxf(MIN_ONE_MINUS_ALPHA, 1.0f - alpha);
                T               *= ra;
                // update v_rgb for this gaussian
                const float fac  = alpha * T;
#    pragma unroll
                for(uint32_t k = 0; k < 3; ++k)
                {
                    v_rgb_local[k] = fac * v_render_c[k];
                }
                // contribution from this pixel
                float v_alpha = 0.f;
#    pragma unroll
                for(uint32_t k = 0; k < 3; ++k)
                {
                    v_alpha += (rgbs_batch[t * 3 + k] * T - buffer[k] * ra) * v_render_c[k];
                }

                v_alpha += T_final * ra * v_render_a;
                // contribution from background pixel
                if(backgrounds != nullptr)
                {
                    float accum = 0.f;
#    pragma unroll
                    for(uint32_t k = 0; k < 3; ++k)
                    {
                        accum += backgrounds[k] * v_render_c[k];
                    }
                    v_alpha += -T_final * ra * accum;
                }

                if(opac * vis <= MAX_ALPHA)
                {
                    const float v_sigma = -opac * vis * v_alpha;
                    v_conic_local
                        = {0.5f * v_sigma * delta.x * delta.x,
                           v_sigma * delta.x * delta.y,
                           0.5f * v_sigma * delta.y * delta.y};
                    v_xy_local
                        = {v_sigma * (conic.x * delta.x + conic.y * delta.y),
                           v_sigma * (conic.y * delta.x + conic.z * delta.y)};
                    if(v_means2d_abs != nullptr)
                    {
                        v_xy_abs_local = {abs(v_xy_local.x), abs(v_xy_local.y)};
                    }
                    v_opacity_local = vis * v_alpha;
                }

#    pragma unroll
                for(uint32_t k = 0; k < 3; ++k)
                {
                    buffer[k] += rgbs_batch[t * 3 + k] * fac;
                }
            }
            warpSum(v_rgb_local, warp);
            warpSum(v_conic_local, warp);
            warpSum(v_xy_local, warp);
            if(v_means2d_abs != nullptr)
            {
                warpSum(v_xy_abs_local, warp);
            }
            warpSum(v_opacity_local, warp);
            if(warp.thread_rank() == 0)
            {
                int32_t g        = id_batch[t]; // flatten index in [I * N] or [nnz]
                float *v_rgb_ptr = (float *)(ret2) + 3 * g;
#    pragma unroll
                for(uint32_t k = 0; k < 3; ++k)
                {
                    atomicAdd_system(v_rgb_ptr + k, v_rgb_local[k]);
                }

                float *v_conic_ptr = (float *)(ret1) + 3 * g;
                atomicAdd_system(v_conic_ptr, v_conic_local.x);
                atomicAdd_system(v_conic_ptr + 1, v_conic_local.y);
                atomicAdd_system(v_conic_ptr + 2, v_conic_local.z);

                float *v_xy_ptr = (float *)(ret0) + 2 * g;
                atomicAdd_system(v_xy_ptr, v_xy_local.x);
                atomicAdd_system(v_xy_ptr + 1, v_xy_local.y);

                if(v_means2d_abs != nullptr)
                {
                    float *v_xy_abs_ptr = (float *)(v_means2d_abs) + 2 * g;
                    atomicAdd_system(v_xy_abs_ptr, v_xy_abs_local.x);
                    atomicAdd_system(v_xy_abs_ptr + 1, v_xy_abs_local.y);
                }

                atomicAdd_system(ret3 + g, v_opacity_local);
            }
        }
    }
}
