// gsplat gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu @ 512d366b67073d77ca099ede742683c165dfc23b,
// lines 41-299 (gsplat::rasterize_to_pixels_3dgs_fwd_kernel), as launched by
// launch_rasterize_to_pixels_3dgs_fwd_kernel (same file, lines 301-418), instantiated for
//   CDIM = 3, TILE_SIZE = 4, CTA_SIZE = 16 (tile_size == 4 -> launch_variant<4, 16>; PIXELS_PER_THREAD = 1),
//   fp32, non-packed (means2d [I, N, 2]), backgrounds given, masks = None (nullptr), block_offset = 0.
// Helpers inlined from the same commit: gsplat/cuda/csrc/RasterizeToPixels3DGSDevice.cuh lines 37-55
// (GaussianWeight, eval_gaussian_weight) and gsplat/cuda/include/Common.h lines 64-65 (vec2, vec3) and
// 97-106 (ALPHA_THRESHOLD, MAX_ALPHA, TRANSMITTANCE_THRESHOLD). See NOTES.md for every change.
//
// Buffers (spec names): means2d [I*N = 8, 2], conics [8, 3], colors [8, 3], opacities [8],
// backgrounds [I = 2, 3], isect_offsets [2, 2, 2] int64, flatten_ids [20] int32;
// ret0 = render_colors [2, 5, 6, 3], ret1 = render_alphas [2, 5, 6, 1]; last_ids [2, 5, 6] int32 (private:
// not in the spec, Lemma has no integer outputs).
// lemma: shape means2d 8 2
// lemma: shape conics 8 3
// lemma: shape colors 8 3
// lemma: shape opacities 8
// lemma: shape backgrounds 2 3
// lemma: shape isect_offsets 2 2 2
// lemma: shape flatten_ids 20
// lemma: shape ret0 2 5 6 3
// lemma: shape ret1 2 5 6 1
// lemma: shape last_ids 2 5 6
// lemma: launch rasterize_to_pixels_3dgs_fwd_kernel grid 8 block 16
//
// Upstream launch: grid {n_tiles = I * grid_h * grid_w = 2 * 2 * 2 = 8, 1, 1}, threads {CTA_SIZE = 16, 1, 1},
// dynamic shared memory shmem_size = CTA_SIZE * (sizeof(int32_t) + sizeof(vec3) + sizeof(vec3)) = 16 * 28 = 448
// bytes (the lemma launch line has no field for dynamic shared memory).

// ---------------------------------------------------------------------------------------------------
// Port scaffolding (NOTES.md, NVRTC): no host headers; fixed-width integers are typedefs. __launch_bounds__,
// __expf, min, __syncwarp and __syncthreads_count are NVRTC builtins and are not declared here.
// ---------------------------------------------------------------------------------------------------
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
// __builtin_ctz is a GCC builtin that NVRTC does not have; the kernel calls it once, on a constant
// (TILE_SHIFT = __builtin_ctz(4)). Same meaning (count of trailing zero bits, argument not zero).
__device__ constexpr int __builtin_ctz(unsigned int x) {
  int n = 0;
  while ((x & 1u) == 0u) {
    x >>= 1;
    ++n;
  }
  return n;
}
// GLM (glm/detail/type_vec2.hpp, type_vec3.hpp): data members only (GLM is not in the CUDA toolkit; the
// kernel reads only the .x .y .z members of vec2 and vec3)
namespace glm {
template <int L, typename T> struct vec;
template <> struct vec<2, float> { float x, y; };
template <> struct vec<3, float> { float x, y, z; };
}  // namespace glm

// --- gsplat/cuda/include/Common.h lines 64-65
using vec2   = glm::vec<2, float>;
using vec3   = glm::vec<3, float>;

// --- gsplat/cuda/include/Common.h lines 97-106
#define ALPHA_THRESHOLD         (1.f / 255.f)
// GAUSSIAN_EXTEND determines where the gaussian is truncated in standard deviations."
#define GAUSSIAN_EXTEND         3.33f
// MAX_ALPHA and TRANSMITTANCE_THRESHOLD are chosen so that the equivalent of
// a maximal opacity Gaussian has to be rasterized twice to reach the threshold,
// without getting the transmittance too small for numerical stability of
// the backward pass.
// i.e. TRANSMITTANCE_THRESHOLD = (1 - MAX_ALPHA)^2
#define MAX_ALPHA               0.99f
#define TRANSMITTANCE_THRESHOLD 1e-4f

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

// --- gsplat/cuda/csrc/RasterizeToPixels3DGSSerialBatchFwd.cu lines 41-299,
// rasterize_to_pixels_3dgs_fwd_kernel<CDIM = 3, TILE_SIZE = 4, CTA_SIZE = 16>
__global__ void __launch_bounds__(16) rasterize_to_pixels_3dgs_fwd_kernel(
    const vec2 *__restrict__ means2d,      // [I, N, 2] or [nnz, 2]
    const vec3 *__restrict__ conics,       // [I, N, 3] or [nnz, 3]
    const float *__restrict__ colors,      // [I, N, CDIM] or [nnz, CDIM]
    const float *__restrict__ opacities,   // [I, N] or [nnz]
    const float *__restrict__ backgrounds, // [I, CDIM]
    const int64_t *__restrict__ isect_offsets, // [I, tile_height, tile_width]
    const int32_t *__restrict__ flatten_ids,   // [n_isects]
    float *__restrict__ ret0,                  // [I, image_height, image_width, CDIM]
    float *__restrict__ ret1,                  // [I, image_height, image_width, 1]
    int32_t *__restrict__ last_ids             // [I, image_height, image_width]
)
{
    const uint32_t N = 4;
    const int64_t n_isects = 20;
    const bool packed = false;
    const bool *__restrict__ masks = nullptr; // [I, tile_height, tile_width]
    const uint32_t image_width = 6;
    const uint32_t image_height = 5;
    const uint32_t I = 2;
    const uint32_t tile_width = 2;
    const uint32_t tile_height = 2;
    const uint32_t block_offset = 0;

    constexpr uint32_t BATCH_SIZE = 16;
    constexpr uint32_t PIXELS_PER_THREAD
        = 4 * 4 / 16; // (TILE, CTA) = (16,64)->4, (8,32)->2, (4,16)->1
    constexpr uint32_t ROW_STRIDE = 16 / 4;
    constexpr uint32_t TILE_MASK  = 4 - 1;
    constexpr uint32_t TILE_SHIFT = __builtin_ctz(4);
    constexpr uint32_t ALL_DONE   = (1u << PIXELS_PER_THREAD) - 1u;
    static_assert(
        (4 & (4 - 1)) == 0, "TILE_SIZE must be a power of 2 (TILE_MASK/TILE_SHIFT rely on this)"
    );
    static_assert(PIXELS_PER_THREAD > 0, "PIXELS_PER_THREAD == 0 - CTA_SIZE must not exceed TILE_SIZE * TILE_SIZE");

    const uint32_t linear_block_index = blockIdx.x + block_offset;
    const uint32_t tiles_per_image    = tile_width * tile_height;
    const int32_t image_id            = linear_block_index / tiles_per_image;
    const uint32_t tile_linear        = linear_block_index % tiles_per_image;
    const uint32_t grid_width         = tile_width;
    const uint32_t grid_height        = tile_height;

    const uint32_t tile_x = tile_linear % grid_width;
    const uint32_t tile_y = tile_linear / grid_width;
    const int32_t tile_id = tile_y * grid_width + tile_x;

    const uint32_t tid      = threadIdx.x;
    const uint32_t thread_x = tid & TILE_MASK;   // X & 0xF(15) == X % 16
    const uint32_t thread_y = tid >> TILE_SHIFT; // X >> 4 == X / 16

    isect_offsets += image_id * grid_height * grid_width;
    ret0 += image_id * image_height * image_width * 3;
    ret1 += image_id * image_height * image_width;
    last_ids      += image_id * image_height * image_width;
    if(backgrounds != nullptr)
    {
        backgrounds += image_id * 3;
    }
    if(masks != nullptr)
    {
        masks += image_id * grid_height * grid_width;
    }

    // X can be computed easily. Y needs to process 4 different pixel positions.
    // Also adjust pixel coordinates from top left corner to center.
    const uint32_t out_x = tile_x * 4 + thread_x;
    const float px       = (float)out_x + 0.5f;

    uint32_t out_y[PIXELS_PER_THREAD];
    float py[PIXELS_PER_THREAD];
    int32_t pix_id[PIXELS_PER_THREAD];
#    pragma unroll
    for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
    {
        out_y[p]  = tile_y * 4 + thread_y + p * ROW_STRIDE;
        py[p]     = (float)out_y[p] + 0.5f;
        pix_id[p] = (int32_t)(out_y[p] * image_width + out_x);
    }

    // Evaluate other early exist criteria. We can't directly OOB return
    // because __syncthreads_count evaluates predicates for all threads
    // in the block and will block until all threads have evaluated the
    // predicate.
    uint32_t done_mask = (out_x >= image_width) ? ALL_DONE : 0;
#    pragma unroll
    for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
    {
        if(out_y[p] >= image_height)
        {
            done_mask |= (1u << p);
        }
    }

    // when this tile is masked off (masks[tile_id] == False), write the
    // background color and zero every other per-pixel output, then return —
    // so no output buffer is left uninitialized. Check each pixel
    // individually: a single thread can straddle the image boundary when the
    // tile is partially clipped, so some of its pixels may be in-bounds while
    // others are OOB.
    if(masks != nullptr && !masks[tile_id])
    {
#    pragma unroll
        for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
        {
            if(done_mask & (1u << p))
            {
                continue; // this pixel is OOB, skip
            }
#    pragma unroll
            for(uint32_t k = 0; k < 3; ++k)
            {
                ret0[pix_id[p] * 3 + k] = backgrounds == nullptr ? 0.0f : backgrounds[k];
            }
            ret1[pix_id[p]] = 0.0f;
            last_ids[pix_id[p]]      = 0;
        }
        return;
    }

    // have all threads in tile process the same gaussians in batches
    // first collect gaussians between range.x and range.y in batches
    // which gaussians to look through in this tile
    const int64_t range_start = isect_offsets[tile_id];
    const int64_t range_end   = (image_id == (int32_t)I - 1) && (tile_id == (int32_t)(grid_width * grid_height) - 1)
                                  ? n_isects
                                  : isect_offsets[tile_id + 1];
    const int64_t num_batches = (range_end - range_start + BATCH_SIZE - 1) / BATCH_SIZE;

    extern __shared__ int s[];
    int32_t *id_batch      = (int32_t *)s;                                            // [BATCH_SIZE]
    vec3 *xy_opacity_batch = reinterpret_cast<vec3 *>(&id_batch[BATCH_SIZE]);         // [BATCH_SIZE]
    vec3 *conic_batch      = reinterpret_cast<vec3 *>(&xy_opacity_batch[BATCH_SIZE]); // [BATCH_SIZE]

    // current visibility left to render
    // transmittance is gonna be used in the backward pass which requires a high
    // numerical precision so we use double for it. However double make bwd 1.5x
    // slower so we stick with float for now.
    float T[PIXELS_PER_THREAD];
#    pragma unroll
    for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
    {
        T[p] = 1.0f;
    }
    // Tile-relative offset of the most recent intersection to contribute.
    int32_t last_intersection_offset[PIXELS_PER_THREAD] = {0};
    // result of the rendering for each pixel
    float pix_out[PIXELS_PER_THREAD][3]              = {0.f};

    // unroll 1: keep the outer batch loop rolled, unrolling it would inflate
    // register pressure (and icache pressure for long loops) without helping
    // throughput here. The inner per-pixel and per-CDIM loops below are also
    // unrolled.
#    pragma unroll 1
    for(int64_t b = 0; b < num_batches; ++b)
    {
        // each thread fetch 1 gaussian from front to back
        const int64_t batch_offset = BATCH_SIZE * b;
        const int64_t batch_start  = range_start + batch_offset;
        const int64_t idx          = batch_start + tid; // index of gaussian to load
        if(idx < range_end)
        {
            const int32_t g       = flatten_ids[idx]; // flatten index in [I * N] or [nnz]
            id_batch[tid]         = g;
            const vec2 xy         = means2d[g];
            const float opac      = opacities[g];
            xy_opacity_batch[tid] = {xy.x, xy.y, opac};
            conic_batch[tid]      = conics[g];
        }

        // wait for other threads to collect the gaussians in batch. A CTA
        // with <= 32 threads is a single warp, so a warp-level sync suffices.
        {
            __syncwarp();
        }

        // process gaussians in the current batch
        const int64_t remaining   = range_end - batch_start;
        const uint32_t batch_size = static_cast<uint32_t>(remaining < BATCH_SIZE ? remaining : BATCH_SIZE);
        for(uint32_t t = 0; (t < batch_size) && (done_mask != ALL_DONE); ++t)
        {
            const vec3 conic   = conic_batch[t];
            const vec3 xy_opac = xy_opacity_batch[t];
            const float opac   = xy_opac.z;
            const float dx     = xy_opac.x - px;

#    pragma unroll
            for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
            {
                if(done_mask & (1u << p))
                {
                    continue;
                }

                const float dy          = xy_opac.y - py[p];
                const GaussianWeight gw = eval_gaussian_weight(conic, dx, dy, opac);
                if(!gw.valid)
                {
                    continue;
                }
                const float alpha = gw.alpha;

                const float next_T = T[p] * (1.0f - alpha);
                if(next_T <= TRANSMITTANCE_THRESHOLD)
                { // this pixel is done: exclusive
                    done_mask |= (1u << p);
                    continue;
                }

                const int32_t g    = id_batch[t];
                const float vis    = alpha * T[p];
                const float *c_ptr = colors + g * 3;
#    pragma unroll
                for(uint32_t k = 0; k < 3; ++k)
                {
                    pix_out[p][k] += c_ptr[k] * vis;
                }
                last_intersection_offset[p] = static_cast<int32_t>(batch_offset + t);
                T[p]                        = next_T;
            }
        }

        // resync all threads before beginning next batch
        // end early if entire tile is done
        if(__syncthreads_count(done_mask == ALL_DONE) >= BATCH_SIZE)
        {
            break;
        }
    }

    if(out_x < image_width)
    {
#    pragma unroll
        for(uint32_t p = 0; p < PIXELS_PER_THREAD; ++p)
        {
            if(out_y[p] < image_height)
            {
                // Here T is the transmittance AFTER the last gaussian in this pixel.
                // We (should) store double precision as T would be used in backward
                // pass and it can be very small and causing large diff in gradients
                // with float32. However, double precision makes the backward pass 1.5x
                // slower so we stick with float for now.
                ret1[pix_id[p]] = 1.0f - T[p];
#    pragma unroll
                for(uint32_t k = 0; k < 3; ++k)
                {
                    ret0[pix_id[p] * 3 + k]
                        = backgrounds == nullptr ? pix_out[p][k] : (pix_out[p][k] + T[p] * backgrounds[k]);
                }
                last_ids[pix_id[p]] = last_intersection_offset[p];
            }
        }
    }
}
