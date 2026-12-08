// Warp-collective kernels for warp.py (the 32-lane lockstep executor). One warp, 32 threads.
//
//   nvcc -ptx -O3 -arch=compute_120a --use_fast_math k/warp_kernels.cu -o k/warp_kernels.ptx
//
// The positive kernels mirror two real code bases:
//   * fa-5090 (FlashAttention on RTX 5090): the m16n8 f32 accumulator row softmax, where a row
//     of 8 columns lives in the 4 lanes of a quad and is reduced by __shfl_xor_sync 2 then 1,
//     and the online-softmax rescale exp(m_old - m_new) across two key tiles.
//   * Scacchi's backup_lane.cuh: warp_sum / warp_prod (butterfly 16..1), the f64 warp total
//     (64-bit shuffles split into two 32-bit halves), the __shfl_down_sync suffix scan with a
//     __shfl_sync lane-0 broadcast, and __ballot_sync + __popc compaction of legal actions.
// The kernels named *_bad_* are deliberately wrong fixtures: the verifier must refuse them.

#define FULL 0xffffffffu

// --- fa-5090: 4-lane sub-warp row softmax of one m16n8 f32 accumulator fragment ---------------
// lane = 4 g + t holds C[g][2t], C[g][2t+1] and C[g+8][2t], C[g+8][2t+1] (the mma.m16n8 layout).
extern "C" __global__ void fa5090_4lane_softmax(const float* __restrict__ s, float* __restrict__ p,
                                               float* __restrict__ row_max, float* __restrict__ row_sum)
{
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const float c0 = s[g * 8 + 2 * t], c1 = s[g * 8 + 2 * t + 1];
    const float c2 = s[(g + 8) * 8 + 2 * t], c3 = s[(g + 8) * 8 + 2 * t + 1];
    float m0 = fmaxf(c0, c1), m1 = fmaxf(c2, c3);
#pragma unroll
    for (int d = 2; d > 0; d >>= 1) {
        m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, d));
        m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, d));
    }
    const float e0 = expf(c0 - m0), e1 = expf(c1 - m0);
    const float e2 = expf(c2 - m1), e3 = expf(c3 - m1);
    float l0 = e0 + e1, l1 = e2 + e3;
#pragma unroll
    for (int d = 2; d > 0; d >>= 1) {
        l0 += __shfl_xor_sync(FULL, l0, d);
        l1 += __shfl_xor_sync(FULL, l1, d);
    }
    p[g * 8 + 2 * t] = e0 / l0;
    p[g * 8 + 2 * t + 1] = e1 / l0;
    p[(g + 8) * 8 + 2 * t] = e2 / l1;
    p[(g + 8) * 8 + 2 * t + 1] = e3 / l1;
    if (t == 0) {
        row_max[g] = m0;
        row_max[g + 8] = m1;
        row_sum[g] = l0;
        row_sum[g + 8] = l1;
    }
}

// fa-5090's online softmax over two key tiles s1, s2 (16 x 8 each) of the same 16 query rows:
// the running max and sum of tile 1 are rescaled by exp(m_old - m_new) when tile 2 arrives.
__device__ __forceinline__ float quad_max(float m)
{
#pragma unroll
    for (int d = 2; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, d));
    return m;
}

__device__ __forceinline__ float quad_sum(float l)
{
#pragma unroll
    for (int d = 2; d > 0; d >>= 1) l += __shfl_xor_sync(FULL, l, d);
    return l;
}

extern "C" __global__ void fa5090_online_softmax(const float* __restrict__ s1, const float* __restrict__ s2,
                                                float* __restrict__ row_max, float* __restrict__ row_sum)
{
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    float m[2], l[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = g + 8 * h;
        const float a0 = s1[r * 8 + 2 * t], a1 = s1[r * 8 + 2 * t + 1];
        const float m_old = quad_max(fmaxf(a0, a1));
        const float l_old = quad_sum(expf(a0 - m_old) + expf(a1 - m_old));
        const float b0 = s2[r * 8 + 2 * t], b1 = s2[r * 8 + 2 * t + 1];
        const float m_new = fmaxf(m_old, quad_max(fmaxf(b0, b1)));
        const float scale = expf(m_old - m_new);
        m[h] = m_new;
        l[h] = l_old * scale + quad_sum(expf(b0 - m_new) + expf(b1 - m_new));
    }
    if (t == 0) {
        row_max[g] = m[0];
        row_max[g + 8] = m[1];
        row_sum[g] = l[0];
        row_sum[g + 8] = l[1];
    }
}

// --- Scacchi warp_sum / warp_prod: the 5-step butterfly ----------------------------------------
extern "C" __global__ void warp_sum_f32(const float* __restrict__ x, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    float v = x[lane];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(FULL, v, d);
    out[lane] = v;
}

// Scacchi stage 2's total: a double reduced across the warp, each shuffle two 32-bit halves.
extern "C" __global__ void warp_sum_f64(const double* __restrict__ x, double* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    double v = x[lane];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(FULL, v, d);
    out[lane] = v;
}

extern "C" __global__ void warp_prod_f32(const float* __restrict__ x, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    float v = x[lane];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v *= __shfl_xor_sync(FULL, v, d);
    out[lane] = v;
}

// Scacchi stage 4: suffix sums by __shfl_down_sync, then lane 0's value (the total) broadcast.
extern "C" __global__ void warp_suffix_sum(const float* __restrict__ x, float* __restrict__ suffix,
                                          float* __restrict__ total)
{
    const int lane = threadIdx.x & 31;
    float v = x[lane];
#pragma unroll
    for (int dd = 1; dd < 32; dd <<= 1) {
        const float u = __shfl_down_sync(FULL, v, dd);
        v += (lane + dd < 32) ? u : 0.f;
    }
    suffix[lane] = v;
    total[lane] = __shfl_sync(FULL, v, 0);
}

// Scacchi stage 0: legal actions (inv[a] == 0) compacted by __ballot_sync + __popc into a
// shared list, then (after __syncwarp) every lane below the count reads its slot.
extern "C" __global__ void ballot_compact(const unsigned char* __restrict__ inv, const float* __restrict__ x,
                                         int* __restrict__ idx, float* __restrict__ val, int* __restrict__ count)
{
    __shared__ int vlist[32];
    const int lane = threadIdx.x & 31;
    const bool ok = inv[lane] == 0;
    const unsigned m = __ballot_sync(FULL, ok);
    if (ok) vlist[__popc(m & ((1u << lane) - 1u))] = lane;
    const int nv = __popc(m);
    __syncwarp();
    if (lane < nv) {
        const int a = vlist[lane];
        idx[lane] = a;
        val[lane] = x[a];
    }
    if (lane == 0) count[0] = nv;
}

// --- wrong fixtures ----------------------------------------------------------------------------
// The butterfly without its last step (delta 1): each lane holds the sum of 16 of the 32 values.
extern "C" __global__ void warp_sum_bad_drop(const float* __restrict__ x, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    float v = x[lane];
#pragma unroll
    for (int d = 16; d > 1; d >>= 1) v += __shfl_xor_sync(FULL, v, d);
    out[lane] = v;
}

// Only the lower half-warp reaches the shuffle (the full mask names lanes that never arrive).
extern "C" __global__ void warp_sum_bad_divergent(const float* __restrict__ x, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    float v = x[lane];
    if (lane < 16) v += __shfl_xor_sync(FULL, v, 1);
    out[lane] = v;
}

// A partial member mask: the low 16 lanes only.
extern "C" __global__ void warp_sum_bad_mask(const float* __restrict__ x, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31;
    float v = x[lane];
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffu, v, d);
    out[lane] = v;
}
