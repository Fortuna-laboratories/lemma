// Attention of one Granite block for one arriving token, against a cache of 128 rows, and
// the scores its router gives the 32 experts, and the experts it chooses. 8 launches.
// Private buffers named after tensors of spec.lm hold exactly those tensors.

// lemma: shape sq1 32
// lemma: shape t6 1 1024

// The first norm: 32 lanes each add 32 squares, then every lane scales its own element.
// lemma: launch norm1 grid 1 block 1024
__global__ void norm1(float* t6, const float* x, const float* layer_ln1) {
    __shared__ float sq1[32];
    int i = threadIdx.x;
    if (i < 32) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += x[i * 32 + r] * x[i * 32 + r];
        sq1[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 32; c++) total += sq1[c];
    t6[i] = x[i] / sqrtf(total * 0.0009765625f + 9.99999997e-07f) * layer_ln1[i];
}

// lemma: shape pq 1024 32
// lemma: shape pk 512 32
// lemma: shape pv 512 32
// lemma: shape t21 1 8 2 64
// lemma: shape t12 1 8 64
// lemma: shape t8 1 8 64

// Queries, keys and values. One block per output row. Lane r takes every 32nd term of the
// row dot product, so the 32 lanes read 32 neighbouring weights at each step; then lane 0
// adds the 32 partial sums.
// lemma: launch project grid 1024 block 32
__global__ void project(float* t21, float* t12, float* t8, const float* t6,
                        const float* layer_q_weight, const float* layer_k_weight, const float* layer_v_weight) {
    __shared__ float pq[32];
    __shared__ float pk[32];
    __shared__ float pv[32];
    int o = blockIdx.x;
    int r = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 32; c++) s += layer_q_weight[o * 1024 + c * 32 + r] * t6[c * 32 + r];
    pq[r] = s;
    if (o < 512) {
        float sk = 0.0f;
        float sv = 0.0f;
        for (int c = 0; c < 32; c++) {
            sk += layer_k_weight[o * 1024 + c * 32 + r] * t6[c * 32 + r];
            sv += layer_v_weight[o * 1024 + c * 32 + r] * t6[c * 32 + r];
        }
        pk[r] = sk;
        pv[r] = sv;
    }
    __syncthreads();
    if (r < 1) {
        float q = 0.0f;
        for (int p = 0; p < 32; p++) q += pq[p];
        t21[o] = q;
        if (o < 512) {
            float sk = 0.0f;
            float sv = 0.0f;
            for (int p = 0; p < 32; p++) {
                sk += pk[p];
                sv += pv[p];
            }
            t12[o] = sk;
            t8[o] = sv;
        }
    }
}

// lemma: shape t35 1 8 2 32
// lemma: shape t26 1 8 2 32

// Rotate the new key and the queries by the angles of this position, and write the cache
// row: one thread per cache element, each working out the rotated value it may need.
// lemma: launch write_cache grid 256 block 256
__global__ void write_cache(float* ret4, float* ret5, float* ret6, float* t35, float* t26,
                            const float* t21, const float* t12, const float* t8,
                            const float* cos, const float* sin, const float* slot,
                            const float* keys_a, const float* keys_b, const float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret6[i] = values[i] + slot[i / 512] * (t8[i % 512] - values[i]);
    if (i < 32768) {
        int g = (i / 32) % 8;
        int d = i % 32;
        float a = t12[g * 64 + d];
        float b = t12[g * 64 + d + 32];
        ret4[i] = keys_a[i] + slot[i / 256] * ((a * cos[d] - b * sin[d]) - keys_a[i]);
        ret5[i] = keys_b[i] + slot[i / 256] * ((b * cos[d] + a * sin[d]) - keys_b[i]);
    }
    if (i < 512) {
        int h = i / 32;
        int d = i % 32;
        float a = t21[h * 64 + d];
        float b = t21[h * 64 + d + 32];
        t35[i] = a * cos[d] - b * sin[d];
        t26[i] = b * cos[d] + a * sin[d];
    }
}

// lemma: shape t39 8 2 1 128
// lemma: shape t40 8 2 1 1
// lemma: shape t42 8 2 1 128
// lemma: shape ps 8 2 8
// lemma: shape t44 8 2 1 128

// Attention weights, one block per head: a lane scores one cached row, then the softmax,
// its sum taken as 8 partial sums of 16 terms.
// lemma: launch attend grid 16 block 128
__global__ void attend(float* t44, const float* t35, const float* t26,
                       const float* ret4, const float* ret5, const float* mask) {
    __shared__ float t39[128];
    __shared__ float t40[1];
    __shared__ float t42[128];
    __shared__ float ps[8];
    int h = blockIdx.x;
    int g = blockIdx.x / 2;
    int s = threadIdx.x;
    float sa = 0.0f;
    float sb = 0.0f;
    for (int d = 0; d < 32; d++) {
        sa += t35[h * 32 + d] * ret4[(s * 8 + g) * 32 + d];
        sb += t26[h * 32 + d] * ret5[(s * 8 + g) * 32 + d];
    }
    t39[s] = (sa + sb) * 0.015625f + mask[s];
    __syncthreads();
    if (s < 1) {
        float m = t39[0];
        for (int p = 0; p < 128; p++) m = fmaxf(m, t39[p]);
        t40[0] = m;
    }
    __syncthreads();
    t42[s] = expf(t39[s] - t40[0]);
    __syncthreads();
    if (s < 8) {
        float part = 0.0f;
        for (int r = 0; r < 16; r++) part += t42[s * 16 + r];
        ps[s] = part;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 8; c++) total += ps[c];
    t44[h * 128 + s] = t42[s] / total;
}

// lemma: shape pm 8 2 64 8
// lemma: shape t46 1 1024

// Mix the cached values with those weights, one block per head: 8 lanes of 16 terms for
// each of its 64 outputs.
// lemma: launch mix grid 16 block 512
__global__ void mix(float* t46, const float* t44, const float* ret6) {
    __shared__ float pm[512];
    int g = blockIdx.x / 2;
    int r = blockIdx.x % 2;
    int d = threadIdx.x / 8;
    int c = threadIdx.x % 8;
    float v = 0.0f;
    for (int q = 0; q < 16; q++) v += t44[(g * 2 + r) * 128 + c * 16 + q] * ret6[((c * 16 + q) * 8 + g) * 64 + d];
    pm[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 64) {
        float total = 0.0f;
        for (int p = 0; p < 8; p++) total += pm[threadIdx.x * 8 + p];
        t46[blockIdx.x * 64 + threadIdx.x] = total;
    }
}

// lemma: shape po 1024 32

// The attention output, scaled, and its residual, read the same way as the projections.
// lemma: launch attention_out grid 1024 block 32
__global__ void attention_out(float* ret0, const float* t46, const float* layer_o_weight, const float* x) {
    __shared__ float po[32];
    int o = blockIdx.x;
    int r = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 32; c++) s += layer_o_weight[o * 1024 + c * 32 + r] * t46[c * 32 + r];
    po[r] = s;
    __syncthreads();
    if (r < 1) {
        float total = 0.0f;
        for (int p = 0; p < 32; p++) total += po[p];
        ret0[o] = x[o] + total * 0.219999999f;
    }
}

// lemma: shape sq2 32
// lemma: shape pr 32 32

// The second norm, which is what the experts read, and the router: thread (e, r) takes
// every 32nd term of the score of expert e, then 32 lanes add the partial sums of one each.
// lemma: launch route grid 1 block 1024
__global__ void route(float* ret1, float* ret2, const float* ret0, const float* layer_ln2, const float* layer_router) {
    __shared__ float sq2[32];
    __shared__ float pr[1024];
    int i = threadIdx.x;
    if (i < 32) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += ret0[i * 32 + r] * ret0[i * 32 + r];
        sq2[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 32; c++) total += sq2[c];
    ret1[i] = ret0[i] / sqrtf(total * 0.0009765625f + 9.99999997e-07f) * layer_ln2[i];
    __syncthreads();
    int e = threadIdx.x / 32;
    int r = threadIdx.x % 32;
    float score = 0.0f;
    for (int c = 0; c < 32; c++) score += layer_router[e * 1024 + c * 32 + r] * ret1[c * 32 + r];
    pr[threadIdx.x] = score;
    __syncthreads();
    if (i < 32) {
        float whole = 0.0f;
        for (int p = 0; p < 32; p++) whole += pr[i * 32 + p];
        ret2[i] = whole;
    }
}

// lemma: shape t66 1 32

// The experts this token runs: the numbers of the 8 with the highest scores, highest
// first. An expert comes after every expert that scores higher, and after the lower-numbered
// ones that score the same. So its rank is a count, and the j-th chosen expert is the one
// whose rank is j. The numbers come out as numbers; the runtime reads them as indices.
// lemma: launch choose grid 1 block 32
__global__ void choose(float* ret3, const float* ret2, const float* layer_before, const float* layer_number,
                       const float* layer_place) {
    __shared__ float t66[32];
    int e = threadIdx.x;
    float rank = 0.0f;
    for (int f = 0; f < 32; f++) {
        float higher = ret2[f] - ret2[e] > 0.0f ? 1.0f : 0.0f;
        float lower = ret2[e] - ret2[f] > 0.0f ? 1.0f : 0.0f;
        rank += higher + (1.0f - higher - lower) * layer_before[e * 32 + f];
    }
    t66[e] = rank;
    __syncthreads();
    if (e < 8) {
        float number = 0.0f;
        for (int f = 0; f < 32; f++) {
            float away = t66[f] - layer_place[e];
            float here = 0.5f - (away > 0.0f ? away : 0.0f) - (-away > 0.0f ? -away : 0.0f) > 0.0f ? 1.0f : 0.0f;
            number += here * layer_number[f];
        }
        ret3[e] = number;
    }
}
