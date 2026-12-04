// Attention of one Granite block over a 24-token prompt, and the scores its router gives
// the 32 experts for every token, with the experts it chooses. 9 launches.
// Private buffers named after tensors of spec.lm hold exactly those tensors.

// lemma: shape sq1 24 32
// lemma: shape t6 24 1024

// The first norm, one block per token: 32 lanes each add 32 squares, then every lane scales its element.
// lemma: launch norm1 grid 24 block 1024
__global__ void norm1(float* t6, const float* x, const float* layer_ln1) {
    __shared__ float sq1[32];
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (i < 32) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += x[t * 1024 + i * 32 + r] * x[t * 1024 + i * 32 + r];
        sq1[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 32; c++) total += sq1[c];
    t6[t * 1024 + i] = x[t * 1024 + i] / sqrtf(total * 0.0009765625f + 9.99999997e-07f) * layer_ln1[i];
}

// lemma: shape pq 1024 24 128
// lemma: shape pk 512 24 128
// lemma: shape pv 512 24 128
// lemma: shape t17 24 8 2 64
// lemma: shape t10 24 8 64
// lemma: shape t8 24 8 64

// Queries, keys and values. One block per output column, so its weight row is read from
// memory once. Lane r takes every 128th term of the row for each of the 24 tokens, so the
// 128 lanes read 128 neighbouring weights at each step; then 24 lanes each add the 128
// partial sums of one token.
// lemma: launch project grid 1024 block 128
__global__ void project(float* t17, float* t10, float* t8, const float* t6,
                        const float* layer_q_weight, const float* layer_k_weight, const float* layer_v_weight) {
    __shared__ float pq[3072];
    __shared__ float pk[3072];
    __shared__ float pv[3072];
    int o = blockIdx.x;
    int r = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float s = 0.0f;
        for (int c = 0; c < 8; c++) s += layer_q_weight[o * 1024 + c * 128 + r] * t6[t * 1024 + c * 128 + r];
        pq[t * 128 + r] = s;
    }
    if (o < 512) {
        for (int t = 0; t < 24; t++) {
            float sk = 0.0f;
            float sv = 0.0f;
            for (int c = 0; c < 8; c++) {
                sk += layer_k_weight[o * 1024 + c * 128 + r] * t6[t * 1024 + c * 128 + r];
                sv += layer_v_weight[o * 1024 + c * 128 + r] * t6[t * 1024 + c * 128 + r];
            }
            pk[t * 128 + r] = sk;
            pv[t * 128 + r] = sv;
        }
    }
    __syncthreads();
    if (r < 24) {
        float q = 0.0f;
        for (int p = 0; p < 128; p++) q += pq[r * 128 + p];
        t17[r * 1024 + o] = q;
        if (o < 512) {
            float sk = 0.0f;
            float sv = 0.0f;
            for (int p = 0; p < 128; p++) {
                sk += pk[r * 128 + p];
                sv += pv[r * 128 + p];
            }
            t10[r * 512 + o] = sk;
            t8[r * 512 + o] = sv;
        }
    }
}

// lemma: shape t29 24 8 2 32
// lemma: shape t22 24 8 2 32
// lemma: shape t26 24 8 32
// lemma: shape t15 24 8 32

// Rotary positions: turn the two halves of every query and key by the angles of its token.
// lemma: launch rotate grid 48 block 256
__global__ void rotate(float* t29, float* t22, float* t26, float* t15,
                       const float* t17, const float* t10, const float* cos, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 512;
    int d = i % 32;
    float a = t17[(i / 32) * 64 + d];
    float b = t17[(i / 32) * 64 + d + 32];
    t29[i] = a * cos[t * 32 + d] - b * sin[t * 32 + d];
    t22[i] = b * cos[t * 32 + d] + a * sin[t * 32 + d];
    if (i < 6144) {
        int tk = i / 256;
        float ka = t10[(i / 32) * 64 + d];
        float kb = t10[(i / 32) * 64 + d + 32];
        t26[i] = ka * cos[tk * 32 + d] - kb * sin[tk * 32 + d];
        t15[i] = kb * cos[tk * 32 + d] + ka * sin[tk * 32 + d];
    }
}

// lemma: shape t33 8 2 24 24
// lemma: shape t34 8 2 24 1
// lemma: shape t36 8 2 24 24
// lemma: shape t37 8 2 24 1
// lemma: shape t38 8 2 24 24

// Attention weights. One block per (head, query token): score the 24 keys, then softmax.
// lemma: launch attend grid 384 block 32
__global__ void attend(float* t38, const float* t29, const float* t22, const float* t26, const float* t15,
                       const float* mask) {
    __shared__ float t33[24];
    __shared__ float t34[1];
    __shared__ float t36[24];
    __shared__ float t37[1];
    int h = blockIdx.x / 24;
    int g = blockIdx.x / 48;
    int t = blockIdx.x % 24;
    int s = threadIdx.x;
    if (s < 24) {
        float sa = 0.0f;
        float sb = 0.0f;
        for (int d = 0; d < 32; d++) {
            sa += t29[(t * 16 + h) * 32 + d] * t26[(s * 8 + g) * 32 + d];
            sb += t22[(t * 16 + h) * 32 + d] * t15[(s * 8 + g) * 32 + d];
        }
        t33[s] = (sa + sb) * 0.015625f + mask[t * 24 + s];
    }
    __syncthreads();
    if (s < 1) {
        float m = t33[0];
        for (int p = 0; p < 24; p++) m = fmaxf(m, t33[p]);
        t34[0] = m;
    }
    __syncthreads();
    if (s < 24) {
        t36[s] = expf(t33[s] - t34[0]);
    }
    __syncthreads();
    if (s < 1) {
        float total = 0.0f;
        for (int p = 0; p < 24; p++) total += t36[p];
        t37[0] = total;
    }
    __syncthreads();
    if (s < 24) {
        t38[blockIdx.x * 24 + s] = t36[s] / t37[0];
    }
}

// lemma: shape t40 24 1024

// Mix the values of the 24 tokens with those weights.
// lemma: launch mix grid 96 block 256
__global__ void mix(float* t40, const float* t38, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 1024;
    int g = (i / 128) % 8;
    int r = (i / 64) % 2;
    int d = i % 64;
    float v = 0.0f;
    for (int s = 0; s < 24; s++) v += t38[((g * 2 + r) * 24 + t) * 24 + s] * t8[(s * 8 + g) * 64 + d];
    t40[i] = v;
}

// lemma: shape po 1024 24 128

// The attention output, scaled, and its residual, one block per column as in project.
// lemma: launch attention_out grid 1024 block 128
__global__ void attention_out(float* ret0, const float* t40, const float* layer_o_weight, const float* x) {
    __shared__ float po[3072];
    int o = blockIdx.x;
    int r = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float s = 0.0f;
        for (int c = 0; c < 8; c++) s += layer_o_weight[o * 1024 + c * 128 + r] * t40[t * 1024 + c * 128 + r];
        po[t * 128 + r] = s;
    }
    __syncthreads();
    if (r < 24) {
        float total = 0.0f;
        for (int p = 0; p < 128; p++) total += po[r * 128 + p];
        ret0[r * 1024 + o] = x[r * 1024 + o] + total * 0.219999999f;
    }
}

// lemma: shape sq2 24 32

// The second norm, which is what the experts read.
// lemma: launch norm2 grid 24 block 1024
__global__ void norm2(float* ret1, const float* ret0, const float* layer_ln2) {
    __shared__ float sq2[32];
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (i < 32) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += ret0[t * 1024 + i * 32 + r] * ret0[t * 1024 + i * 32 + r];
        sq2[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 32; c++) total += sq2[c];
    ret1[t * 1024 + i] = ret0[t * 1024 + i] / sqrtf(total * 0.0009765625f + 9.99999997e-07f) * layer_ln2[i];
}

// lemma: shape pr 24 32 32

// The router: one block per (token, expert). Lane r takes every 32nd term of the score,
// then lane 0 adds the 32 partial sums.
// lemma: launch route grid 768 block 32
__global__ void route(float* ret2, const float* ret1, const float* layer_router) {
    __shared__ float pr[32];
    int t = blockIdx.x / 32;
    int e = blockIdx.x % 32;
    int r = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 32; c++) s += layer_router[e * 1024 + c * 32 + r] * ret1[t * 1024 + c * 32 + r];
    pr[r] = s;
    __syncthreads();
    if (r < 1) {
        float whole = 0.0f;
        for (int p = 0; p < 32; p++) whole += pr[p];
        ret2[blockIdx.x] = whole;
    }
}

// lemma: shape t60 24 32

// The experts every token runs, one block per token: the numbers of the 8 with the highest scores, highest
// first. An expert comes after every expert that scores higher, and after the lower-numbered
// ones that score the same. So its rank is a count, and the j-th chosen expert is the one
// whose rank is j. The numbers come out as numbers; the runtime reads them as indices.
// lemma: launch choose grid 24 block 32
__global__ void choose(float* ret3, const float* ret2, const float* layer_before, const float* layer_number,
                       const float* layer_place) {
    __shared__ float t60[32];
    int t = blockIdx.x;
    int e = threadIdx.x;
    float rank = 0.0f;
    for (int f = 0; f < 32; f++) {
        float higher = ret2[t * 32 + f] - ret2[t * 32 + e] > 0.0f ? 1.0f : 0.0f;
        float lower = ret2[t * 32 + e] - ret2[t * 32 + f] > 0.0f ? 1.0f : 0.0f;
        rank += higher + (1.0f - higher - lower) * layer_before[e * 32 + f];
    }
    t60[e] = rank;
    __syncthreads();
    if (e < 8) {
        float number = 0.0f;
        for (int f = 0; f < 32; f++) {
            float away = t60[f] - layer_place[e];
            float here = 0.5f - (away > 0.0f ? away : 0.0f) - (-away > 0.0f ? -away : 0.0f) > 0.0f ? 1.0f : 0.0f;
            number += here * layer_number[f];
        }
        ret3[t * 8 + e] = number;
    }
}
