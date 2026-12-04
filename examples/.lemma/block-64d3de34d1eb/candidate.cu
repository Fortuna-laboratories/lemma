// One Qwen2.5-0.5B block over a 24-token prompt, in 10 launches.
// Private buffers named after tensors of spec.lm hold exactly those tensors.

// lemma: shape sq1 24 28
// lemma: shape t6 24 896

// The first norm, one block per token: 28 lanes each add 32 squares, then every lane scales its element.
// lemma: launch norm1 grid 24 block 896
__global__ void norm1(float* t6, const float* x, const float* layer_ln1) {
    __shared__ float sq1[28];
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (i < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += x[t * 896 + i * 32 + r] * x[t * 896 + i * 32 + r];
        sq1[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 28; c++) total += sq1[c];
    t6[t * 896 + i] = x[t * 896 + i] / sqrtf(total * (1.0f / 896.0f) + 9.99999997e-07f) * layer_ln1[i];
}

// lemma: shape pq 896 24 112
// lemma: shape pk 128 24 112
// lemma: shape pv 128 24 112
// lemma: shape t20 24 2 7 64
// lemma: shape t12 24 2 64
// lemma: shape t9 24 2 64

// Queries, keys and values. One block per output column, so its weight row is read from
// memory once. Lane r takes every 112th term of the row for each of the 24 tokens, so the
// 112 lanes read 112 neighbouring weights at each step; then 24 lanes each add the 112
// partial sums of one token and the bias.
// lemma: launch project grid 896 block 112
__global__ void project(float* t20, float* t12, float* t9, const float* t6,
                        const float* layer_q_weight, const float* layer_q_bias,
                        const float* layer_k_weight, const float* layer_k_bias,
                        const float* layer_v_weight, const float* layer_v_bias) {
    __shared__ float pq[2688];
    __shared__ float pk[2688];
    __shared__ float pv[2688];
    int o = blockIdx.x;
    int r = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float s = 0.0f;
        for (int c = 0; c < 8; c++) s += t6[t * 896 + c * 112 + r] * layer_q_weight[o * 896 + c * 112 + r];
        pq[t * 112 + r] = s;
    }
    if (o < 128) {
        for (int t = 0; t < 24; t++) {
            float sk = 0.0f;
            float sv = 0.0f;
            for (int c = 0; c < 8; c++) {
                sk += t6[t * 896 + c * 112 + r] * layer_k_weight[o * 896 + c * 112 + r];
                sv += t6[t * 896 + c * 112 + r] * layer_v_weight[o * 896 + c * 112 + r];
            }
            pk[t * 112 + r] = sk;
            pv[t * 112 + r] = sv;
        }
    }
    __syncthreads();
    if (r < 24) {
        float q = layer_q_bias[o];
        for (int p = 0; p < 112; p++) q += pq[r * 112 + p];
        t20[r * 896 + o] = q;
        if (o < 128) {
            float sk = layer_k_bias[o];
            float sv = layer_v_bias[o];
            for (int p = 0; p < 112; p++) {
                sk += pk[r * 112 + p];
                sv += pv[r * 112 + p];
            }
            t12[r * 128 + o] = sk;
            t9[r * 128 + o] = sv;
        }
    }
}

// lemma: shape t32 24 2 7 32
// lemma: shape t25 24 2 7 32
// lemma: shape t29 24 2 32
// lemma: shape t17 24 2 32

// Rotary positions: turn the two halves of every query and key by the angles of its token.
// lemma: launch rotate grid 42 block 256
__global__ void rotate(float* t32, float* t25, float* t29, float* t17,
                       const float* t20, const float* t12, const float* cos, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 448;
    int d = i % 32;
    float a = t20[(i / 32) * 64 + d];
    float b = t20[(i / 32) * 64 + d + 32];
    t32[i] = a * cos[t * 32 + d] - b * sin[t * 32 + d];
    t25[i] = b * cos[t * 32 + d] + a * sin[t * 32 + d];
    if (i < 1536) {
        int tk = i / 64;
        float ka = t12[(i / 32) * 64 + d];
        float kb = t12[(i / 32) * 64 + d + 32];
        t29[i] = ka * cos[tk * 32 + d] - kb * sin[tk * 32 + d];
        t17[i] = kb * cos[tk * 32 + d] + ka * sin[tk * 32 + d];
    }
}

// lemma: shape t36 2 7 24 24
// lemma: shape t37 2 7 24 1
// lemma: shape t39 2 7 24 24
// lemma: shape t40 2 7 24 1
// lemma: shape t41 2 7 24 24

// Attention weights. One block per (head, query token): score the 24 keys, then softmax.
// lemma: launch attend grid 336 block 32
__global__ void attend(float* t41, const float* t32, const float* t25, const float* t29, const float* t17,
                       const float* mask) {
    __shared__ float t36[24];
    __shared__ float t37[1];
    __shared__ float t39[24];
    __shared__ float t40[1];
    int h = blockIdx.x / 24;
    int g = blockIdx.x / 168;
    int t = blockIdx.x % 24;
    int s = threadIdx.x;
    if (s < 24) {
        float sa = 0.0f;
        float sb = 0.0f;
        for (int d = 0; d < 32; d++) {
            sa += t32[(t * 14 + h) * 32 + d] * t29[(s * 2 + g) * 32 + d];
            sb += t25[(t * 14 + h) * 32 + d] * t17[(s * 2 + g) * 32 + d];
        }
        t36[s] = (sa + sb) * 0.125f + mask[t * 24 + s];
    }
    __syncthreads();
    if (s < 1) {
        float m = t36[0];
        for (int p = 0; p < 24; p++) m = fmaxf(m, t36[p]);
        t37[0] = m;
    }
    __syncthreads();
    if (s < 24) {
        t39[s] = expf(t36[s] - t37[0]);
    }
    __syncthreads();
    if (s < 1) {
        float total = 0.0f;
        for (int p = 0; p < 24; p++) total += t39[p];
        t40[0] = total;
    }
    __syncthreads();
    if (s < 24) {
        t41[blockIdx.x * 24 + s] = t39[s] / t40[0];
    }
}

// lemma: shape t43 24 896

// Mix the values of the 24 tokens with those weights.
// lemma: launch mix grid 84 block 256
__global__ void mix(float* t43, const float* t41, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 896;
    int g = (i / 448) % 2;
    int r = (i / 64) % 7;
    int d = i % 64;
    float v = 0.0f;
    for (int s = 0; s < 24; s++) v += t41[((g * 7 + r) * 24 + t) * 24 + s] * t9[(s * 2 + g) * 64 + d];
    t43[i] = v;
}

// lemma: shape po 896 24 112
// lemma: shape t45 24 896

// The attention output and its residual, one block per column as in project.
// lemma: launch attention_out grid 896 block 112
__global__ void attention_out(float* t45, const float* t43, const float* layer_o_weight, const float* x) {
    __shared__ float po[2688];
    int o = blockIdx.x;
    int r = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float s = 0.0f;
        for (int c = 0; c < 8; c++) s += layer_o_weight[o * 896 + c * 112 + r] * t43[t * 896 + c * 112 + r];
        po[t * 112 + r] = s;
    }
    __syncthreads();
    if (r < 24) {
        float total = 0.0f;
        for (int p = 0; p < 112; p++) total += po[r * 112 + p];
        t45[r * 896 + o] = x[r * 896 + o] + total;
    }
}

// lemma: shape sq2 24 28
// lemma: shape t52 24 896

// The second norm.
// lemma: launch norm2 grid 24 block 896
__global__ void norm2(float* t52, const float* t45, const float* layer_ln2) {
    __shared__ float sq2[28];
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (i < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += t45[t * 896 + i * 32 + r] * t45[t * 896 + i * 32 + r];
        sq2[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 28; c++) total += sq2[c];
    t52[t * 896 + i] = t45[t * 896 + i] / sqrtf(total * (1.0f / 896.0f) + 9.99999997e-07f) * layer_ln2[i];
}

// lemma: shape pu 1216 4 32 24
// lemma: shape pg 1216 4 32 24
// lemma: shape t59 24 4864

// The gated hidden layer. A warp per column of both projections: its 32 lanes read four
// neighbouring weights at once along the row, 128 at a time, for each of the 24 tokens. The
// partial sums of the lanes are added through shared memory, then SiLU and the product.
// lemma: launch hidden grid 1216 block 128
__global__ void hidden(float* t59, const float* t52, const float* layer_up_weight, const float* layer_gate_weight) {
    __shared__ float pg[3072];
    __shared__ float pu[3072];
    int lane = threadIdx.x % 32;
    int w = threadIdx.x / 32;
    int o = blockIdx.x * 4 + w;
    float g[24];
    float u[24];
    for (int t = 0; t < 24; t++) {
        g[t] = 0.0f;
        u[t] = 0.0f;
    }
    for (int c = 0; c < 7; c++) {
        float4 wg = *(const float4*)(layer_gate_weight + o * 896 + c * 128 + lane * 4);
        float4 wu = *(const float4*)(layer_up_weight + o * 896 + c * 128 + lane * 4);
        for (int t = 0; t < 24; t++) {
            float4 xv = *(const float4*)(t52 + t * 896 + c * 128 + lane * 4);
            g[t] += wg.x * xv.x + wg.y * xv.y + wg.z * xv.z + wg.w * xv.w;
            u[t] += wu.x * xv.x + wu.y * xv.y + wu.z * xv.z + wu.w * xv.w;
        }
    }
    for (int t = 0; t < 24; t++) {
        pg[(w * 32 + lane) * 24 + t] = g[t];
        pu[(w * 32 + lane) * 24 + t] = u[t];
    }
    __syncthreads();
    if (threadIdx.x < 96) {
        int j = threadIdx.x % 4;
        int t = threadIdx.x / 4;
        float sg = 0.0f;
        float su = 0.0f;
        for (int p = 0; p < 32; p++) {
            sg += pg[(j * 32 + p) * 24 + t];
            su += pu[(j * 32 + p) * 24 + t];
        }
        t59[t * 4864 + blockIdx.x * 4 + j] = sg / (1.0f + expf(-sg)) * su;
    }
}

// lemma: shape zd 38 14 2 24 64
// lemma: shape wd 38 14 2 64 64
// lemma: shape pd 38 24 896

// Back to the model width, tiled the same way: a block sums one part of the 4,864 terms for a
// tile of 24 x 64 outputs, and every thread keeps a tile of outputs in its own array.
// lemma: launch down_parts grid 532 block 256
__global__ void down_parts(float* pd, const float* t59, const float* layer_down_weight) {
    __shared__ float zd[1536];
    __shared__ float wd[4096];
    int P = blockIdx.x / 14;
    int J = blockIdx.x % 14;
    int ti = threadIdx.x / 32;
    int tj = threadIdx.x % 32;
    float c[6];
    for (int r = 0; r < 6; r++) c[r] = 0.0f;
    for (int tile = 0; tile < 2; tile++) {
        for (int e = threadIdx.x; e < 1536; e += 256) zd[e] = t59[(e / 64) * 4864 + P * 128 + tile * 64 + e % 64];
        for (int e = threadIdx.x; e < 4096; e += 256) wd[e] = layer_down_weight[(J * 64 + e % 64) * 4864 + P * 128 + tile * 64 + e / 64];
        __syncthreads();
        for (int q = 0; q < 64; q++) {
            float x[3];
            float y[2];
            for (int a = 0; a < 3; a++) x[a] = zd[(a * 8 + ti) * 64 + q];
            for (int b = 0; b < 2; b++) y[b] = wd[q * 64 + b * 32 + tj];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 2; b++) c[a * 2 + b] += y[b] * x[a];
        }
        __syncthreads();
    }
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 2; b++)
            pd[(P * 24 + a * 8 + ti) * 896 + J * 64 + b * 32 + tj] = c[a * 2 + b];
}

// Add the parts, plus the residual.
// lemma: launch down grid 84 block 256
__global__ void down(float* ret, const float* pd, const float* t45) {
    int o = blockIdx.x * 256 + threadIdx.x;
    float s = 0.0f;
    for (int p = 0; p < 38; p++) s += pd[p * 21504 + o];
    ret[o] = t45[o] + s;
}
