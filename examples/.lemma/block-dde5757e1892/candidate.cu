// One Qwen2.5-0.5B block over a 24-token prompt, in 9 launches.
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
    t6[t * 896 + i] = x[t * 896 + i] / sqrtf(total * 0.00111607148f + 9.99999997e-07f) * layer_ln1[i];
}

// lemma: shape pq 896 24 28
// lemma: shape pk 128 24 28
// lemma: shape pv 128 24 28
// lemma: shape t20 24 2 7 64
// lemma: shape t12 24 2 64
// lemma: shape t9 24 2 64

// Queries, keys and values. One block per output column, so its weight row is read from
// memory once: 28 lanes each take 32 terms of the row for all 24 tokens, then 24 lanes
// each add the 28 partial sums of one token and the bias.
// lemma: launch project grid 896 block 32
__global__ void project(float* t20, float* t12, float* t9, const float* t6,
                        const float* layer_q_weight, const float* layer_q_bias,
                        const float* layer_k_weight, const float* layer_k_bias,
                        const float* layer_v_weight, const float* layer_v_bias) {
    __shared__ float pq[672];
    __shared__ float pk[672];
    __shared__ float pv[672];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        for (int t = 0; t < 24; t++) {
            float s = 0.0f;
            for (int r = 0; r < 32; r++) s += t6[t * 896 + c * 32 + r] * layer_q_weight[o * 896 + c * 32 + r];
            pq[t * 28 + c] = s;
        }
        if (o < 128) {
            for (int t = 0; t < 24; t++) {
                float sk = 0.0f;
                float sv = 0.0f;
                for (int r = 0; r < 32; r++) {
                    sk += t6[t * 896 + c * 32 + r] * layer_k_weight[o * 896 + c * 32 + r];
                    sv += t6[t * 896 + c * 32 + r] * layer_v_weight[o * 896 + c * 32 + r];
                }
                pk[t * 28 + c] = sk;
                pv[t * 28 + c] = sv;
            }
        }
    }
    __syncthreads();
    if (c < 24) {
        float s = layer_q_bias[o];
        for (int p = 0; p < 28; p++) s += pq[c * 28 + p];
        t20[c * 896 + o] = s;
        if (o < 128) {
            float sk = layer_k_bias[o];
            float sv = layer_v_bias[o];
            for (int p = 0; p < 28; p++) {
                sk += pk[c * 28 + p];
                sv += pv[c * 28 + p];
            }
            t12[c * 128 + o] = sk;
            t9[c * 128 + o] = sv;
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

// lemma: shape po 896 24 28
// lemma: shape t45 24 896

// The attention output and its residual, one block per column as in project.
// lemma: launch attention_out grid 896 block 32
__global__ void attention_out(float* t45, const float* t43, const float* layer_o_weight, const float* x) {
    __shared__ float po[672];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        for (int t = 0; t < 24; t++) {
            float s = 0.0f;
            for (int r = 0; r < 32; r++) s += layer_o_weight[o * 896 + c * 32 + r] * t43[t * 896 + c * 32 + r];
            po[t * 28 + c] = s;
        }
    }
    __syncthreads();
    if (c < 24) {
        float s = 0.0f;
        for (int p = 0; p < 28; p++) s += po[c * 28 + p];
        t45[c * 896 + o] = x[c * 896 + o] + s;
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
    t52[t * 896 + i] = t45[t * 896 + i] / sqrtf(total * 0.00111607148f + 9.99999997e-07f) * layer_ln2[i];
}

// lemma: shape pu 4864 24 28
// lemma: shape pg 4864 24 28
// lemma: shape t59 24 4864

// The gated hidden layer: both projections of a column in one block, then SiLU and the product.
// lemma: launch hidden grid 4864 block 32
__global__ void hidden(float* t59, const float* t52, const float* layer_up_weight, const float* layer_gate_weight) {
    __shared__ float pu[672];
    __shared__ float pg[672];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        for (int t = 0; t < 24; t++) {
            float su = 0.0f;
            float sg = 0.0f;
            for (int r = 0; r < 32; r++) {
                su += layer_up_weight[o * 896 + c * 32 + r] * t52[t * 896 + c * 32 + r];
                sg += layer_gate_weight[o * 896 + c * 32 + r] * t52[t * 896 + c * 32 + r];
            }
            pu[t * 28 + c] = su;
            pg[t * 28 + c] = sg;
        }
    }
    __syncthreads();
    if (c < 24) {
        float u = 0.0f;
        float g = 0.0f;
        for (int p = 0; p < 28; p++) {
            u += pu[c * 28 + p];
            g += pg[c * 28 + p];
        }
        t59[c * 4864 + o] = g / (1.0f + expf(-g)) * u;
    }
}

// lemma: shape pd 896 24 64

// Back to the model width, plus the residual: 64 lanes of 76 terms per column and token.
// lemma: launch down grid 896 block 64
__global__ void down(float* ret, const float* t59, const float* layer_down_weight, const float* t45) {
    __shared__ float pd[1536];
    int o = blockIdx.x;
    int c = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float s = 0.0f;
        for (int r = 0; r < 76; r++) s += layer_down_weight[o * 4864 + c * 76 + r] * t59[t * 4864 + c * 76 + r];
        pd[t * 64 + c] = s;
    }
    __syncthreads();
    if (c < 24) {
        float total = 0.0f;
        for (int p = 0; p < 64; p++) total += pd[c * 64 + p];
        ret[c * 896 + o] = t45[c * 896 + o] + total;
    }
}
