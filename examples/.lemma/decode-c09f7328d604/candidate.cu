// One Qwen2.5-0.5B block for one arriving token, against a cache of 128 rows, in 7 launches.
// Private buffers named after tensors of spec.lm hold exactly those tensors.

// lemma: shape sq1 28
// lemma: shape t6 1 896

// The first norm: 28 lanes each add 32 squares, then every lane scales its own element.
// lemma: launch norm1 grid 1 block 896
__global__ void norm1(float* t6, const float* x, const float* layer_ln1) {
    __shared__ float sq1[28];
    int i = threadIdx.x;
    if (i < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += x[i * 32 + r] * x[i * 32 + r];
        sq1[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 28; c++) total += sq1[c];
    t6[i] = x[i] / sqrtf(total * 0.00111607148f + 9.99999997e-07f) * layer_ln1[i];
}

// lemma: shape pq 896 28
// lemma: shape pk 128 28
// lemma: shape pv 128 28
// lemma: shape t24 1 2 7 64
// lemma: shape t14 1 2 64
// lemma: shape t9 1 2 64

// Queries, keys and values. One block per output row: 28 lanes each take 32 terms of the
// row dot product, then lane 0 adds the 28 partial sums and the bias.
// lemma: launch project grid 896 block 32
__global__ void project(float* t24, float* t14, float* t9, const float* t6,
                        const float* layer_q_weight, const float* layer_q_bias,
                        const float* layer_k_weight, const float* layer_k_bias,
                        const float* layer_v_weight, const float* layer_v_bias) {
    __shared__ float pq[28];
    __shared__ float pk[28];
    __shared__ float pv[28];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += t6[c * 32 + r] * layer_q_weight[o * 896 + c * 32 + r];
        pq[c] = s;
        if (o < 128) {
            float sk = 0.0f;
            float sv = 0.0f;
            for (int r = 0; r < 32; r++) {
                sk += t6[c * 32 + r] * layer_k_weight[o * 896 + c * 32 + r];
                sv += t6[c * 32 + r] * layer_v_weight[o * 896 + c * 32 + r];
            }
            pk[c] = sk;
            pv[c] = sv;
        }
    }
    __syncthreads();
    if (c < 1) {
        float s = layer_q_bias[o];
        for (int p = 0; p < 28; p++) s += pq[p];
        t24[o] = s;
        if (o < 128) {
            float sk = layer_k_bias[o];
            float sv = layer_v_bias[o];
            for (int p = 0; p < 28; p++) {
                sk += pk[p];
                sv += pv[p];
            }
            t14[o] = sk;
            t9[o] = sv;
        }
    }
}

// lemma: shape t33 1 2 32
// lemma: shape t19 1 2 32
// lemma: shape t38 1 2 7 32
// lemma: shape t29 1 2 7 32
// lemma: shape t42 2 7 1 128
// lemma: shape t43 2 7 1 1
// lemma: shape t45 2 7 1 128
// lemma: shape t46 2 7 1 1
// lemma: shape t47 2 7 1 128
// lemma: shape t49 1 896

// Attention in one block: rotate the new key and the queries, write the cache row,
// score every cached row, softmax, and mix the values.
// lemma: launch attend grid 1 block 1024
__global__ void attend(float* ret1, float* ret2, float* ret3, float* t49,
                       const float* t24, const float* t14, const float* t9,
                       const float* cos, const float* sin, const float* mask, const float* slot,
                       const float* keys_a, const float* keys_b, const float* values) {
    __shared__ float t33[64];
    __shared__ float t19[64];
    __shared__ float t38[448];
    __shared__ float t29[448];
    __shared__ float t42[1792];
    __shared__ float t43[14];
    __shared__ float t45[1792];
    __shared__ float t46[14];
    __shared__ float t47[1792];
    int lane = threadIdx.x;
    if (lane < 64) {
        int g = lane / 32;
        int d = lane % 32;
        float a = t14[g * 64 + d];
        float b = t14[g * 64 + d + 32];
        t33[lane] = a * cos[d] - b * sin[d];
        t19[lane] = b * cos[d] + a * sin[d];
    }
    if (lane < 448) {
        int h = lane / 32;
        int d = lane % 32;
        float a = t24[h * 64 + d];
        float b = t24[h * 64 + d + 32];
        t38[lane] = a * cos[d] - b * sin[d];
        t29[lane] = b * cos[d] + a * sin[d];
    }
    __syncthreads();
    for (int j = lane; j < 8192; j += blockDim.x) {
        int s = j / 64;
        int e = j % 64;
        ret1[j] = keys_a[j] + slot[s] * (t33[e] - keys_a[j]);
        ret2[j] = keys_b[j] + slot[s] * (t19[e] - keys_b[j]);
    }
    for (int j = lane; j < 16384; j += blockDim.x) {
        int s = j / 128;
        int e = j % 128;
        ret3[j] = values[j] + slot[s] * (t9[e] - values[j]);
    }
    __syncthreads();
    for (int j = lane; j < 1792; j += blockDim.x) {
        int h = j / 128;
        int g = j / 896;
        int s = j % 128;
        float sa = 0.0f;
        float sb = 0.0f;
        for (int d = 0; d < 32; d++) {
            sa += t38[h * 32 + d] * ret1[(s * 2 + g) * 32 + d];
            sb += t29[h * 32 + d] * ret2[(s * 2 + g) * 32 + d];
        }
        t42[j] = (sa + sb) * 0.125f + mask[s];
    }
    __syncthreads();
    if (lane < 14) {
        float m = t42[lane * 128];
        for (int p = 0; p < 128; p++) m = fmaxf(m, t42[lane * 128 + p]);
        t43[lane] = m;
    }
    __syncthreads();
    for (int j = lane; j < 1792; j += blockDim.x) {
        t45[j] = expf(t42[j] - t43[j / 128]);
    }
    __syncthreads();
    if (lane < 14) {
        float total = 0.0f;
        for (int p = 0; p < 128; p++) total += t45[lane * 128 + p];
        t46[lane] = total;
    }
    __syncthreads();
    for (int j = lane; j < 1792; j += blockDim.x) {
        t47[j] = t45[j] / t46[j / 128];
    }
    __syncthreads();
    if (lane < 896) {
        int g = lane / 448;
        int r = (lane / 64) % 7;
        int d = lane % 64;
        float v = 0.0f;
        for (int s = 0; s < 128; s++) v += t47[(g * 7 + r) * 128 + s] * ret3[(s * 2 + g) * 64 + d];
        t49[lane] = v;
    }
}

// lemma: shape po 896 28
// lemma: shape t51 1 896

// The attention output and its residual: one block per row, 28 lanes of 32 terms.
// lemma: launch attention_out grid 896 block 32
__global__ void attention_out(float* t51, const float* t49, const float* layer_o_weight, const float* x) {
    __shared__ float po[28];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += layer_o_weight[o * 896 + c * 32 + r] * t49[c * 32 + r];
        po[c] = s;
    }
    __syncthreads();
    if (c < 1) {
        float s = 0.0f;
        for (int p = 0; p < 28; p++) s += po[p];
        t51[o] = x[o] + s;
    }
}

// lemma: shape sq2 28
// lemma: shape t58 1 896

// The second norm.
// lemma: launch norm2 grid 1 block 896
__global__ void norm2(float* t58, const float* t51, const float* layer_ln2) {
    __shared__ float sq2[28];
    int i = threadIdx.x;
    if (i < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += t51[i * 32 + r] * t51[i * 32 + r];
        sq2[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 28; c++) total += sq2[c];
    t58[i] = t51[i] / sqrtf(total * 0.00111607148f + 9.99999997e-07f) * layer_ln2[i];
}

// lemma: shape pu 4864 28
// lemma: shape pg 4864 28
// lemma: shape t65 1 4864

// The gated hidden layer: both projections of a row in one block, then SiLU and the product.
// lemma: launch hidden grid 4864 block 32
__global__ void hidden(float* t65, const float* t58, const float* layer_up_weight, const float* layer_gate_weight) {
    __shared__ float pu[28];
    __shared__ float pg[28];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        float su = 0.0f;
        float sg = 0.0f;
        for (int r = 0; r < 32; r++) {
            su += layer_up_weight[o * 896 + c * 32 + r] * t58[c * 32 + r];
            sg += layer_gate_weight[o * 896 + c * 32 + r] * t58[c * 32 + r];
        }
        pu[c] = su;
        pg[c] = sg;
    }
    __syncthreads();
    if (c < 1) {
        float u = 0.0f;
        float g = 0.0f;
        for (int p = 0; p < 28; p++) {
            u += pu[p];
            g += pg[p];
        }
        t65[o] = g / (1.0f + expf(-g)) * u;
    }
}

// lemma: shape pd 896 64

// Back to the model width, plus the residual: 64 lanes of 76 terms per row.
// lemma: launch down grid 896 block 64
__global__ void down(float* ret0, const float* t65, const float* layer_down_weight, const float* t51) {
    __shared__ float pd[64];
    int o = blockIdx.x;
    int c = threadIdx.x;
    float s = 0.0f;
    for (int r = 0; r < 76; r++) s += layer_down_weight[o * 4864 + c * 76 + r] * t65[c * 76 + r];
    pd[c] = s;
    __syncthreads();
    if (c < 1) {
        float total = 0.0f;
        for (int p = 0; p < 64; p++) total += pd[p];
        ret0[o] = t51[o] + total;
    }
}
