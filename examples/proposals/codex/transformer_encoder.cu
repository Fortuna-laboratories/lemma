// lemma: shape t1 3 8 64
// lemma: shape t2 3 8 64
// lemma: shape t3 3 8 64
// lemma: shape t5 3 8 8
// lemma: shape t8 3 8 8
// lemma: shape t10 3 8 8
// lemma: shape t11 3 8 64
// lemma: shape t13 8 192
// lemma: shape t15 8 1
// lemma: shape t21 8 1
// lemma: shape t24 8 192
// lemma: shape t27 8 768
// lemma: shape partial 8 192 16
// lemma: shape t30 8 192
// lemma: shape t32 8 1
// lemma: shape t38 8 1
// lemma: shape t43 192

// lemma: launch project_qkv grid 48 block 32
// lemma: launch attend grid 1 block 192
// lemma: launch project_heads grid 48 block 32
// lemma: launch normalize_attention grid 1 block 192
// lemma: launch expand_hidden grid 96 block 64
// lemma: launch contract_hidden grid 192 block 128
// lemma: launch classify grid 1 block 192

__global__ void project_qkv(float* t1, float* t2, float* t3,
                            const float* x, const float* positions,
                            const float* wv, const float* wk, const float* wq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int h = i / 512;
    int t = (i / 64) % 8;
    int k = i % 64;
    float v = 0.00000000f;
    float key = 0.00000000f;
    float q = 0.00000000f;
    for (int d = 0; d < 192; d++) {
        float a = x[t * 192 + d] + positions[t * 192 + d];
        int j = (d * 3 + h) * 64 + k;
        v += a * wv[j];
        key += a * wk[j];
        q += a * wq[j];
    }
    t1[i] = v;
    t2[i] = key;
    t3[i] = q;
}

__global__ void attend(float* t11, const float* t1,
                       const float* t2, const float* t3) {
    __shared__ float t5[192];
    __shared__ float t8[192];
    __shared__ float t10[192];
    int i = threadIdx.x;
    int h = i / 64;
    int row = i / 8;
    int s = i % 8;
    float score = 0.00000000f;
    for (int k = 0; k < 64; k++) {
        score += t3[row * 64 + k] * t2[(h * 8 + s) * 64 + k];
    }
    t5[i] = score * 0.125000000f;
    __syncthreads();

    float maximum = t5[row * 8];
    for (int j = 0; j < 8; j++) {
        maximum = fmaxf(maximum, t5[row * 8 + j]);
    }
    t8[i] = expf(t5[i] - maximum);
    __syncthreads();

    float total = 0.00000000f;
    for (int j = 0; j < 8; j++) {
        total += t8[row * 8 + j];
    }
    t10[i] = t8[i] / total;
    __syncthreads();

    for (int j = threadIdx.x; j < 1536; j += blockDim.x) {
        float value = 0.00000000f;
        for (int p = 0; p < 8; p++) {
            value += t10[(j / 64) * 8 + p] *
                     t1[((j / 512) * 8 + p) * 64 + j % 64];
        }
        t11[j] = value;
    }
}

__global__ void project_heads(float* t13, const float* t11, const float* wo,
                              const float* x, const float* positions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 192;
    int d = i % 192;
    float attention = 0.00000000f;
    for (int h = 0; h < 3; h++) {
        float value = 0.00000000f;
        for (int k = 0; k < 64; k++) {
            value += t11[(h * 8 + t) * 64 + k] * wo[(h * 64 + k) * 192 + d];
        }
        attention += value;
    }
    t13[i] = (x[i] + positions[i]) + attention;
}

__global__ void normalize_attention(float* t24, const float* t13,
                                    const float* gain1, const float* bias1) {
    __shared__ float t15[8];
    __shared__ float t21[8];
    int i = threadIdx.x;
    if (i < 8) {
        float sum = 0.00000000f;
        for (int d = 0; d < 192; d++) {
            sum += t13[i * 192 + d];
        }
        t15[i] = sum * (1.0f / 192.0f);
    }
    __syncthreads();

    if (i < 8) {
        float sum = 0.00000000f;
        for (int d = 0; d < 192; d++) {
            float centered = t13[i * 192 + d] - t15[i];
            sum += centered * centered;
        }
        t21[i] = sqrtf(sum * (1.0f / 192.0f) + 9.99999975e-06f);
    }
    __syncthreads();

    for (int t = 0; t < 8; t++) {
        int j = t * 192 + i;
        t24[j] = ((t13[j] - t15[t]) / t21[t]) * gain1[i] + bias1[i];
    }
}

__global__ void expand_hidden(float* t27, const float* t24,
                              const float* up, const float* up_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 768;
    int u = i % 768;
    float sum = 0.00000000f;
    for (int d = 0; d < 192; d++) {
        sum += t24[t * 192 + d] * up[d * 768 + u];
    }
    t27[i] = fmaxf(sum + up_bias[u], 0.00000000f);
}

__global__ void contract_hidden(float* partial, const float* t27, const float* down) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 3072;
    int d = (i / 16) % 192;
    int c = i % 16;
    float sum = 0.00000000f;
    for (int r = 0; r < 48; r++) {
        int u = c * 48 + r;
        sum += t27[t * 768 + u] * down[u * 192 + d];
    }
    partial[(t * 192 + d) * 16 + c] = sum;
}

__global__ void classify(float* ret, const float* partial, const float* t24,
                         const float* down_bias, const float* gain2,
                         const float* bias2, const float* classifier,
                         const float* class_bias) {
    __shared__ float t30[1536];
    __shared__ float t32[8];
    __shared__ float t38[8];
    __shared__ float t43[192];
    int i = threadIdx.x;
    for (int t = 0; t < 8; t++) {
        int j = t * 192 + i;
        float sum = 0.00000000f;
        for (int c = 0; c < 16; c++) {
            sum += partial[j * 16 + c];
        }
        t30[j] = t24[j] + (sum + down_bias[i]);
    }
    __syncthreads();

    if (i < 8) {
        float sum = 0.00000000f;
        for (int d = 0; d < 192; d++) {
            sum += t30[i * 192 + d];
        }
        t32[i] = sum * (1.0f / 192.0f);
    }
    __syncthreads();

    if (i < 8) {
        float sum = 0.00000000f;
        for (int d = 0; d < 192; d++) {
            float centered = t30[i * 192 + d] - t32[i];
            sum += centered * centered;
        }
        t38[i] = sqrtf(sum * (1.0f / 192.0f) + 9.99999975e-06f);
    }
    __syncthreads();

    float pooled = 0.00000000f;
    for (int t = 0; t < 8; t++) {
        float centered = t30[t * 192 + i] - t32[t];
        pooled += (centered / t38[t]) * gain2[i] + bias2[i];
    }
    t43[i] = pooled * 0.125000000f;
    __syncthreads();

    if (i < 10) {
        float logit = 0.00000000f;
        for (int d = 0; d < 192; d++) {
            logit += t43[d] * classifier[d * 10 + i];
        }
        ret[i] = logit + class_bias[i];
    }
}
