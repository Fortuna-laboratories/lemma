// Private buffers are named after the spec tensors they hold, so the proof is split at each of them.
// lemma: shape t3 3 8 64
// lemma: shape t2 3 8 64
// lemma: shape t1 3 8 64
// lemma: shape t5 3 8 8
// lemma: shape t10 3 8 8
// lemma: shape t11 3 8 64
// lemma: shape t13 8 192
// lemma: shape t24 8 192
// lemma: shape t27 8 768
// lemma: shape part 8 192 16
// lemma: shape t30 8 192
// lemma: shape t41 8 192

// Queries, keys and values: one thread per element, three sums over the embedding.
// lemma: launch project grid 6 block 256
__global__ void project(float* t3, float* t2, float* t1, const float* x, const float* positions,
                        const float* wq, const float* wk, const float* wv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int h = i / 512;
    int t = (i / 64) % 8;
    int k = i % 64;
    float q = 0.0f, key = 0.0f, value = 0.0f;
    for (int d = 0; d < 192; d++) {
        float e = x[t * 192 + d] + positions[t * 192 + d];
        q += e * wq[d * 192 + h * 64 + k];
        key += e * wk[d * 192 + h * 64 + k];
        value += e * wv[d * 192 + h * 64 + k];
    }
    t3[i] = q;
    t2[i] = key;
    t1[i] = value;
}

// Scores, their softmax, and the mixed values, in one block.
// lemma: launch attend grid 1 block 1024
__global__ void attend(float* t11, const float* t3, const float* t2, const float* t1) {
    __shared__ float t5[192];
    __shared__ float t10[192];
    int lane = threadIdx.x;
    if (lane < 192) {
        int h = lane / 64;
        int t = (lane / 8) % 8;
        int s = lane % 8;
        float d = 0.0f;
        for (int k = 0; k < 64; k++) d += t3[(h * 8 + t) * 64 + k] * t2[(h * 8 + s) * 64 + k];
        t5[lane] = d * 0.125f;
    }
    __syncthreads();
    if (lane < 192) {
        int row = lane / 8;
        float m = t5[row * 8];
        for (int r = 0; r < 8; r++) m = fmaxf(m, t5[row * 8 + r]);
        float total = 0.0f;
        for (int r = 0; r < 8; r++) total += expf(t5[row * 8 + r] - m);
        t10[lane] = expf(t5[lane] - m) / total;
    }
    __syncthreads();
    for (int i = lane; i < 1536; i += blockDim.x) {
        int h = i / 512;
        int t = (i / 64) % 8;
        int k = i % 64;
        float s = 0.0f;
        for (int r = 0; r < 8; r++) s += t10[(h * 8 + t) * 8 + r] * t1[(h * 8 + r) * 64 + k];
        t11[i] = s;
    }
}

__device__ float norm(const float* row, const float* gain, const float* bias, int d) {
    float mean = 0.0f;
    for (int j = 0; j < 192; j++) mean += row[j];
    mean = mean * (1.0f / 192.0f);
    float var = 0.0f;
    for (int j = 0; j < 192; j++) var += (row[j] - mean) * (row[j] - mean);
    return (row[d] - mean) / sqrtf(var * (1.0f / 192.0f) + 1e-5f) * gain[d] + bias[d];
}

// One block per token: the attention output and residual, then its layer norm.
// lemma: launch residual1 grid 8 block 192
__global__ void residual1(float* t24, const float* x, const float* positions, const float* t11, const float* wo,
                          const float* gain1, const float* bias1) {
    __shared__ float t13[192];
    int t = blockIdx.x;
    int d = threadIdx.x;
    float s = 0.0f;
    for (int h = 0; h < 3; h++)
        for (int k = 0; k < 64; k++)
            s += t11[(h * 8 + t) * 64 + k] * wo[(h * 64 + k) * 192 + d];
    t13[d] = x[t * 192 + d] + positions[t * 192 + d] + s;
    __syncthreads();
    t24[t * 192 + d] = norm(t13, gain1, bias1, d);
}

// lemma: launch expand grid 24 block 256
__global__ void expand(float* t27, const float* t24, const float* up, const float* up_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 768;
    int j = i % 768;
    float s = 0.0f;
    for (int d = 0; d < 192; d++) s += t24[t * 192 + d] * up[d * 768 + j];
    t27[i] = fmaxf(s + up_bias[j], 0.0f);
}

// The 768-term sum of the down projection, spread over 16 threads per element.
// lemma: launch spread grid 96 block 256
__global__ void spread(float* part, const float* t27, const float* down) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 3072;
    int d = (i / 16) % 192;
    int c = i % 16;
    float s = 0.0f;
    for (int r = 0; r < 48; r++) s += t27[t * 768 + c * 48 + r] * down[(c * 48 + r) * 192 + d];
    part[i] = s;
}

// One block per token: gather the 16 partial sums, add the residual, then the layer norm.
// lemma: launch residual2 grid 8 block 192
__global__ void residual2(float* t41, const float* t24, const float* part, const float* down_bias,
                          const float* gain2, const float* bias2) {
    __shared__ float t30[192];
    int t = blockIdx.x;
    int d = threadIdx.x;
    float s = 0.0f;
    for (int c = 0; c < 16; c++) s += part[(t * 192 + d) * 16 + c];
    t30[d] = t24[t * 192 + d] + (s + down_bias[d]);
    __syncthreads();
    t41[t * 192 + d] = norm(t30, gain2, bias2, d);
}

// lemma: launch classify grid 1 block 192
__global__ void classify(float* ret, const float* t41, const float* classifier, const float* class_bias) {
    __shared__ float t43[192];
    int lane = threadIdx.x;
    float pooled = 0.0f;
    for (int t = 0; t < 8; t++) pooled += t41[t * 192 + lane];
    t43[lane] = pooled * 0.125f;
    __syncthreads();
    if (lane < 10) {
        float s = 0.0f;
        for (int d = 0; d < 192; d++) s += t43[d] * classifier[d * 10 + lane];
        ret[lane] = s + class_bias[lane];
    }
}
