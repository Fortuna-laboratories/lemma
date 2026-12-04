// lemma: shape h0 8 14 14
// lemma: shape m1 8 12 12
// lemma: shape h1 8 10 10
// lemma: shape m2 8 8 8
// lemma: shape h2 8 6 6
__device__ float conv3(const float* in, const float* w, int channels, int width, int y, int x) {
    float s = 0.0f;
    for (int c = 0; c < channels; c++)
        for (int dy = 0; dy < 3; dy++)
            for (int dx = 0; dx < 3; dx++)
                s += in[(c * width + y + dy) * width + x + dx] * w[(c * 3 + dy) * 3 + dx];
    return s;
}

// lemma: launch image_resnet grid 1 block 1024
__global__ void image_resnet(float* ret, const float* x, const float* stem, const float* a1_, const float* a2_,
                             const float* b1, const float* b2, const float* head, const float* bias) {
    __shared__ float h0[1568];
    __shared__ float m1[1152];
    __shared__ float h1[800];
    __shared__ float m2[512];
    __shared__ float h2[288];
    int t = threadIdx.x;
    for (int i = t; i < 1568; i += blockDim.x) {
        int o = i / 196;
        int y = (i / 14) % 14;
        int xx = i % 14;
        h0[i] = fmaxf(conv3(x, stem + o * 27, 3, 16, y, xx), 0.0f);
    }
    __syncthreads();
    for (int i = t; i < 1152; i += blockDim.x) {
        int o = i / 144;
        int y = (i / 12) % 12;
        int xx = i % 12;
        m1[i] = fmaxf(conv3(h0, a1_ + o * 72, 8, 14, y, xx), 0.0f);
    }
    __syncthreads();
    if (t < 800) {
        int o = t / 100;
        int y = (t / 10) % 10;
        int xx = t % 10;
        h1[t] = fmaxf(conv3(m1, a2_ + o * 72, 8, 12, y, xx) + h0[(o * 14 + y + 2) * 14 + xx + 2], 0.0f);
    }
    __syncthreads();
    if (t < 512) {
        int o = t / 64;
        int y = (t / 8) % 8;
        int xx = t % 8;
        m2[t] = fmaxf(conv3(h1, b1 + o * 72, 8, 10, y, xx), 0.0f);
    }
    __syncthreads();
    if (t < 288) {
        int o = t / 36;
        int y = (t / 6) % 6;
        int xx = t % 6;
        h2[t] = fmaxf(conv3(m2, b2 + o * 72, 8, 8, y, xx) + h1[(o * 10 + y + 2) * 10 + xx + 2], 0.0f);
    }
    __syncthreads();
    if (t < 10) {
        float s = 0.0f;
        for (int c = 0; c < 8; c++) {
            float pooled = 0.0f;
            for (int y = 0; y < 6; y++) {
                float row = 0.0f;
                for (int xx = 0; xx < 6; xx++) row += h2[(c * 6 + y) * 6 + xx];
                pooled += row * (1.0f / 6.0f);
            }
            s += pooled * (1.0f / 6.0f) * head[c * 10 + t];
        }
        ret[t] = s + bias[t];
    }
}
