// lemma: shape p1 6 12 12
// lemma: shape p2 16 4 4
// lemma: launch lenet_mnist grid 1 block 1024
__global__ void lenet_mnist(float* ret, const float* x, const float* k1_, const float* b1, const float* k2_,
                            const float* b2, const float* w3, const float* b3, const float* w4, const float* b4,
                            const float* w5, const float* b5) {
    __shared__ float p1[864];
    __shared__ float p2[256];
    __shared__ float h3[120];
    __shared__ float h4[84];
    int t = threadIdx.x;
    if (t < 864) {
        int c = t / 144;
        int y = (t / 12) % 12;
        int xx = t % 12;
        float acc = 0.0f;
        for (int py = 0; py < 2; py++) {
            for (int px = 0; px < 2; px++) {
                float s = 0.0f;
                for (int dy = 0; dy < 5; dy++)
                    for (int dx = 0; dx < 5; dx++)
                        s += x[(2 * y + py + dy) * 28 + 2 * xx + px + dx] * k1_[(c * 5 + dy) * 5 + dx];
                acc += fmaxf(s + b1[c], 0.0f);
            }
        }
        p1[t] = 0.25f * acc;
    }
    __syncthreads();
    if (t < 256) {
        int o = t / 16;
        int y = (t / 4) % 4;
        int xx = t % 4;
        float acc = 0.0f;
        for (int py = 0; py < 2; py++) {
            for (int px = 0; px < 2; px++) {
                float s = 0.0f;
                for (int c = 0; c < 6; c++)
                    for (int dy = 0; dy < 5; dy++)
                        for (int dx = 0; dx < 5; dx++)
                            s += p1[(c * 12 + 2 * y + py + dy) * 12 + 2 * xx + px + dx] * k2_[((o * 6 + c) * 5 + dy) * 5 + dx];
                acc += fmaxf(s + b2[o], 0.0f);
            }
        }
        p2[t] = 0.25f * acc;
    }
    __syncthreads();
    if (t < 120) {
        float s = 0.0f;
        for (int k = 0; k < 256; k++) s += p2[k] * w3[k * 120 + t];
        h3[t] = fmaxf(s + b3[t], 0.0f);
    }
    __syncthreads();
    if (t < 84) {
        float s = 0.0f;
        for (int k = 0; k < 120; k++) s += h3[k] * w4[k * 84 + t];
        h4[t] = fmaxf(s + b4[t], 0.0f);
    }
    __syncthreads();
    if (t < 10) {
        float s = b5[t];
        for (int k = 0; k < 84; k++) s += h4[k] * w5[k * 10 + t];
        ret[t] = s;
    }
}
