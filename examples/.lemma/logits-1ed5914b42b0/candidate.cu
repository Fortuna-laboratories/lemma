// lemma: shape sqh 28
// lemma: shape t7 896

// The final norm of the last of 24 rows: 28 lanes each add 32 squares, then every lane scales its element.
// lemma: launch final_norm grid 1 block 896
__global__ void final_norm(float* t7, const float* x, const float* head_norm) {
    __shared__ float sqh[28];
    int i = threadIdx.x;
    if (i < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += x[20608 + i * 32 + r] * x[20608 + i * 32 + r];
        sqh[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 28; c++) total += sqh[c];
    t7[i] = x[20608 + i] / sqrtf(total * (1.0f / 896.0f) + 9.99999997e-07f) * head_norm[i];
}

// lemma: shape pl 151936 32

// One block per vocabulary entry. Lane c takes every 32nd term of the row, so the 32 lanes
// read 32 neighbouring weights at each step; then lane 0 adds the 32 partial sums.
// lemma: launch unembed grid 151936 block 32
__global__ void unembed(float* ret, const float* t7, const float* head_embedding) {
    __shared__ float pl[32];
    int o = blockIdx.x;
    int c = threadIdx.x;
    float s = 0.0f;
    for (int q = 0; q < 28; q++) s += head_embedding[o * 896 + q * 32 + c] * t7[q * 32 + c];
    pl[c] = s;
    __syncthreads();
    if (c < 1) {
        float total = 0.0f;
        for (int p = 0; p < 32; p++) total += pl[p];
        ret[o] = total;
    }
}
