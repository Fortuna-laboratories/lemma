// lemma: shape sqh 32
// lemma: shape t7 1024

// The final norm of the last of 24 rows: 32 lanes each add 32 squares, then every lane scales its element.
// lemma: launch final_norm grid 1 block 1024
__global__ void final_norm(float* t7, const float* x, const float* head_norm) {
    __shared__ float sqh[32];
    int i = threadIdx.x;
    if (i < 32) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += x[23552 + i * 32 + r] * x[23552 + i * 32 + r];
        sqh[i] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (int c = 0; c < 32; c++) total += sqh[c];
    t7[i] = x[23552 + i] / sqrtf(total * 0.0009765625f + 9.99999997e-07f) * head_norm[i];
}

// lemma: shape pl 49152 32

// One block per vocabulary entry. Lane c takes every 32nd term of the row, so the 32 lanes
// read 32 neighbouring weights at each step; then lane 0 adds the 32 partial sums.
// lemma: launch unembed grid 49152 block 32
__global__ void unembed(float* ret, const float* t7, const float* head_embedding) {
    __shared__ float pl[32];
    int o = blockIdx.x;
    int c = threadIdx.x;
    float s = 0.0f;
    for (int q = 0; q < 32; q++) s += head_embedding[o * 1024 + q * 32 + c] * t7[q * 32 + c];
    pl[c] = s;
    __syncthreads();
    if (c < 1) {
        float total = 0.0f;
        for (int p = 0; p < 32; p++) total += pl[p];
        ret[o] = total * (1.0f / 6.0f);
    }
}
