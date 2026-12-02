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
    t7[i] = x[20608 + i] / sqrtf(total * 0.00111607148f + 9.99999997e-07f) * head_norm[i];
}

// lemma: shape pl 151936 28

// One block per vocabulary entry: 28 lanes of 32 terms, then lane 0 adds the partial sums.
// lemma: launch unembed grid 151936 block 32
__global__ void unembed(float* ret, const float* t7, const float* head_embedding) {
    __shared__ float pl[28];
    int o = blockIdx.x;
    int c = threadIdx.x;
    if (c < 28) {
        float s = 0.0f;
        for (int r = 0; r < 32; r++) s += head_embedding[o * 896 + c * 32 + r] * t7[c * 32 + r];
        pl[c] = s;
    }
    __syncthreads();
    if (c < 1) {
        float total = 0.0f;
        for (int p = 0; p < 28; p++) total += pl[p];
        ret[o] = total;
    }
}
