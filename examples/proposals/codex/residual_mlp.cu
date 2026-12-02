// lemma: shape t2 3 7
// lemma: launch residual_mlp grid 1 block 21
__global__ void residual_mlp(float* ret, const float* x, const float* up,
                             const float* bias, const float* down) {
    __shared__ float t2[21];
    int i = threadIdx.x;
    int row = i / 7;
    int hidden = i % 7;

    float s = 0.00000000f;
    for (int k = 0; k < 4; k++) {
        s += x[row * 4 + k] * up[k * 7 + hidden];
    }
    t2[i] = fmaxf(s + bias[hidden], 0.00000000f);
    __syncthreads();

    if (i < 12) {
        int out_row = i / 4;
        int col = i % 4;
        float v = 0.00000000f;
        for (int k = 0; k < 7; k++) {
            v += t2[out_row * 7 + k] * down[k * 4 + col];
        }
        ret[i] = x[i] + v;
    }
}
