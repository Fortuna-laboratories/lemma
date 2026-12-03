// lemma: shape hid 3 7
// lemma: launch residual_mlp grid 1 block 32
__global__ void residual_mlp(float* ret, const float* x, const float* up, const float* bias, const float* down) {
    __shared__ float hid[21];
    int t = threadIdx.x;
    if (t < 21) {
        int b = t / 7;
        int j = t % 7;
        float s = bias[j];
        for (int k = 0; k < 4; k++) s += x[b * 4 + k] * up[k * 7 + j];
        hid[t] = fmaxf(s, 0.0f);
    }
    __syncthreads();
    if (t < 12) {
        int b = t / 4;
        int j = t % 4;
        float s = x[t];
        for (int k = 0; k < 7; k++) s += hid[b * 7 + k] * down[k * 4 + j];
        ret[t] = s;
    }
}
