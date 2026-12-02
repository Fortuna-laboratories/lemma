// lemma: shape hidden_parts 28 128
// lemma: shape t3 1 128
// lemma: shape readout_parts 8 10
// lemma: launch hidden_partials grid 28 block 128
// lemma: launch finish_mlp grid 1 block 128

__global__ void hidden_partials(float* hidden_parts, const float* x,
                                const float* hidden) {
    int c = blockIdx.x;
    int j = threadIdx.x;
    float s = 0.00000000f;
    for (int r = 0; r < 28; r++) {
        int k = c * 28 + r;
        s += x[k] * hidden[k * 128 + j];
    }
    hidden_parts[c * 128 + j] = s;
}

__global__ void finish_mlp(float* ret, const float* hidden_parts,
                           const float* hidden_bias, const float* readout,
                           const float* readout_bias) {
    __shared__ float t3[128];
    __shared__ float readout_parts[80];
    int i = threadIdx.x;

    float h = hidden_bias[i];
    for (int c = 0; c < 28; c++) {
        h += hidden_parts[c * 128 + i];
    }
    t3[i] = fmaxf(h, 0.00000000f);
    __syncthreads();

    if (i < 80) {
        int c = i / 10;
        int j = i % 10;
        float s = 0.00000000f;
        for (int r = 0; r < 16; r++) {
            int k = c * 16 + r;
            s += t3[k] * readout[k * 10 + j];
        }
        readout_parts[i] = s;
    }
    __syncthreads();

    if (i < 10) {
        float s = readout_bias[i];
        for (int c = 0; c < 8; c++) {
            s += readout_parts[c * 10 + i];
        }
        ret[i] = s;
    }
}
