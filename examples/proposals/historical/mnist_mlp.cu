__global__ void t3(float* out, const float* x, const float* hidden, const float* hidden_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 784; k0++) {
        s0 += (x[(((k0 / 28) * 28) + (k0 % 28))] * hidden[((k0 * 128) + i)]);
    }
    out[i] = fmaxf((s0 + hidden_bias[i]), 0.0f);
}

__global__ void ret(float* out, const float* t3, const float* readout, const float* readout_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += (t3[k0] * readout[((k0 * 10) + i)]);
    }
    out[i] = (s0 + readout_bias[i]);
}