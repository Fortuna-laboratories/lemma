// lemma: launch mnist_mlp grid 1 block 128
__global__ void mnist_mlp(float* ret, const float* x, const float* hidden, const float* hidden_bias,
                          const float* readout, const float* readout_bias) {
    __shared__ float h[128];
    int t = threadIdx.x;
    float s = hidden_bias[t];
    for (int k = 0; k < 784; k++) s += x[k] * hidden[k * 128 + t];
    h[t] = fmaxf(s, 0.0f);
    __syncthreads();
    if (t < 10) {
        float r = readout_bias[t];
        for (int k = 0; k < 128; k++) r += h[k] * readout[k * 10 + t];
        ret[t] = r;
    }
}
