__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 524288) return;
    int a0 = (i / 256);
    int a1 = (i % 256);
    out[i] = (x[((a0 * 256) + a1)] * x[((a0 * 256) + a1)]);
}

__global__ void ret(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 256; k0++) {
        s0 += t0[((i * 256) + k0)];
    }
    out[i] = s0;
}
