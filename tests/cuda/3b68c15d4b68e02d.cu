__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 5) return;
    out[i] = (a[i] * a[i]);
}

__global__ void ret(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 5; k0++) {
        s0 += t0[k0];
    }
    out[i] = s0;
}
