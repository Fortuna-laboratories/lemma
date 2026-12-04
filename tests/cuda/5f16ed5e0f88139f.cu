__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 5; k0++) {
        s0 += a[k0];
    }
    out[i] = s0;
}

__global__ void t1(float* out, const float* t0, const float* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t0[0] * s[0]);
}

__global__ void ret(float* out, const float* t1, const float* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t1[0] + s[0]);
}
