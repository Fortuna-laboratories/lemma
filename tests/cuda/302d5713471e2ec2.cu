__global__ void ret0(float* out, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (a[((a0 * 3) + a1)] + b[a1]);
}

__global__ void t0(float* out, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (a[((a0 * 3) + a1)] * b[a1]);
}

__global__ void ret1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 2; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 3; k1++) {
            s1 += t0[((k0 * 3) + k1)];
        }
        s0 += s1;
    }
    out[i] = s0;
}

__global__ void ret2(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = a[((a0 * 3) + a1)];
}
