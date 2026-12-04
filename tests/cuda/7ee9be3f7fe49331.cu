__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    float s0 = a[(i * 5)];
    for (int k0 = 0; k0 < 5; k0++) {
        s0 = fmaxf(s0, a[((i * 5) + k0)]);
    }
    out[i] = s0;
}

__global__ void t1(float* out, const float* a, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (a[((a0 * 5) + a1)] - t0[a0]);
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = expf(t1[((a0 * 5) + a1)]);
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 5; k0++) {
        s0 += t2[((i * 5) + k0)];
    }
    out[i] = s0;
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = logf(t3[i]);
}

__global__ void ret(float* out, const float* t1, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (t1[((a0 * 5) + a1)] - t4[a0]);
}
