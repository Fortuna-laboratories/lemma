__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 4; k1++) {
            s1 += a[((k0 * 4) + k1)];
        }
        s0 += s1;
    }
    out[i] = s0;
}

__global__ void t1(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += a[((k0 * 4) + i)];
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (t1[i] * (1.0f / 3.0f));
}

__global__ void t3(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += a[((i * 4) + k0)];
    }
    out[i] = s0;
}

__global__ void t4(float* out, const float* t3, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (t3[a0] * t2[a1]);
}

__global__ void ret(float* out, const float* t4, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (t4[((a0 * 4) + a1)] + t0[0]);
}
