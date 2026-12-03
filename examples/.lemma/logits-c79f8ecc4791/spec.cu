__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = x[((23 * 1024) + i)];
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t0[i] * t0[i]);
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += t1[k0];
    }
    out[i] = s0;
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t2[0] * 0.0009765625f);
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t3[0] + 9.99999997e-07f);
}

__global__ void t5(float* out, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(t4[0]);
}

__global__ void t6(float* out, const float* t0, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t0[i] / t5[0]);
}

__global__ void t7(float* out, const float* t6, const float* head_norm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t6[i] * head_norm[i]);
}

__global__ void t8(float* out, const float* head_embedding, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 49152) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (head_embedding[((i * 1024) + k0)] * t7[k0]);
    }
    out[i] = s0;
}

__global__ void ret(float* out, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 49152) return;
    out[i] = (t8[i] * 0.166666672f);
}
