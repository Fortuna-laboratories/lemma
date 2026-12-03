__global__ void t0(float* out, const int* y, const float* h_w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = h_w[((i * 5) + y[i])];
}

__global__ void t1(float* out, const int* y, const float* h_w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = h_w[((i * 5) + y[i])];
}

__global__ void t2(float* out, const float* t1, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (t1[i] * t0[i]);
}

__global__ void ret(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += t2[k0];
    }
    out[i] = s0;
}

__global__ void t3(float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = 1.0f;
}

__global__ void t4(float* out, const float* t3, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (t3[i] * t0[i]);
}

__global__ void t5(float* out, const int* y, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 15) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (y[a0] == a1 ? t4[a0] : 0.0f);
}

__global__ void t6(float* out, const float* t3, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (t3[i] * t1[i]);
}

__global__ void t7(float* out, const int* y, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 15) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (y[a0] == a1 ? t6[a0] : 0.0f);
}

__global__ void t8(float* out, const float* t7, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 15) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (t7[((a0 * 5) + a1)] + t5[((a0 * 5) + a1)]);
}

__global__ void t9(float* out, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 15) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (t8[((a0 * 5) + a1)] * 0.100000001f);
}

__global__ void h_w_new(float* out, const float* h_w, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 15) return;
    int a0 = (i / 5);
    int a1 = (i % 5);
    out[i] = (h_w[((a0 * 5) + a1)] - t9[((a0 * 5) + a1)]);
}
