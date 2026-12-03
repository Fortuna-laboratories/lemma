__global__ void t0(float* out, const int* chosen, const float* layer_gate_up, const float* z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a1 = (i / 1024);
    int a2 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_gate_up[((((chosen[a1] * 1024) + a2) * 1024) + k0)] * z[k0]);
    }
    out[i] = s0;
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = t0[((a1 * 1024) + (a2 + 512))];
}

__global__ void t2(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = t0[((a1 * 1024) + a2)];
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = (-t2[((a1 * 512) + a2)]);
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = expf(t3[((a1 * 512) + a2)]);
}

__global__ void t5(float* out, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = (1.0f + t4[((a1 * 512) + a2)]);
}

__global__ void t6(float* out, const float* t2, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = (t2[((a1 * 512) + a2)] / t5[((a1 * 512) + a2)]);
}

__global__ void t7(float* out, const float* t6, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4096) return;
    int a1 = (i / 512);
    int a2 = (i % 512);
    out[i] = (t6[((a1 * 512) + a2)] * t1[((a1 * 512) + a2)]);
}

__global__ void t8(float* out, const int* chosen, const float* layer_down, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a1 = (i / 1024);
    int a2 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 512; k0++) {
        s0 += (layer_down[((((chosen[a1] * 1024) + a2) * 512) + k0)] * t7[((a1 * 512) + k0)]);
    }
    out[i] = s0;
}

__global__ void t9(float* out, const int* chosen, const float* scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    out[i] = scores[chosen[i]];
}

__global__ void t10(float* out, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = t9[0];
    for (int k0 = 0; k0 < 8; k0++) {
        s0 = fmaxf(s0, t9[k0]);
    }
    out[i] = s0;
}

__global__ void t11(float* out, const float* t9, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    out[i] = (t9[i] - t10[0]);
}

__global__ void t12(float* out, const float* t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    out[i] = expf(t11[i]);
}

__global__ void t13(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += t12[k0];
    }
    out[i] = s0;
}

__global__ void t14(float* out, const float* t12, const float* t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    out[i] = (t12[i] / t13[0]);
}

__global__ void t15(float* out, const float* t14, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += (t14[k0] * t8[((k0 * 1024) + i)]);
    }
    out[i] = s0;
}

__global__ void t16(float* out, const float* t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t15[i] * 0.219999999f);
}

__global__ void ret(float* out, const float* x, const float* t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (x[i] + t16[i]);
}
