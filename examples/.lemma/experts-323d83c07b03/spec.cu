__global__ void t0(float* out, const int* chosen, const float* layer_gate_up, const float* z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 196608) return;
    int a0 = (i / 8192);
    int a1 = ((i / 1024) % 8);
    int a2 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_gate_up[((((chosen[((a0 * 8) + a1)] * 1024) + a2) * 1024) + k0)] * z[((a0 * 1024) + k0)]);
    }
    out[i] = s0;
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = t0[((((a0 * 8) + a1) * 1024) + (a2 + 512))];
}

__global__ void t2(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = t0[((((a0 * 8) + a1) * 1024) + a2)];
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = (-t2[((((a0 * 8) + a1) * 512) + a2)]);
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = expf(t3[((((a0 * 8) + a1) * 512) + a2)]);
}

__global__ void t5(float* out, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = (1.0f + t4[((((a0 * 8) + a1) * 512) + a2)]);
}

__global__ void t6(float* out, const float* t2, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = (t2[((((a0 * 8) + a1) * 512) + a2)] / t5[((((a0 * 8) + a1) * 512) + a2)]);
}

__global__ void t7(float* out, const float* t6, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 98304) return;
    int a0 = (i / 4096);
    int a1 = ((i / 512) % 8);
    int a2 = (i % 512);
    out[i] = (t6[((((a0 * 8) + a1) * 512) + a2)] * t1[((((a0 * 8) + a1) * 512) + a2)]);
}

__global__ void t8(float* out, const int* chosen, const float* layer_down, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 196608) return;
    int a0 = (i / 8192);
    int a1 = ((i / 1024) % 8);
    int a2 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 512; k0++) {
        s0 += (layer_down[((((chosen[((a0 * 8) + a1)] * 1024) + a2) * 512) + k0)] * t7[((((a0 * 8) + a1) * 512) + k0)]);
    }
    out[i] = s0;
}

__global__ void t9(float* out, const int* chosen, const float* scores) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    out[i] = scores[((a0 * 32) + chosen[((a0 * 8) + a1)])];
}

__global__ void t10(float* out, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    float s0 = t9[(i * 8)];
    for (int k0 = 0; k0 < 8; k0++) {
        s0 = fmaxf(s0, t9[((i * 8) + k0)]);
    }
    out[i] = s0;
}

__global__ void t11(float* out, const float* t9, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    out[i] = (t9[((a0 * 8) + a1)] - t10[a0]);
}

__global__ void t12(float* out, const float* t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    out[i] = expf(t11[((a0 * 8) + a1)]);
}

__global__ void t13(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += t12[((i * 8) + k0)];
    }
    out[i] = s0;
}

__global__ void t14(float* out, const float* t12, const float* t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    out[i] = (t12[((a0 * 8) + a1)] / t13[a0]);
}

__global__ void t15(float* out, const float* t14, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += (t14[((a0 * 8) + k0)] * t8[((((a0 * 8) + k0) * 1024) + a1)]);
    }
    out[i] = s0;
}

__global__ void t16(float* out, const float* t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (t15[((a0 * 1024) + a1)] * 0.219999999f);
}

__global__ void ret(float* out, const float* x, const float* t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (x[((a0 * 1024) + a1)] + t16[((a0 * 1024) + a1)]);
}
