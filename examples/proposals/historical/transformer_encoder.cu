__global__ void t0(float* out, const float* x, const float* positions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 192);
    int a1 = (i % 192);
    out[i] = (x[((a0 * 192) + a1)] + positions[((a0 * 192) + a1)]);
}

__global__ void t1(float* out, const float* t0, const float* wv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += (t0[((a1 * 192) + k0)] * wv[((((k0 * 3) + a0) * 64) + a2)]);
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t0, const float* wk) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += (t0[((a1 * 192) + k0)] * wk[((((k0 * 3) + a0) * 64) + a2)]);
    }
    out[i] = s0;
}

__global__ void t3(float* out, const float* t0, const float* wq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += (t0[((a1 * 192) + k0)] * wq[((((k0 * 3) + a0) * 64) + a2)]);
    }
    out[i] = s0;
}

__global__ void t5(float* out, const float* t3, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 64);
    int a1 = ((i / 8) % 8);
    int a2 = (i % 8);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 64; k0++) {
        s0 += (t3[((((a0 * 8) + a1) * 64) + k0)] * t2[((((a0 * 8) + a2) * 64) + k0)]);
    }
    out[i] = (s0 * 0.125f);
}

__global__ void t6(float* out, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    float s0 = t5[(((a0 * 8) + a1) * 8)];
    for (int k0 = 0; k0 < 8; k0++) {
        s0 = fmaxf(s0, t5[((((a0 * 8) + a1) * 8) + k0)]);
    }
    out[i] = s0;
}

__global__ void t8(float* out, const float* t5, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 64);
    int a1 = ((i / 8) % 8);
    int a2 = (i % 8);
    out[i] = expf(t5[((((a0 * 8) + a1) * 8) + a2)] - t6[((a0 * 8) + a1)]);
}

__global__ void t9(float* out, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += t8[((((a0 * 8) + a1) * 8) + k0)];
    }
    out[i] = s0;
}

__global__ void t10(float* out, const float* t8, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 64);
    int a1 = ((i / 8) % 8);
    int a2 = (i % 8);
    out[i] = (t8[((((a0 * 8) + a1) * 8) + a2)] / t9[((a0 * 8) + a1)]);
}

__global__ void t11(float* out, const float* t10, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += (t10[((((a0 * 8) + a1) * 8) + k0)] * t1[((((a0 * 8) + k0) * 64) + a2)]);
    }
    out[i] = s0;
}

__global__ void t13(float* out, const float* t0, const float* t11, const float* wo) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 192);
    int a1 = (i % 192);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 64; k1++) {
            s1 += (t11[((((k0 * 8) + a0) * 64) + k1)] * wo[((((k0 * 64) + k1) * 192) + a1)]);
        }
        s0 += s1;
    }
    out[i] = (t0[((a0 * 192) + a1)] + s0);
}

__global__ void t15(float* out, const float* t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += t13[((i * 192) + k0)];
    }
    out[i] = (s0 * (1.0f / 192.0f));
}

__global__ void t16(float* out, const float* t13, const float* t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 192);
    int a1 = (i % 192);
    out[i] = (t13[((a0 * 192) + a1)] - t15[a0]);
}

__global__ void t21(float* out, const float* t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        float v = t16[((i * 192) + k0)];
        s0 += (v * v);
    }
    out[i] = sqrtf((s0 * (1.0f / 192.0f)) + 9.99999975e-06f);
}

__global__ void t24(float* out, const float* t16, const float* t21, const float* gain1, const float* bias1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 192);
    int a1 = (i % 192);
    out[i] = (((t16[((a0 * 192) + a1)] / t21[a0]) * gain1[a1]) + bias1[a1]);
}

__global__ void t27(float* out, const float* t24, const float* up, const float* up_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 768);
    int a1 = (i % 768);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += (t24[((a0 * 192) + k0)] * up[((k0 * 768) + a1)]);
    }
    out[i] = fmaxf((s0 + up_bias[a1]), 0.0f);
}

__global__ void t30(float* out, const float* t24, const float* t27, const float* down, const float* down_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 192);
    int a1 = (i % 192);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 768; k0++) {
        s0 += (t27[((a0 * 768) + k0)] * down[((k0 * 192) + a1)]);
    }
    out[i] = (t24[((a0 * 192) + a1)] + (s0 + down_bias[a1]));
}

__global__ void t32(float* out, const float* t30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += t30[((i * 192) + k0)];
    }
    out[i] = (s0 * (1.0f / 192.0f));
}

__global__ void t33(float* out, const float* t30, const float* t32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 192);
    int a1 = (i % 192);
    out[i] = (t30[((a0 * 192) + a1)] - t32[a0]);
}

__global__ void t38(float* out, const float* t33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        float v = t33[((i * 192) + k0)];
        s0 += (v * v);
    }
    out[i] = sqrtf((s0 * (1.0f / 192.0f)) + 9.99999975e-06f);
}

__global__ void t43(float* out, const float* t33, const float* t38, const float* gain2, const float* bias2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    float g = gain2[i];
    float b = bias2[i];
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += (((t33[((k0 * 192) + i)] / t38[k0]) * g) + b);
    }
    out[i] = (s0 * 0.125f);
}

__global__ void ret(float* out, const float* t43, const float* classifier, const float* class_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 192; k0++) {
        s0 += (t43[k0] * classifier[((k0 * 10) + i)]);
    }
    out[i] = (s0 + class_bias[i]);
}