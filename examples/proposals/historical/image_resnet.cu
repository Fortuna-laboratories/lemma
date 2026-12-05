__global__ void t1(float* out, const float* x, const float* stem) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1568) return;
    int a1 = (i / 196);
    int a2 = ((i / 14) % 14);
    int a3 = (i % 14);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 3; k1++) {
            float s2 = 0.0f;
            for (int k2 = 0; k2 < 3; k2++) {
                s2 += (x[((((k0 * 16) + (a2 + k1)) * 16) + (a3 + k2))] * stem[((((((a1 * 3) + k0) * 3) + k1) * 3) + k2)]);
            }
            s1 += s2;
        }
        s0 += s1;
    }
    out[i] = fmaxf(s0, 0.0f);
}

__global__ void t5(float* out, const float* t1, const float* a1_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1152) return;
    int a1 = (i / 144);
    int a2 = ((i / 12) % 12);
    int a3 = (i % 12);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 3; k1++) {
            float s2 = 0.0f;
            for (int k2 = 0; k2 < 3; k2++) {
                s2 += (t1[((((k0 * 14) + (a2 + k1)) * 14) + (a3 + k2))] * a1_[((((((a1 * 8) + k0) * 3) + k1) * 3) + k2)]);
            }
            s1 += s2;
        }
        s0 += s1;
    }
    out[i] = fmaxf(s0, 0.0f);
}

__global__ void t8(float* out, const float* t5, const float* a2_, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 800) return;
    int a1 = (i / 100);
    int a2 = ((i / 10) % 10);
    int a3 = (i % 10);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 3; k1++) {
            float s2 = 0.0f;
            for (int k2 = 0; k2 < 3; k2++) {
                s2 += (t5[((((k0 * 12) + (a2 + k1)) * 12) + (a3 + k2))] * a2_[((((((a1 * 8) + k0) * 3) + k1) * 3) + k2)]);
            }
            s1 += s2;
        }
        s0 += s1;
    }
    out[i] = fmaxf((s0 + t1[((((a1 * 14) + (a2 + 2)) * 14) + (a3 + 2))]), 0.0f);
}

__global__ void t12(float* out, const float* t8, const float* b1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 8) % 8);
    int a3 = (i % 8);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 3; k1++) {
            float s2 = 0.0f;
            for (int k2 = 0; k2 < 3; k2++) {
                s2 += (t8[((((k0 * 10) + (a2 + k1)) * 10) + (a3 + k2))] * b1[((((((a1 * 8) + k0) * 3) + k1) * 3) + k2)]);
            }
            s1 += s2;
        }
        s0 += s1;
    }
    out[i] = fmaxf(s0, 0.0f);
}

__global__ void t15(float* out, const float* t12, const float* b2, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 288) return;
    int a1 = (i / 36);
    int a2 = ((i / 6) % 6);
    int a3 = (i % 6);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 3; k1++) {
            float s2 = 0.0f;
            for (int k2 = 0; k2 < 3; k2++) {
                s2 += (t12[((((k0 * 8) + (a2 + k1)) * 8) + (a3 + k2))] * b2[((((((a1 * 8) + k0) * 3) + k1) * 3) + k2)]);
            }
            s1 += s2;
        }
        s0 += s1;
    }
    out[i] = fmaxf((s0 + t8[((((a1 * 10) + (a2 + 2)) * 10) + (a3 + 2))]), 0.0f);
}

__global__ void t19(float* out, const float* t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 6; k1++) {
            s1 += t15[((((i * 6) + k0) * 6) + k1)];
        }
        s0 += (s1 * (1.0f / 6.0f));
    }
    out[i] = (s0 * (1.0f / 6.0f));
}

__global__ void ret(float* out, const float* t19, const float* head, const float* bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 8; k0++) {
        s0 += (t19[k0] * head[((k0 * 10) + i)]);
    }
    out[i] = (s0 + bias[i]);
}