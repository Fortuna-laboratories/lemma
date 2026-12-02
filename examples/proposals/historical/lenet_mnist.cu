__global__ void t2(float* out, const float* x, const float* k1_, const float* b1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3456) return;
    int a1 = (i / 576);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 5; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 5; k1++) {
            s1 += (x[(((a2 + k0) * 28) + (a3 + k1))] * k1_[((((a1 * 5) + k0) * 5) + k1)]);
        }
        s0 += s1;
    }
    out[i] = fmaxf((s0 + b1[a1]), 0.0f);
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 864) return;
    int a1 = (i / 144);
    int a2 = ((i / 12) % 12);
    int a3 = (i % 12);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 2; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 2; k1++) {
            s1 += t2[((((a1 * 24) + ((a2 * 2) + k0)) * 24) + ((a3 * 2) + k1))];
        }
        s0 += s1;
    }
    out[i] = (0.25f * s0);
}

__global__ void t6(float* out, const float* t3, const float* k2_, const float* b2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 64);
    int a2 = ((i / 8) % 8);
    int a3 = (i % 8);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 5; k1++) {
            float s2 = 0.0f;
            for (int k2 = 0; k2 < 5; k2++) {
                s2 += (t3[((((k0 * 12) + (a2 + k1)) * 12) + (a3 + k2))] * k2_[((((((a1 * 6) + k0) * 5) + k1) * 5) + k2)]);
            }
            s1 += s2;
        }
        s0 += s1;
    }
    out[i] = fmaxf((s0 + b2[a1]), 0.0f);
}

__global__ void t7(float* out, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 16);
    int a2 = ((i / 4) % 4);
    int a3 = (i % 4);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 2; k0++) {
        float s1 = 0.0f;
        for (int k1 = 0; k1 < 2; k1++) {
            s1 += t6[((((a1 * 8) + ((a2 * 2) + k0)) * 8) + ((a3 * 2) + k1))];
        }
        s0 += s1;
    }
    out[i] = (0.25f * s0);
}

__global__ void t11(float* out, const float* t7, const float* w3, const float* b3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 120) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 256; k0++) {
        s0 += (t7[(((((k0 / 16) * 4) + ((k0 / 4) % 4)) * 4) + (k0 % 4))] * w3[((k0 * 120) + i)]);
    }
    out[i] = fmaxf((s0 + b3[i]), 0.0f);
}

__global__ void t14(float* out, const float* t11, const float* w4, const float* b4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 84) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 120; k0++) {
        s0 += (t11[k0] * w4[((k0 * 84) + i)]);
    }
    out[i] = fmaxf((s0 + b4[i]), 0.0f);
}

__global__ void ret(float* out, const float* t14, const float* w5, const float* b5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 84; k0++) {
        s0 += (t14[k0] * w5[((k0 * 10) + i)]);
    }
    out[i] = (s0 + b5[i]);
}