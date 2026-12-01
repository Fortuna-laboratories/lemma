__global__ void t2(float* out, const float* x, const float* model_l1_weight, const float* model_l1_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = model_l1_bias[a1];
    for (int k0 = 0; k0 < 784; k0++) {
        s0 += (x[((((a0 * 28) + (k0 / 28)) * 28) + (k0 % 28))] * model_l1_weight[((a1 * 784) + k0)]);
    }
    out[i] = s0;
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = fmaxf(t2[((a0 * 128) + a1)], 0.0f);
}

__global__ void t5(float* out, const float* t3, const float* model_l2_weight, const float* model_l2_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    float s0 = model_l2_bias[a1];
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += (t3[((a0 * 128) + k0)] * model_l2_weight[((a1 * 128) + k0)]);
    }
    out[i] = s0;
}

__global__ void t6(float* out, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = t5[(i * 10)];
    for (int k0 = 0; k0 < 10; k0++) {
        s0 = fmaxf(s0, t5[((i * 10) + k0)]);
    }
    out[i] = s0;
}

__global__ void t7(float* out, const float* t5, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t5[((a0 * 10) + a1)] - t6[a0]);
}

__global__ void t9(float* out, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 10; k0++) {
        s0 += expf(t7[((i * 10) + k0)]);
    }
    out[i] = s0;
}

__global__ void ret(float* out, const int* y, const float* t7, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (t7[((k0 * 10) + y[k0])] - logf(t9[k0]));
    }
    out[i] = (-(s0 * 0.25f));
}

__global__ void t26(float* out, const int* y, const float* t7, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    float scale = (-1.0f) * 0.25f;
    float target = (y[a0] == a1 ? scale : 0.0f);
    out[i] = target + (((scale * (-1.0f)) / t9[a0]) * expf(t7[a0 * 10 + a1]));
}

__global__ void t29(float* out, const float* t26, const float* model_l2_weight, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 10; k0++) {
        s0 += (t26[((a0 * 10) + k0)] * model_l2_weight[((k0 * 128) + a1)]);
    }
    out[i] = (s0 * (t2[((a0 * 128) + a1)] > 0.0f ? 1.0f : 0.0f));
}

__global__ void t31(float* out, const float* t29, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (t29[((k0 * 128) + a0)] * x[((((k0 * 28) + (a1 / 28)) * 28) + (a1 % 28))]);
    }
    out[i] = s0;
}

__global__ void t45(float* out, const float* t29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += t29[((k0 * 128) + i)];
    }
    out[i] = s0;
}

__global__ void t59(float* out, const float* t26, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (t26[((k0 * 10) + a0)] * t3[((k0 * 128) + a1)]);
    }
    out[i] = s0;
}

__global__ void t73(float* out, const float* t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += t26[((k0 * 10) + i)];
    }
    out[i] = s0;
}

__global__ void opt_b2t_new(float* out, const float* opt_b2t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (opt_b2t[0] * 0.999000013f);
}

__global__ void opt_b1t_new(float* out, const float* opt_b1t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (opt_b1t[0] * 0.899999976f);
}

__global__ void r2(float* out, const float* opt_b2t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f / (1.0f - opt_b2t_new[0]));
}

__global__ void r1(float* out, const float* opt_b1t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (-((1.0f / (1.0f - opt_b1t_new[0])) * 0.00100000005f));
}

__global__ void opt_v_0_new(float* out, const float* opt_v_0, const float* t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = ((opt_v_0[((a0 * 784) + a1)] * 0.999000013f) + ((t31[((a0 * 784) + a1)] * t31[((a0 * 784) + a1)]) * 0.00100000005f));
}

__global__ void opt_m_0_new(float* out, const float* opt_m_0, const float* t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = ((opt_m_0[((a0 * 784) + a1)] * 0.899999976f) + (t31[((a0 * 784) + a1)] * 0.100000001f));
}

__global__ void model_l1_weight_new(float* out, const float* model_l1_weight, const float* opt_m_0_new, const float* opt_v_0_new, const float* r1, const float* r2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (model_l1_weight[((a0 * 784) + a1)] + ((opt_m_0_new[((a0 * 784) + a1)] * r1[0]) / (sqrtf((opt_v_0_new[((a0 * 784) + a1)] * r2[0])) + 9.99999994e-09f)));
}

__global__ void opt_v_1_new(float* out, const float* opt_v_1, const float* t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = ((opt_v_1[i] * 0.999000013f) + ((t45[i] * t45[i]) * 0.00100000005f));
}

__global__ void opt_m_1_new(float* out, const float* opt_m_1, const float* t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = ((opt_m_1[i] * 0.899999976f) + (t45[i] * 0.100000001f));
}

__global__ void model_l1_bias_new(float* out, const float* model_l1_bias, const float* opt_m_1_new, const float* opt_v_1_new, const float* r1, const float* r2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (model_l1_bias[i] + ((opt_m_1_new[i] * r1[0]) / (sqrtf((opt_v_1_new[i] * r2[0])) + 9.99999994e-09f)));
}

__global__ void opt_v_2_new(float* out, const float* opt_v_2, const float* t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = ((opt_v_2[((a0 * 128) + a1)] * 0.999000013f) + ((t59[((a0 * 128) + a1)] * t59[((a0 * 128) + a1)]) * 0.00100000005f));
}

__global__ void opt_m_2_new(float* out, const float* opt_m_2, const float* t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = ((opt_m_2[((a0 * 128) + a1)] * 0.899999976f) + (t59[((a0 * 128) + a1)] * 0.100000001f));
}

__global__ void model_l2_weight_new(float* out, const float* model_l2_weight, const float* opt_m_2_new, const float* opt_v_2_new, const float* r1, const float* r2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (model_l2_weight[((a0 * 128) + a1)] + ((opt_m_2_new[((a0 * 128) + a1)] * r1[0]) / (sqrtf((opt_v_2_new[((a0 * 128) + a1)] * r2[0])) + 9.99999994e-09f)));
}

__global__ void opt_v_3_new(float* out, const float* opt_v_3, const float* t73) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = ((opt_v_3[i] * 0.999000013f) + ((t73[i] * t73[i]) * 0.00100000005f));
}

__global__ void opt_m_3_new(float* out, const float* opt_m_3, const float* t73) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = ((opt_m_3[i] * 0.899999976f) + (t73[i] * 0.100000001f));
}

__global__ void model_l2_bias_new(float* out, const float* model_l2_bias, const float* opt_m_3_new, const float* opt_v_3_new, const float* r1, const float* r2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (model_l2_bias[i] + ((opt_m_3_new[i] * r1[0]) / (sqrtf((opt_v_3_new[i] * r2[0])) + 9.99999994e-09f)));
}
