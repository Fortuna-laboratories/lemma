__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3136) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = x[((((a0 * 28) + (a1 / 28)) * 28) + (a1 % 28))];
}

__global__ void t1(float* out, const float* t0, const float* model_l1_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 784; k0++) {
        s0 += (t0[((a0 * 784) + k0)] * model_l1_weight[((a1 * 784) + k0)]);
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t1, const float* model_l1_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t1[((a0 * 128) + a1)] + model_l1_bias[a1]);
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = fmaxf(t2[((a0 * 128) + a1)], 0.0f);
}

__global__ void t4(float* out, const float* t3, const float* model_l2_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += (t3[((a0 * 128) + k0)] * model_l2_weight[((a1 * 128) + k0)]);
    }
    out[i] = s0;
}

__global__ void t5(float* out, const float* t4, const float* model_l2_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t4[((a0 * 10) + a1)] + model_l2_bias[a1]);
}

__global__ void t6(float* out, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = expf(t5[((a0 * 10) + a1)]);
}

__global__ void t7(float* out, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 10; k0++) {
        s0 += t6[((i * 10) + k0)];
    }
    out[i] = s0;
}

__global__ void t8(float* out, const float* t6, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t6[((a0 * 10) + a1)] / t7[a0]);
}

__global__ void t9(float* out, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = logf(t8[((a0 * 10) + a1)]);
}

__global__ void t10(float* out, const int* y, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = t9[((i * 10) + y[i])];
}

__global__ void t11(float* out, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += t10[k0];
    }
    out[i] = s0;
}

__global__ void t12(float* out, const float* t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t11[0] * 0.25f);
}

__global__ void ret(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (-t12[0]);
}

__global__ void opt_b2t_new(float* out, const float* opt_b2t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (opt_b2t[0] * 0.999000013f);
}

__global__ void t13(float* out, const float* opt_b2t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b2t_new[0]);
}

__global__ void t14(float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (-1.0f);
}

__global__ void t15(float* out, const float* t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t14[0] * 0.25f);
}

__global__ void t16(float* out, const float* t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = t15[0];
}

__global__ void t17(float* out, const int* y, const float* t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (y[a0] == a1 ? t16[a0] : 0.0f);
}

__global__ void t18(float* out, const float* t17, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t17[((a0 * 10) + a1)] / t8[((a0 * 10) + a1)]);
}

__global__ void t19(float* out, const float* t18, const float* t6, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 10; k0++) {
        s0 += (t18[((i * 10) + k0)] * (t6[((i * 10) + k0)] * (-((1.0f / t7[i]) / t7[i]))));
    }
    out[i] = s0;
}

__global__ void t20(float* out, const float* t19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = t19[a0];
}

__global__ void t21(float* out, const float* t18, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t18[((a0 * 10) + a1)] / t7[a0]);
}

__global__ void t22(float* out, const float* t21, const float* t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t21[((a0 * 10) + a1)] + t20[((a0 * 10) + a1)]);
}

__global__ void t23(float* out, const float* t22, const float* t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = (t22[((a0 * 10) + a1)] * expf(t5[((a0 * 10) + a1)]));
}

__global__ void t24(float* out, const float* t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    int a0 = (i / 10);
    int a1 = (i % 10);
    out[i] = t23[((a0 * 10) + a1)];
}

__global__ void t25(float* out, const float* t24, const float* model_l2_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 10; k0++) {
        s0 += (t24[((a0 * 10) + k0)] * model_l2_weight[((k0 * 128) + a1)]);
    }
    out[i] = s0;
}

__global__ void t26(float* out, const float* t25, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t25[((a0 * 128) + a1)] * (t2[((a0 * 128) + a1)] > 0.0f ? 1.0f : 0.0f));
}

__global__ void t27(float* out, const float* t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = t26[((a0 * 128) + a1)];
}

__global__ void t28(float* out, const float* t27, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (t27[((k0 * 128) + a0)] * t0[((k0 * 784) + a1)]);
    }
    out[i] = s0;
}

__global__ void t29(float* out, const float* t28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t28[((a0 * 784) + a1)] * t28[((a0 * 784) + a1)]);
}

__global__ void t30(float* out, const float* t29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t29[((a0 * 784) + a1)] * 0.00100000005f);
}

__global__ void t31(float* out, const float* opt_v_0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (opt_v_0[((a0 * 784) + a1)] * 0.999000013f);
}

__global__ void opt_v_0_new(float* out, const float* t31, const float* t30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t31[((a0 * 784) + a1)] + t30[((a0 * 784) + a1)]);
}

__global__ void t32(float* out, const float* opt_v_0_new, const float* t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (opt_v_0_new[((a0 * 784) + a1)] / t13[0]);
}

__global__ void t33(float* out, const float* t32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = sqrtf(t32[((a0 * 784) + a1)]);
}

__global__ void t34(float* out, const float* t33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t33[((a0 * 784) + a1)] + 9.99999994e-09f);
}

__global__ void opt_b1t_new(float* out, const float* opt_b1t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (opt_b1t[0] * 0.899999976f);
}

__global__ void t35(float* out, const float* opt_b1t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b1t_new[0]);
}

__global__ void t36(float* out, const float* t28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t28[((a0 * 784) + a1)] * 0.100000001f);
}

__global__ void t37(float* out, const float* opt_m_0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (opt_m_0[((a0 * 784) + a1)] * 0.899999976f);
}

__global__ void opt_m_0_new(float* out, const float* t37, const float* t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t37[((a0 * 784) + a1)] + t36[((a0 * 784) + a1)]);
}

__global__ void t38(float* out, const float* opt_m_0_new, const float* t35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (opt_m_0_new[((a0 * 784) + a1)] / t35[0]);
}

__global__ void t39(float* out, const float* t38, const float* t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t38[((a0 * 784) + a1)] / t34[((a0 * 784) + a1)]);
}

__global__ void t40(float* out, const float* t39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (t39[((a0 * 784) + a1)] * 0.00100000005f);
}

__global__ void model_l1_weight_new(float* out, const float* model_l1_weight, const float* t40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 100352) return;
    int a0 = (i / 784);
    int a1 = (i % 784);
    out[i] = (model_l1_weight[((a0 * 784) + a1)] - t40[((a0 * 784) + a1)]);
}

__global__ void t41(float* out, const float* opt_b2t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b2t_new[0]);
}

__global__ void t42(float* out, const float* t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += t26[((k0 * 128) + i)];
    }
    out[i] = s0;
}

__global__ void t43(float* out, const float* t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t42[i] * t42[i]);
}

__global__ void t44(float* out, const float* t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t43[i] * 0.00100000005f);
}

__global__ void t45(float* out, const float* opt_v_1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (opt_v_1[i] * 0.999000013f);
}

__global__ void opt_v_1_new(float* out, const float* t45, const float* t44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t45[i] + t44[i]);
}

__global__ void t46(float* out, const float* opt_v_1_new, const float* t41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (opt_v_1_new[i] / t41[0]);
}

__global__ void t47(float* out, const float* t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = sqrtf(t46[i]);
}

__global__ void t48(float* out, const float* t47) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t47[i] + 9.99999994e-09f);
}

__global__ void t49(float* out, const float* opt_b1t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b1t_new[0]);
}

__global__ void t50(float* out, const float* t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t42[i] * 0.100000001f);
}

__global__ void t51(float* out, const float* opt_m_1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (opt_m_1[i] * 0.899999976f);
}

__global__ void opt_m_1_new(float* out, const float* t51, const float* t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t51[i] + t50[i]);
}

__global__ void t52(float* out, const float* opt_m_1_new, const float* t49) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (opt_m_1_new[i] / t49[0]);
}

__global__ void t53(float* out, const float* t52, const float* t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t52[i] / t48[i]);
}

__global__ void t54(float* out, const float* t53) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t53[i] * 0.00100000005f);
}

__global__ void model_l1_bias_new(float* out, const float* model_l1_bias, const float* t54) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (model_l1_bias[i] - t54[i]);
}

__global__ void t55(float* out, const float* opt_b2t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b2t_new[0]);
}

__global__ void t56(float* out, const float* t24, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (t24[((k0 * 10) + a0)] * t3[((k0 * 128) + a1)]);
    }
    out[i] = s0;
}

__global__ void t57(float* out, const float* t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t56[((a0 * 128) + a1)] * t56[((a0 * 128) + a1)]);
}

__global__ void t58(float* out, const float* t57) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t57[((a0 * 128) + a1)] * 0.00100000005f);
}

__global__ void t59(float* out, const float* opt_v_2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (opt_v_2[((a0 * 128) + a1)] * 0.999000013f);
}

__global__ void opt_v_2_new(float* out, const float* t59, const float* t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t59[((a0 * 128) + a1)] + t58[((a0 * 128) + a1)]);
}

__global__ void t60(float* out, const float* opt_v_2_new, const float* t55) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (opt_v_2_new[((a0 * 128) + a1)] / t55[0]);
}

__global__ void t61(float* out, const float* t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = sqrtf(t60[((a0 * 128) + a1)]);
}

__global__ void t62(float* out, const float* t61) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t61[((a0 * 128) + a1)] + 9.99999994e-09f);
}

__global__ void t63(float* out, const float* opt_b1t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b1t_new[0]);
}

__global__ void t64(float* out, const float* t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t56[((a0 * 128) + a1)] * 0.100000001f);
}

__global__ void t65(float* out, const float* opt_m_2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (opt_m_2[((a0 * 128) + a1)] * 0.899999976f);
}

__global__ void opt_m_2_new(float* out, const float* t65, const float* t64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t65[((a0 * 128) + a1)] + t64[((a0 * 128) + a1)]);
}

__global__ void t66(float* out, const float* opt_m_2_new, const float* t63) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (opt_m_2_new[((a0 * 128) + a1)] / t63[0]);
}

__global__ void t67(float* out, const float* t66, const float* t62) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t66[((a0 * 128) + a1)] / t62[((a0 * 128) + a1)]);
}

__global__ void t68(float* out, const float* t67) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t67[((a0 * 128) + a1)] * 0.00100000005f);
}

__global__ void model_l2_weight_new(float* out, const float* model_l2_weight, const float* t68) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1280) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (model_l2_weight[((a0 * 128) + a1)] - t68[((a0 * 128) + a1)]);
}

__global__ void t69(float* out, const float* opt_b2t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b2t_new[0]);
}

__global__ void t70(float* out, const float* t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += t23[((k0 * 10) + i)];
    }
    out[i] = s0;
}

__global__ void t71(float* out, const float* t70) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t70[i] * t70[i]);
}

__global__ void t72(float* out, const float* t71) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t71[i] * 0.00100000005f);
}

__global__ void t73(float* out, const float* opt_v_3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (opt_v_3[i] * 0.999000013f);
}

__global__ void opt_v_3_new(float* out, const float* t73, const float* t72) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t73[i] + t72[i]);
}

__global__ void t74(float* out, const float* opt_v_3_new, const float* t69) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (opt_v_3_new[i] / t69[0]);
}

__global__ void t75(float* out, const float* t74) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = sqrtf(t74[i]);
}

__global__ void t76(float* out, const float* t75) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t75[i] + 9.99999994e-09f);
}

__global__ void t77(float* out, const float* opt_b1t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (1.0f - opt_b1t_new[0]);
}

__global__ void t78(float* out, const float* t70) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t70[i] * 0.100000001f);
}

__global__ void t79(float* out, const float* opt_m_3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (opt_m_3[i] * 0.899999976f);
}

__global__ void opt_m_3_new(float* out, const float* t79, const float* t78) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t79[i] + t78[i]);
}

__global__ void t80(float* out, const float* opt_m_3_new, const float* t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (opt_m_3_new[i] / t77[0]);
}

__global__ void t81(float* out, const float* t80, const float* t76) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t80[i] / t76[i]);
}

__global__ void t82(float* out, const float* t81) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (t81[i] * 0.00100000005f);
}

__global__ void model_l2_bias_new(float* out, const float* model_l2_bias, const float* t82) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10) return;
    out[i] = (model_l2_bias[i] - t82[i]);
}
