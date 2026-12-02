__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (x[((a0 * 896) + a1)] * x[((a0 * 896) + a1)]);
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += t0[((i * 896) + k0)];
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t1[i] * 0.00111607148f);
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t2[i] + 9.99999997e-07f);
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = sqrtf(t3[i]);
}

__global__ void t5(float* out, const float* x, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (x[((a0 * 896) + a1)] / t4[a0]);
}

__global__ void t6(float* out, const float* t5, const float* layer_ln1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (t5[((a0 * 896) + a1)] * layer_ln1[a1]);
}

__global__ void t7(float* out, const float* t6, const float* layer_v_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (t6[((a0 * 896) + k0)] * layer_v_weight[((a1 * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t8(float* out, const float* t7, const float* layer_v_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t7[((a0 * 128) + a1)] + layer_v_bias[a1]);
}

__global__ void t9(float* out, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    int a0 = (i / 128);
    int a1 = ((i / 64) % 2);
    int a2 = (i % 64);
    out[i] = t8[((a0 * 128) + ((a1 * 64) + a2))];
}

__global__ void t10(float* out, const float* t6, const float* layer_k_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (t6[((a0 * 896) + k0)] * layer_k_weight[((a1 * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t11(float* out, const float* t10, const float* layer_k_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    int a0 = (i / 128);
    int a1 = (i % 128);
    out[i] = (t10[((a0 * 128) + a1)] + layer_k_bias[a1]);
}

__global__ void t12(float* out, const float* t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    int a0 = (i / 128);
    int a1 = ((i / 64) % 2);
    int a2 = (i % 64);
    out[i] = t11[((a0 * 128) + ((a1 * 64) + a2))];
}

__global__ void t13(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = t12[((((a0 * 2) + a1) * 64) + a2)];
}

__global__ void t14(float* out, const float* t13, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t13[((((a0 * 2) + a1) * 32) + a2)] * sin[((a0 * 32) + a2)]);
}

__global__ void t15(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = t12[((((a0 * 2) + a1) * 64) + (a2 + 32))];
}

__global__ void t16(float* out, const float* t15, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t15[((((a0 * 2) + a1) * 32) + a2)] * cos[((a0 * 32) + a2)]);
}

__global__ void t17(float* out, const float* t16, const float* t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t16[((((a0 * 2) + a1) * 32) + a2)] + t14[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void t18(float* out, const float* t6, const float* layer_q_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (t6[((a0 * 896) + k0)] * layer_q_weight[((a1 * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t19(float* out, const float* t18, const float* layer_q_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (t18[((a0 * 896) + a1)] + layer_q_bias[a1]);
}

__global__ void t20(float* out, const float* t19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = ((i / 448) % 2);
    int a2 = ((i / 64) % 7);
    int a3 = (i % 64);
    out[i] = t19[((a0 * 896) + (((a1 * 448) + (a2 * 64)) + a3))];
}

__global__ void t21(float* out, const float* t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = t20[((((((a0 * 2) + a1) * 7) + a2) * 64) + a3)];
}

__global__ void t22(float* out, const float* t21, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t21[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)] * sin[((a0 * 32) + a3)]);
}

__global__ void t23(float* out, const float* t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = t20[((((((a0 * 2) + a1) * 7) + a2) * 64) + (a3 + 32))];
}

__global__ void t24(float* out, const float* t23, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t23[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)] * cos[((a0 * 32) + a3)]);
}

__global__ void t25(float* out, const float* t24, const float* t22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t24[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)] + t22[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)]);
}

__global__ void t26(float* out, const float* t25, const float* t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t25[((((((a2 * 2) + a0) * 7) + a1) * 32) + k0)] * t17[((((a3 * 2) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t27(float* out, const float* t15, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t15[((((a0 * 2) + a1) * 32) + a2)] * sin[((a0 * 32) + a2)]);
}

__global__ void t28(float* out, const float* t13, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t13[((((a0 * 2) + a1) * 32) + a2)] * cos[((a0 * 32) + a2)]);
}

__global__ void t29(float* out, const float* t28, const float* t27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1536) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t28[((((a0 * 2) + a1) * 32) + a2)] - t27[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void t30(float* out, const float* t23, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t23[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)] * sin[((a0 * 32) + a3)]);
}

__global__ void t31(float* out, const float* t21, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t21[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)] * cos[((a0 * 32) + a3)]);
}

__global__ void t32(float* out, const float* t31, const float* t30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10752) return;
    int a0 = (i / 448);
    int a1 = ((i / 224) % 2);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t31[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)] - t30[((((((a0 * 2) + a1) * 7) + a2) * 32) + a3)]);
}

__global__ void t33(float* out, const float* t32, const float* t29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t32[((((((a2 * 2) + a0) * 7) + a1) * 32) + k0)] * t29[((((a3 * 2) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t34(float* out, const float* t33, const float* t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t33[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)] + t26[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)]);
}

__global__ void t35(float* out, const float* t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t34[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)] * 0.125f);
}

__global__ void t36(float* out, const float* t35, const float* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t35[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)] + mask[((a2 * 24) + a3)]);
}

__global__ void t37(float* out, const float* t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 336) return;
    int a0 = (i / 168);
    int a1 = ((i / 24) % 7);
    int a2 = (i % 24);
    float s0 = t36[(((((a0 * 7) + a1) * 24) + a2) * 24)];
    for (int k0 = 0; k0 < 24; k0++) {
        s0 = fmaxf(s0, t36[((((((a0 * 7) + a1) * 24) + a2) * 24) + k0)]);
    }
    out[i] = s0;
}

__global__ void t38(float* out, const float* t36, const float* t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t36[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)] - t37[((((a0 * 7) + a1) * 24) + a2)]);
}

__global__ void t39(float* out, const float* t38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = expf(t38[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)]);
}

__global__ void t40(float* out, const float* t39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 336) return;
    int a0 = (i / 168);
    int a1 = ((i / 24) % 7);
    int a2 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 24; k0++) {
        s0 += t39[((((((a0 * 7) + a1) * 24) + a2) * 24) + k0)];
    }
    out[i] = s0;
}

__global__ void t41(float* out, const float* t39, const float* t40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8064) return;
    int a0 = (i / 4032);
    int a1 = ((i / 576) % 7);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t39[((((((a0 * 7) + a1) * 24) + a2) * 24) + a3)] / t40[((((a0 * 7) + a1) * 24) + a2)]);
}

__global__ void t42(float* out, const float* t41, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = ((i / 448) % 2);
    int a2 = ((i / 64) % 7);
    int a3 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 24; k0++) {
        s0 += (t41[((((((a1 * 7) + a2) * 24) + a0) * 24) + k0)] * t9[((((k0 * 2) + a1) * 64) + a3)]);
    }
    out[i] = s0;
}

__global__ void t43(float* out, const float* t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = t42[((((((a0 * 2) + (a1 / 448)) * 7) + ((a1 / 64) % 7)) * 64) + (a1 % 64))];
}

__global__ void t44(float* out, const float* layer_o_weight, const float* t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (layer_o_weight[((a1 * 896) + k0)] * t43[((a0 * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t45(float* out, const float* x, const float* t44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (x[((a0 * 896) + a1)] + t44[((a0 * 896) + a1)]);
}

__global__ void t46(float* out, const float* t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (t45[((a0 * 896) + a1)] * t45[((a0 * 896) + a1)]);
}

__global__ void t47(float* out, const float* t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += t46[((i * 896) + k0)];
    }
    out[i] = s0;
}

__global__ void t48(float* out, const float* t47) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t47[i] * 0.00111607148f);
}

__global__ void t49(float* out, const float* t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t48[i] + 9.99999997e-07f);
}

__global__ void t50(float* out, const float* t49) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = sqrtf(t49[i]);
}

__global__ void t51(float* out, const float* t45, const float* t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (t45[((a0 * 896) + a1)] / t50[a0]);
}

__global__ void t52(float* out, const float* t51, const float* layer_ln2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (t51[((a0 * 896) + a1)] * layer_ln2[a1]);
}

__global__ void t53(float* out, const float* layer_up_weight, const float* t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (layer_up_weight[((a1 * 896) + k0)] * t52[((a0 * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t54(float* out, const float* layer_gate_weight, const float* t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (layer_gate_weight[((a1 * 896) + k0)] * t52[((a0 * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t55(float* out, const float* t54) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    out[i] = (-t54[((a0 * 4864) + a1)]);
}

__global__ void t56(float* out, const float* t55) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    out[i] = expf(t55[((a0 * 4864) + a1)]);
}

__global__ void t57(float* out, const float* t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    out[i] = (1.0f + t56[((a0 * 4864) + a1)]);
}

__global__ void t58(float* out, const float* t54, const float* t57) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    out[i] = (t54[((a0 * 4864) + a1)] / t57[((a0 * 4864) + a1)]);
}

__global__ void t59(float* out, const float* t58, const float* t53) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 116736) return;
    int a0 = (i / 4864);
    int a1 = (i % 4864);
    out[i] = (t58[((a0 * 4864) + a1)] * t53[((a0 * 4864) + a1)]);
}

__global__ void t60(float* out, const float* layer_down_weight, const float* t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4864; k0++) {
        s0 += (layer_down_weight[((a1 * 4864) + k0)] * t59[((a0 * 4864) + k0)]);
    }
    out[i] = s0;
}

__global__ void ret(float* out, const float* t45, const float* t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = (t45[((a0 * 896) + a1)] + t60[((a0 * 896) + a1)]);
}
