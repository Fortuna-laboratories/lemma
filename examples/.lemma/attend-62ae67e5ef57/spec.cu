__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (x[((a0 * 1024) + a1)] * x[((a0 * 1024) + a1)]);
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += t0[((i * 1024) + k0)];
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t1[i] * 0.0009765625f);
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
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (x[((a0 * 1024) + a1)] / t4[a0]);
}

__global__ void t6(float* out, const float* t5, const float* layer_ln1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (t5[((a0 * 1024) + a1)] * layer_ln1[a1]);
}

__global__ void t7(float* out, const float* layer_v_weight, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = (i % 512);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_v_weight[((a1 * 1024) + k0)] * t6[((a0 * 1024) + k0)]);
    }
    out[i] = s0;
}

__global__ void t8(float* out, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    out[i] = t7[((a0 * 512) + ((a1 * 64) + a2))];
}

__global__ void t9(float* out, const float* layer_k_weight, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = (i % 512);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_k_weight[((a1 * 1024) + k0)] * t6[((a0 * 1024) + k0)]);
    }
    out[i] = s0;
}

__global__ void t10(float* out, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    out[i] = t9[((a0 * 512) + ((a1 * 64) + a2))];
}

__global__ void t11(float* out, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = t10[((((a0 * 8) + a1) * 64) + a2)];
}

__global__ void t12(float* out, const float* t11, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t11[((((a0 * 8) + a1) * 32) + a2)] * sin[((a0 * 32) + a2)]);
}

__global__ void t13(float* out, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = t10[((((a0 * 8) + a1) * 64) + (a2 + 32))];
}

__global__ void t14(float* out, const float* t13, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t13[((((a0 * 8) + a1) * 32) + a2)] * cos[((a0 * 32) + a2)]);
}

__global__ void t15(float* out, const float* t14, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t14[((((a0 * 8) + a1) * 32) + a2)] + t12[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t16(float* out, const float* layer_q_weight, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_q_weight[((a1 * 1024) + k0)] * t6[((a0 * 1024) + k0)]);
    }
    out[i] = s0;
}

__global__ void t17(float* out, const float* t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 128) % 8);
    int a2 = ((i / 64) % 2);
    int a3 = (i % 64);
    out[i] = t16[((a0 * 1024) + (((a1 * 128) + (a2 * 64)) + a3))];
}

__global__ void t18(float* out, const float* t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = t17[((((((a0 * 8) + a1) * 2) + a2) * 64) + a3)];
}

__global__ void t19(float* out, const float* t18, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t18[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)] * sin[((a0 * 32) + a3)]);
}

__global__ void t20(float* out, const float* t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = t17[((((((a0 * 8) + a1) * 2) + a2) * 64) + (a3 + 32))];
}

__global__ void t21(float* out, const float* t20, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t20[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)] * cos[((a0 * 32) + a3)]);
}

__global__ void t22(float* out, const float* t21, const float* t19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t21[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)] + t19[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)]);
}

__global__ void t23(float* out, const float* t22, const float* t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t22[((((((a2 * 8) + a0) * 2) + a1) * 32) + k0)] * t15[((((a3 * 8) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t24(float* out, const float* t13, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t13[((((a0 * 8) + a1) * 32) + a2)] * sin[((a0 * 32) + a2)]);
}

__global__ void t25(float* out, const float* t11, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t11[((((a0 * 8) + a1) * 32) + a2)] * cos[((a0 * 32) + a2)]);
}

__global__ void t26(float* out, const float* t25, const float* t24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t25[((((a0 * 8) + a1) * 32) + a2)] - t24[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t27(float* out, const float* t20, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t20[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)] * sin[((a0 * 32) + a3)]);
}

__global__ void t28(float* out, const float* t18, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t18[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)] * cos[((a0 * 32) + a3)]);
}

__global__ void t29(float* out, const float* t28, const float* t27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12288) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t28[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)] - t27[((((((a0 * 8) + a1) * 2) + a2) * 32) + a3)]);
}

__global__ void t30(float* out, const float* t29, const float* t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t29[((((((a2 * 8) + a0) * 2) + a1) * 32) + k0)] * t26[((((a3 * 8) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t31(float* out, const float* t30, const float* t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t30[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)] + t23[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)]);
}

__global__ void t32(float* out, const float* t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t31[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)] * 0.015625f);
}

__global__ void t33(float* out, const float* t32, const float* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t32[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)] + mask[((a2 * 24) + a3)]);
}

__global__ void t34(float* out, const float* t33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 384) return;
    int a0 = (i / 48);
    int a1 = ((i / 24) % 2);
    int a2 = (i % 24);
    float s0 = t33[(((((a0 * 2) + a1) * 24) + a2) * 24)];
    for (int k0 = 0; k0 < 24; k0++) {
        s0 = fmaxf(s0, t33[((((((a0 * 2) + a1) * 24) + a2) * 24) + k0)]);
    }
    out[i] = s0;
}

__global__ void t35(float* out, const float* t33, const float* t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t33[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)] - t34[((((a0 * 2) + a1) * 24) + a2)]);
}

__global__ void t36(float* out, const float* t35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = expf(t35[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)]);
}

__global__ void t37(float* out, const float* t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 384) return;
    int a0 = (i / 48);
    int a1 = ((i / 24) % 2);
    int a2 = (i % 24);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 24; k0++) {
        s0 += t36[((((((a0 * 2) + a1) * 24) + a2) * 24) + k0)];
    }
    out[i] = s0;
}

__global__ void t38(float* out, const float* t36, const float* t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9216) return;
    int a0 = (i / 1152);
    int a1 = ((i / 576) % 2);
    int a2 = ((i / 24) % 24);
    int a3 = (i % 24);
    out[i] = (t36[((((((a0 * 2) + a1) * 24) + a2) * 24) + a3)] / t37[((((a0 * 2) + a1) * 24) + a2)]);
}

__global__ void t39(float* out, const float* t38, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 128) % 8);
    int a2 = ((i / 64) % 2);
    int a3 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 24; k0++) {
        s0 += (t38[((((((a1 * 2) + a2) * 24) + a0) * 24) + k0)] * t8[((((k0 * 8) + a1) * 64) + a3)]);
    }
    out[i] = s0;
}

__global__ void t40(float* out, const float* t39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = t39[((((((a0 * 8) + (a1 / 128)) * 2) + ((a1 / 64) % 2)) * 64) + (a1 % 64))];
}

__global__ void t41(float* out, const float* layer_o_weight, const float* t40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_o_weight[((a1 * 1024) + k0)] * t40[((a0 * 1024) + k0)]);
    }
    out[i] = s0;
}

__global__ void t42(float* out, const float* t41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (t41[((a0 * 1024) + a1)] * 0.219999999f);
}

__global__ void ret0(float* out, const float* x, const float* t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (x[((a0 * 1024) + a1)] + t42[((a0 * 1024) + a1)]);
}

__global__ void t43(float* out, const float* ret0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (ret0[((a0 * 1024) + a1)] * ret0[((a0 * 1024) + a1)]);
}

__global__ void t44(float* out, const float* t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += t43[((i * 1024) + k0)];
    }
    out[i] = s0;
}

__global__ void t45(float* out, const float* t44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t44[i] * 0.0009765625f);
}

__global__ void t46(float* out, const float* t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = (t45[i] + 9.99999997e-07f);
}

__global__ void t47(float* out, const float* t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    out[i] = sqrtf(t46[i]);
}

__global__ void t48(float* out, const float* ret0, const float* t47) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (ret0[((a0 * 1024) + a1)] / t47[a0]);
}

__global__ void ret1(float* out, const float* t48, const float* layer_ln2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (t48[((a0 * 1024) + a1)] * layer_ln2[a1]);
}

__global__ void ret2(float* out, const float* layer_router, const float* ret1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 768) return;
    int a0 = (i / 32);
    int a1 = (i % 32);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_router[((a1 * 1024) + k0)] * ret1[((a0 * 1024) + k0)]);
    }
    out[i] = s0;
}

__global__ void t49(float* out, const float* layer_place) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    out[i] = layer_place[i];
}

__global__ void t50(float* out, const float* ret2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 768) return;
    int a0 = (i / 32);
    int a2 = (i % 32);
    out[i] = ret2[((a0 * 32) + a2)];
}

__global__ void t51(float* out, const float* ret2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 768) return;
    int a0 = (i / 32);
    int a1 = (i % 32);
    out[i] = ret2[((a0 * 32) + a1)];
}

__global__ void t52(float* out, const float* t51, const float* t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t51[((a0 * 32) + a1)] - t50[((a0 * 32) + a2)]);
}

__global__ void t53(float* out, const float* t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t52[((((a0 * 32) + a1) * 32) + a2)] > 0.0f ? 1.0f : 0.0f);
}

__global__ void t54(float* out, const float* t50, const float* t51) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t50[((a0 * 32) + a2)] - t51[((a0 * 32) + a1)]);
}

__global__ void t55(float* out, const float* t54) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t54[((((a0 * 32) + a1) * 32) + a2)] > 0.0f ? 1.0f : 0.0f);
}

__global__ void t56(float* out, const float* t55) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (1.0f - t55[((((a0 * 32) + a1) * 32) + a2)]);
}

__global__ void t57(float* out, const float* t56, const float* t53) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t56[((((a0 * 32) + a1) * 32) + a2)] - t53[((((a0 * 32) + a1) * 32) + a2)]);
}

__global__ void t58(float* out, const float* t57, const float* layer_before) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t57[((((a0 * 32) + a1) * 32) + a2)] * layer_before[((a1 * 32) + a2)]);
}

__global__ void t59(float* out, const float* t55, const float* t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = ((i / 32) % 32);
    int a2 = (i % 32);
    out[i] = (t55[((((a0 * 32) + a1) * 32) + a2)] + t58[((((a0 * 32) + a1) * 32) + a2)]);
}

__global__ void t60(float* out, const float* t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 768) return;
    int a0 = (i / 32);
    int a1 = (i % 32);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += t59[((((a0 * 32) + a1) * 32) + k0)];
    }
    out[i] = s0;
}

__global__ void t61(float* out, const float* t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 768) return;
    int a0 = (i / 32);
    int a2 = (i % 32);
    out[i] = t60[((a0 * 32) + a2)];
}

__global__ void t62(float* out, const float* t61, const float* t49) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t61[((a0 * 32) + a2)] - t49[a1]);
}

__global__ void t63(float* out, const float* t62) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (-t62[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t64(float* out, const float* t63) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = fmaxf(t63[((((a0 * 8) + a1) * 32) + a2)], 0.0f);
}

__global__ void t65(float* out, const float* t62) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = fmaxf(t62[((((a0 * 8) + a1) * 32) + a2)], 0.0f);
}

__global__ void t66(float* out, const float* t65) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (0.5f - t65[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t67(float* out, const float* t66, const float* t64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t66[((((a0 * 8) + a1) * 32) + a2)] - t64[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t68(float* out, const float* t67) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6144) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t67[((((a0 * 8) + a1) * 32) + a2)] > 0.0f ? 1.0f : 0.0f);
}

__global__ void ret3(float* out, const float* t68, const float* layer_number) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 192) return;
    int a0 = (i / 8);
    int a1 = (i % 8);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t68[((((a0 * 8) + a1) * 32) + k0)] * layer_number[k0]);
    }
    out[i] = s0;
}
