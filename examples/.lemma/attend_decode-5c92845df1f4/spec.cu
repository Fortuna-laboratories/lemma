__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (x[i] * x[i]);
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += t0[k0];
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t1[0] * 0.0009765625f);
}

__global__ void t3(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t2[0] + 9.99999997e-07f);
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(t3[0]);
}

__global__ void t5(float* out, const float* x, const float* t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (x[i] / t4[0]);
}

__global__ void t6(float* out, const float* t5, const float* layer_ln1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t5[i] * layer_ln1[i]);
}

__global__ void t7(float* out, const float* layer_v_weight, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_v_weight[((i * 1024) + k0)] * t6[k0]);
    }
    out[i] = s0;
}

__global__ void t8(float* out, const float* t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = (i % 64);
    out[i] = t7[((a1 * 64) + a2)];
}

__global__ void t9(float* out, const float* t8, const float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    out[i] = (t8[((a1 * 64) + a2)] - values[((((a0 * 8) + a1) * 64) + a2)]);
}

__global__ void t10(float* out, const float* slot, const float* t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    out[i] = (slot[a0] * t9[((((a0 * 8) + a1) * 64) + a2)]);
}

__global__ void ret6(float* out, const float* values, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 65536) return;
    int a0 = (i / 512);
    int a1 = ((i / 64) % 8);
    int a2 = (i % 64);
    out[i] = (values[((((a0 * 8) + a1) * 64) + a2)] + t10[((((a0 * 8) + a1) * 64) + a2)]);
}

__global__ void t11(float* out, const float* layer_k_weight, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_k_weight[((i * 1024) + k0)] * t6[k0]);
    }
    out[i] = s0;
}

__global__ void t12(float* out, const float* t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = (i % 64);
    out[i] = t11[((a1 * 64) + a2)];
}

__global__ void t13(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = t12[((a1 * 64) + a2)];
}

__global__ void t14(float* out, const float* t13, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t13[((a1 * 32) + a2)] * sin[a2]);
}

__global__ void t15(float* out, const float* t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = t12[((a1 * 64) + (a2 + 32))];
}

__global__ void t16(float* out, const float* t15, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t15[((a1 * 32) + a2)] * cos[a2]);
}

__global__ void t17(float* out, const float* t16, const float* t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t16[((a1 * 32) + a2)] + t14[((a1 * 32) + a2)]);
}

__global__ void t18(float* out, const float* t17, const float* keys_b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t17[((a1 * 32) + a2)] - keys_b[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t19(float* out, const float* slot, const float* t18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (slot[a0] * t18[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void ret5(float* out, const float* keys_b, const float* t19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (keys_b[((((a0 * 8) + a1) * 32) + a2)] + t19[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t20(float* out, const float* layer_q_weight, const float* t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_q_weight[((i * 1024) + k0)] * t6[k0]);
    }
    out[i] = s0;
}

__global__ void t21(float* out, const float* t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 128);
    int a2 = ((i / 64) % 2);
    int a3 = (i % 64);
    out[i] = t20[(((a1 * 128) + (a2 * 64)) + a3)];
}

__global__ void t22(float* out, const float* t21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = t21[((((a1 * 2) + a2) * 64) + a3)];
}

__global__ void t23(float* out, const float* t22, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t22[((((a1 * 2) + a2) * 32) + a3)] * sin[a3]);
}

__global__ void t24(float* out, const float* t21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = t21[((((a1 * 2) + a2) * 64) + (a3 + 32))];
}

__global__ void t25(float* out, const float* t24, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t24[((((a1 * 2) + a2) * 32) + a3)] * cos[a3]);
}

__global__ void t26(float* out, const float* t25, const float* t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t25[((((a1 * 2) + a2) * 32) + a3)] + t23[((((a1 * 2) + a2) * 32) + a3)]);
}

__global__ void t27(float* out, const float* t26, const float* ret5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t26[((((a0 * 2) + a1) * 32) + k0)] * ret5[((((a3 * 8) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t28(float* out, const float* t15, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t15[((a1 * 32) + a2)] * sin[a2]);
}

__global__ void t29(float* out, const float* t13, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t13[((a1 * 32) + a2)] * cos[a2]);
}

__global__ void t30(float* out, const float* t29, const float* t28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t29[((a1 * 32) + a2)] - t28[((a1 * 32) + a2)]);
}

__global__ void t31(float* out, const float* t30, const float* keys_a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (t30[((a1 * 32) + a2)] - keys_a[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t32(float* out, const float* slot, const float* t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (slot[a0] * t31[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void ret4(float* out, const float* keys_a, const float* t32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32768) return;
    int a0 = (i / 256);
    int a1 = ((i / 32) % 8);
    int a2 = (i % 32);
    out[i] = (keys_a[((((a0 * 8) + a1) * 32) + a2)] + t32[((((a0 * 8) + a1) * 32) + a2)]);
}

__global__ void t33(float* out, const float* t24, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t24[((((a1 * 2) + a2) * 32) + a3)] * sin[a3]);
}

__global__ void t34(float* out, const float* t22, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t22[((((a1 * 2) + a2) * 32) + a3)] * cos[a3]);
}

__global__ void t35(float* out, const float* t34, const float* t33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 512) return;
    int a1 = (i / 64);
    int a2 = ((i / 32) % 2);
    int a3 = (i % 32);
    out[i] = (t34[((((a1 * 2) + a2) * 32) + a3)] - t33[((((a1 * 2) + a2) * 32) + a3)]);
}

__global__ void t36(float* out, const float* t35, const float* ret4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t35[((((a0 * 2) + a1) * 32) + k0)] * ret4[((((a3 * 8) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t37(float* out, const float* t36, const float* t27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    out[i] = (t36[((((a0 * 2) + a1) * 128) + a3)] + t27[((((a0 * 2) + a1) * 128) + a3)]);
}

__global__ void t38(float* out, const float* t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    out[i] = (t37[((((a0 * 2) + a1) * 128) + a3)] * 0.015625f);
}

__global__ void t39(float* out, const float* t38, const float* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    out[i] = (t38[((((a0 * 2) + a1) * 128) + a3)] + mask[a3]);
}

__global__ void t40(float* out, const float* t39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16) return;
    int a0 = (i / 2);
    int a1 = (i % 2);
    float s0 = t39[(((a0 * 2) + a1) * 128)];
    for (int k0 = 0; k0 < 128; k0++) {
        s0 = fmaxf(s0, t39[((((a0 * 2) + a1) * 128) + k0)]);
    }
    out[i] = s0;
}

__global__ void t41(float* out, const float* t39, const float* t40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    out[i] = (t39[((((a0 * 2) + a1) * 128) + a3)] - t40[((a0 * 2) + a1)]);
}

__global__ void t42(float* out, const float* t41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    out[i] = expf(t41[((((a0 * 2) + a1) * 128) + a3)]);
}

__global__ void t43(float* out, const float* t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16) return;
    int a0 = (i / 2);
    int a1 = (i % 2);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += t42[((((a0 * 2) + a1) * 128) + k0)];
    }
    out[i] = s0;
}

__global__ void t44(float* out, const float* t42, const float* t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    int a0 = (i / 256);
    int a1 = ((i / 128) % 2);
    int a3 = (i % 128);
    out[i] = (t42[((((a0 * 2) + a1) * 128) + a3)] / t43[((a0 * 2) + a1)]);
}

__global__ void t45(float* out, const float* t44, const float* ret6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 128);
    int a2 = ((i / 64) % 2);
    int a3 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += (t44[((((a1 * 2) + a2) * 128) + k0)] * ret6[((((k0 * 8) + a1) * 64) + a3)]);
    }
    out[i] = s0;
}

__global__ void t46(float* out, const float* t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = t45[(((((i / 128) * 2) + ((i / 64) % 2)) * 64) + (i % 64))];
}

__global__ void t47(float* out, const float* layer_o_weight, const float* t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_o_weight[((i * 1024) + k0)] * t46[k0]);
    }
    out[i] = s0;
}

__global__ void t48(float* out, const float* t47) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t47[i] * 0.219999999f);
}

__global__ void ret0(float* out, const float* x, const float* t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (x[i] + t48[i]);
}

__global__ void t49(float* out, const float* ret0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (ret0[i] * ret0[i]);
}

__global__ void t50(float* out, const float* t49) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += t49[k0];
    }
    out[i] = s0;
}

__global__ void t51(float* out, const float* t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t50[0] * 0.0009765625f);
}

__global__ void t52(float* out, const float* t51) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t51[0] + 9.99999997e-07f);
}

__global__ void t53(float* out, const float* t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(t52[0]);
}

__global__ void t54(float* out, const float* ret0, const float* t53) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (ret0[i] / t53[0]);
}

__global__ void ret1(float* out, const float* t54, const float* layer_ln2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t54[i] * layer_ln2[i]);
}

__global__ void ret2(float* out, const float* layer_router, const float* ret1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 1024; k0++) {
        s0 += (layer_router[((i * 1024) + k0)] * ret1[k0]);
    }
    out[i] = s0;
}

__global__ void t55(float* out, const float* layer_place) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    out[i] = layer_place[i];
}

__global__ void t56(float* out, const float* ret2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    out[i] = ret2[i];
}

__global__ void t57(float* out, const float* ret2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    out[i] = ret2[i];
}

__global__ void t58(float* out, const float* t57, const float* t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t57[a1] - t56[a2]);
}

__global__ void t59(float* out, const float* t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t58[((a1 * 32) + a2)] > 0.0f ? 1.0f : 0.0f);
}

__global__ void t60(float* out, const float* t56, const float* t57) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t56[a2] - t57[a1]);
}

__global__ void t61(float* out, const float* t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t60[((a1 * 32) + a2)] > 0.0f ? 1.0f : 0.0f);
}

__global__ void t62(float* out, const float* t61) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (1.0f - t61[((a1 * 32) + a2)]);
}

__global__ void t63(float* out, const float* t62, const float* t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t62[((a1 * 32) + a2)] - t59[((a1 * 32) + a2)]);
}

__global__ void t64(float* out, const float* t63, const float* layer_before) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t63[((a1 * 32) + a2)] * layer_before[((a1 * 32) + a2)]);
}

__global__ void t65(float* out, const float* t61, const float* t64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t61[((a1 * 32) + a2)] + t64[((a1 * 32) + a2)]);
}

__global__ void t66(float* out, const float* t65) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += t65[((i * 32) + k0)];
    }
    out[i] = s0;
}

__global__ void t67(float* out, const float* t66) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    out[i] = t66[i];
}

__global__ void t68(float* out, const float* t67, const float* t55) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t67[a2] - t55[a1]);
}

__global__ void t69(float* out, const float* t68) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (-t68[((a1 * 32) + a2)]);
}

__global__ void t70(float* out, const float* t69) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = fmaxf(t69[((a1 * 32) + a2)], 0.0f);
}

__global__ void t71(float* out, const float* t68) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = fmaxf(t68[((a1 * 32) + a2)], 0.0f);
}

__global__ void t72(float* out, const float* t71) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (0.5f - t71[((a1 * 32) + a2)]);
}

__global__ void t73(float* out, const float* t72, const float* t70) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t72[((a1 * 32) + a2)] - t70[((a1 * 32) + a2)]);
}

__global__ void t74(float* out, const float* t73) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 256) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t73[((a1 * 32) + a2)] > 0.0f ? 1.0f : 0.0f);
}

__global__ void ret3(float* out, const float* t74, const float* layer_number) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t74[((i * 32) + k0)] * layer_number[k0]);
    }
    out[i] = s0;
}
