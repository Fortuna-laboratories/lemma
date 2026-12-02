__global__ void t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (x[i] * x[i]);
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += t0[k0];
    }
    out[i] = s0;
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t1[0] * 0.00111607148f);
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
    if (i >= 896) return;
    out[i] = (x[i] / t4[0]);
}

__global__ void t6(float* out, const float* t5, const float* layer_ln1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (t5[i] * layer_ln1[i]);
}

__global__ void t7(float* out, const float* t6, const float* layer_v_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (t6[k0] * layer_v_weight[((i * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t8(float* out, const float* t7, const float* layer_v_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t7[i] + layer_v_bias[i]);
}

__global__ void t9(float* out, const float* t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    int a1 = (i / 64);
    int a2 = (i % 64);
    out[i] = t8[((a1 * 64) + a2)];
}

__global__ void t10(float* out, const float* t9, const float* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16384) return;
    int a0 = (i / 128);
    int a1 = ((i / 64) % 2);
    int a2 = (i % 64);
    out[i] = (t9[((a1 * 64) + a2)] - values[((((a0 * 2) + a1) * 64) + a2)]);
}

__global__ void t11(float* out, const float* slot, const float* t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16384) return;
    int a0 = (i / 128);
    int a1 = ((i / 64) % 2);
    int a2 = (i % 64);
    out[i] = (slot[a0] * t10[((((a0 * 2) + a1) * 64) + a2)]);
}

__global__ void ret3(float* out, const float* values, const float* t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16384) return;
    int a0 = (i / 128);
    int a1 = ((i / 64) % 2);
    int a2 = (i % 64);
    out[i] = (values[((((a0 * 2) + a1) * 64) + a2)] + t11[((((a0 * 2) + a1) * 64) + a2)]);
}

__global__ void t12(float* out, const float* t6, const float* layer_k_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (t6[k0] * layer_k_weight[((i * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t13(float* out, const float* t12, const float* layer_k_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = (t12[i] + layer_k_bias[i]);
}

__global__ void t14(float* out, const float* t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    int a1 = (i / 64);
    int a2 = (i % 64);
    out[i] = t13[((a1 * 64) + a2)];
}

__global__ void t15(float* out, const float* t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = t14[((a1 * 64) + a2)];
}

__global__ void t16(float* out, const float* t15, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t15[((a1 * 32) + a2)] * sin[a2]);
}

__global__ void t17(float* out, const float* t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = t14[((a1 * 64) + (a2 + 32))];
}

__global__ void t18(float* out, const float* t17, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t17[((a1 * 32) + a2)] * cos[a2]);
}

__global__ void t19(float* out, const float* t18, const float* t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t18[((a1 * 32) + a2)] + t16[((a1 * 32) + a2)]);
}

__global__ void t20(float* out, const float* t19, const float* keys_b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t19[((a1 * 32) + a2)] - keys_b[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void t21(float* out, const float* slot, const float* t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (slot[a0] * t20[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void ret2(float* out, const float* keys_b, const float* t21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (keys_b[((((a0 * 2) + a1) * 32) + a2)] + t21[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void t22(float* out, const float* t6, const float* layer_q_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (t6[k0] * layer_q_weight[((i * 896) + k0)]);
    }
    out[i] = s0;
}

__global__ void t23(float* out, const float* t22, const float* layer_q_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (t22[i] + layer_q_bias[i]);
}

__global__ void t24(float* out, const float* t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    int a1 = (i / 448);
    int a2 = ((i / 64) % 7);
    int a3 = (i % 64);
    out[i] = t23[(((a1 * 448) + (a2 * 64)) + a3)];
}

__global__ void t25(float* out, const float* t24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = t24[((((a1 * 7) + a2) * 64) + a3)];
}

__global__ void t26(float* out, const float* t25, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t25[((((a1 * 7) + a2) * 32) + a3)] * sin[a3]);
}

__global__ void t27(float* out, const float* t24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = t24[((((a1 * 7) + a2) * 64) + (a3 + 32))];
}

__global__ void t28(float* out, const float* t27, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t27[((((a1 * 7) + a2) * 32) + a3)] * cos[a3]);
}

__global__ void t29(float* out, const float* t28, const float* t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t28[((((a1 * 7) + a2) * 32) + a3)] + t26[((((a1 * 7) + a2) * 32) + a3)]);
}

__global__ void t30(float* out, const float* t29, const float* ret2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t29[((((a0 * 7) + a1) * 32) + k0)] * ret2[((((a3 * 2) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t31(float* out, const float* t17, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t17[((a1 * 32) + a2)] * sin[a2]);
}

__global__ void t32(float* out, const float* t15, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t15[((a1 * 32) + a2)] * cos[a2]);
}

__global__ void t33(float* out, const float* t32, const float* t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 64) return;
    int a1 = (i / 32);
    int a2 = (i % 32);
    out[i] = (t32[((a1 * 32) + a2)] - t31[((a1 * 32) + a2)]);
}

__global__ void t34(float* out, const float* t33, const float* keys_a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (t33[((a1 * 32) + a2)] - keys_a[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void t35(float* out, const float* slot, const float* t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (slot[a0] * t34[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void ret1(float* out, const float* keys_a, const float* t35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 8192) return;
    int a0 = (i / 64);
    int a1 = ((i / 32) % 2);
    int a2 = (i % 32);
    out[i] = (keys_a[((((a0 * 2) + a1) * 32) + a2)] + t35[((((a0 * 2) + a1) * 32) + a2)]);
}

__global__ void t36(float* out, const float* t27, const float* sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t27[((((a1 * 7) + a2) * 32) + a3)] * sin[a3]);
}

__global__ void t37(float* out, const float* t25, const float* cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t25[((((a1 * 7) + a2) * 32) + a3)] * cos[a3]);
}

__global__ void t38(float* out, const float* t37, const float* t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 448) return;
    int a1 = (i / 224);
    int a2 = ((i / 32) % 7);
    int a3 = (i % 32);
    out[i] = (t37[((((a1 * 7) + a2) * 32) + a3)] - t36[((((a1 * 7) + a2) * 32) + a3)]);
}

__global__ void t39(float* out, const float* t38, const float* ret1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 32; k0++) {
        s0 += (t38[((((a0 * 7) + a1) * 32) + k0)] * ret1[((((a3 * 2) + a0) * 32) + k0)]);
    }
    out[i] = s0;
}

__global__ void t40(float* out, const float* t39, const float* t30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    out[i] = (t39[((((a0 * 7) + a1) * 128) + a3)] + t30[((((a0 * 7) + a1) * 128) + a3)]);
}

__global__ void t41(float* out, const float* t40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    out[i] = (t40[((((a0 * 7) + a1) * 128) + a3)] * 0.125f);
}

__global__ void t42(float* out, const float* t41, const float* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    out[i] = (t41[((((a0 * 7) + a1) * 128) + a3)] + mask[a3]);
}

__global__ void t43(float* out, const float* t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 14) return;
    int a0 = (i / 7);
    int a1 = (i % 7);
    float s0 = t42[(((a0 * 7) + a1) * 128)];
    for (int k0 = 0; k0 < 128; k0++) {
        s0 = fmaxf(s0, t42[((((a0 * 7) + a1) * 128) + k0)]);
    }
    out[i] = s0;
}

__global__ void t44(float* out, const float* t42, const float* t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    out[i] = (t42[((((a0 * 7) + a1) * 128) + a3)] - t43[((a0 * 7) + a1)]);
}

__global__ void t45(float* out, const float* t44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    out[i] = expf(t44[((((a0 * 7) + a1) * 128) + a3)]);
}

__global__ void t46(float* out, const float* t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 14) return;
    int a0 = (i / 7);
    int a1 = (i % 7);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += t45[((((a0 * 7) + a1) * 128) + k0)];
    }
    out[i] = s0;
}

__global__ void t47(float* out, const float* t45, const float* t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1792) return;
    int a0 = (i / 896);
    int a1 = ((i / 128) % 7);
    int a3 = (i % 128);
    out[i] = (t45[((((a0 * 7) + a1) * 128) + a3)] / t46[((a0 * 7) + a1)]);
}

__global__ void t48(float* out, const float* t47, const float* ret3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    int a1 = (i / 448);
    int a2 = ((i / 64) % 7);
    int a3 = (i % 64);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 128; k0++) {
        s0 += (t47[((((a1 * 7) + a2) * 128) + k0)] * ret3[((((k0 * 2) + a1) * 64) + a3)]);
    }
    out[i] = s0;
}

__global__ void t49(float* out, const float* t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = t48[(((((i / 448) * 7) + ((i / 64) % 7)) * 64) + (i % 64))];
}

__global__ void t50(float* out, const float* layer_o_weight, const float* t49) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (layer_o_weight[((i * 896) + k0)] * t49[k0]);
    }
    out[i] = s0;
}

__global__ void t51(float* out, const float* x, const float* t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (x[i] + t50[i]);
}

__global__ void t52(float* out, const float* t51) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (t51[i] * t51[i]);
}

__global__ void t53(float* out, const float* t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += t52[k0];
    }
    out[i] = s0;
}

__global__ void t54(float* out, const float* t53) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t53[0] * 0.00111607148f);
}

__global__ void t55(float* out, const float* t54) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (t54[0] + 9.99999997e-07f);
}

__global__ void t56(float* out, const float* t55) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(t55[0]);
}

__global__ void t57(float* out, const float* t51, const float* t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (t51[i] / t56[0]);
}

__global__ void t58(float* out, const float* t57, const float* layer_ln2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (t57[i] * layer_ln2[i]);
}

__global__ void t59(float* out, const float* layer_up_weight, const float* t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (layer_up_weight[((i * 896) + k0)] * t58[k0]);
    }
    out[i] = s0;
}

__global__ void t60(float* out, const float* layer_gate_weight, const float* t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 896; k0++) {
        s0 += (layer_gate_weight[((i * 896) + k0)] * t58[k0]);
    }
    out[i] = s0;
}

__global__ void t61(float* out, const float* t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    out[i] = (-t60[i]);
}

__global__ void t62(float* out, const float* t61) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    out[i] = expf(t61[i]);
}

__global__ void t63(float* out, const float* t62) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    out[i] = (1.0f + t62[i]);
}

__global__ void t64(float* out, const float* t60, const float* t63) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    out[i] = (t60[i] / t63[i]);
}

__global__ void t65(float* out, const float* t64, const float* t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4864) return;
    out[i] = (t64[i] * t59[i]);
}

__global__ void t66(float* out, const float* layer_down_weight, const float* t65) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4864; k0++) {
        s0 += (layer_down_weight[((i * 4864) + k0)] * t65[k0]);
    }
    out[i] = s0;
}

__global__ void ret0(float* out, const float* t51, const float* t66) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 896) return;
    out[i] = (t51[i] + t66[i]);
}
