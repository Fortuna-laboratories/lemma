// lemma: shape 1 4
__global__ void stream_t0(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[i];
}

// lemma: shape 1 4
__global__ void stream_t1(float* out, const float* stream_t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t0[i] * stream_t0[i]);
}

// lemma: shape 1 1
__global__ void stream_t2(float* out, const float* stream_t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t3(float* out, const float* stream_t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t2[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t4(float* out, const float* stream_t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t3[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t5(float* out, const float* stream_t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t4[0]);
}

// lemma: shape 1 4
__global__ void stream_t6(float* out, const float* stream_t0, const float* stream_t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t0[i] / stream_t5[0]);
}

// lemma: shape 1 3
__global__ void ret16(float* out, const float* layer_v_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret8(float* out, const float* layer_k_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t7(float* out, const float* layer_q_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t8(float* out, const float* stream_t7, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t7[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t9(float* out, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t8[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t10(float* out, const float* stream_t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t9[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t11(float* out, const float* stream_t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t10[0] - stream_t10[0]);
}

// lemma: shape 1 1
__global__ void stream_t12(float* out, const float* stream_t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t11[0]);
}

// lemma: shape 1 1
__global__ void stream_t13(float* out, const float* stream_t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t12[0];
}

// lemma: shape 1 1
__global__ void stream_t14(float* out, const float* stream_t12, const float* stream_t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t12[0] / stream_t13[0]);
}

// lemma: shape 1 3
__global__ void stream_t15(float* out, const float* stream_t14, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t14[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t16(float* out, const float* stream_t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t15[i];
}

// lemma: shape 1 4
__global__ void stream_t17(float* out, const float* layer_out_weight, const float* stream_t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t16[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t18(float* out, const float* stream_t0, const float* stream_t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t0[i] + stream_t17[i]);
}

// lemma: shape 1 4
__global__ void stream_t19(float* out, const float* stream_t18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t18[i] * stream_t18[i]);
}

// lemma: shape 1 1
__global__ void stream_t20(float* out, const float* stream_t19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t19[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t21(float* out, const float* stream_t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t20[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t22(float* out, const float* stream_t21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t21[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t23(float* out, const float* stream_t22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t22[0]);
}

// lemma: shape 1 4
__global__ void stream_t24(float* out, const float* stream_t18, const float* stream_t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t18[i] / stream_t23[0]);
}

// lemma: shape 1 6
__global__ void stream_t25(float* out, const float* layer_up_weight, const float* stream_t24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t24[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t26(float* out, const float* stream_t25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t25[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t27(float* out, const float* layer_down_weight, const float* stream_t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t26[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret0(float* out, const float* stream_t18, const float* stream_t27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t18[i] + stream_t27[i]);
}

// lemma: shape 1 4
__global__ void stream_t28(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[(4 + i)];
}

// lemma: shape 1 4
__global__ void stream_t29(float* out, const float* stream_t28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t28[i] * stream_t28[i]);
}

// lemma: shape 1 1
__global__ void stream_t30(float* out, const float* stream_t29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t29[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t31(float* out, const float* stream_t30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t30[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t32(float* out, const float* stream_t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t31[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t33(float* out, const float* stream_t32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t32[0]);
}

// lemma: shape 1 4
__global__ void stream_t34(float* out, const float* stream_t28, const float* stream_t33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t28[i] / stream_t33[0]);
}

// lemma: shape 1 3
__global__ void ret17(float* out, const float* layer_v_weight, const float* stream_t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t34[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t35(float* out, const float* layer_q_weight, const float* stream_t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t34[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t36(float* out, const float* stream_t35, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t35[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t37(float* out, const float* stream_t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t36[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t38(float* out, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t37[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void ret9(float* out, const float* layer_k_weight, const float* stream_t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t34[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t39(float* out, const float* stream_t35, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t35[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t40(float* out, const float* stream_t39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t39[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t41(float* out, const float* stream_t40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t40[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t42(float* out, const float* stream_t41, const float* stream_t38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t38[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t41[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t43(float* out, const float* stream_t41, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t41[0] - stream_t42[0]);
}

// lemma: shape 1 1
__global__ void stream_t44(float* out, const float* stream_t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t43[0]);
}

// lemma: shape 1 1
__global__ void stream_t45(float* out, const float* stream_t38, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t38[0] - stream_t42[0]);
}

// lemma: shape 1 1
__global__ void stream_t46(float* out, const float* stream_t45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t45[0]);
}

// lemma: shape 1 1
__global__ void stream_t47(float* out, const float* stream_t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t46[0];
}

// lemma: shape 1 1
__global__ void stream_t48(float* out, const float* stream_t47, const float* stream_t44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t47[0] + stream_t44[0]);
}

// lemma: shape 1 1
__global__ void stream_t49(float* out, const float* stream_t44, const float* stream_t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t44[0] / stream_t48[0]);
}

// lemma: shape 1 3
__global__ void stream_t50(float* out, const float* stream_t49, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t49[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t51(float* out, const float* stream_t46, const float* stream_t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t46[0] / stream_t48[0]);
}

// lemma: shape 1 3
__global__ void stream_t52(float* out, const float* stream_t51, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t51[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t53(float* out, const float* stream_t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t52[i];
}

// lemma: shape 1 3
__global__ void stream_t54(float* out, const float* stream_t53, const float* stream_t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t53[i] + stream_t50[i]);
}

// lemma: shape 1 4
__global__ void stream_t55(float* out, const float* layer_out_weight, const float* stream_t54) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t54[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t56(float* out, const float* stream_t28, const float* stream_t55) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t28[i] + stream_t55[i]);
}

// lemma: shape 1 4
__global__ void stream_t57(float* out, const float* stream_t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t56[i] * stream_t56[i]);
}

// lemma: shape 1 1
__global__ void stream_t58(float* out, const float* stream_t57) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t57[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t59(float* out, const float* stream_t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t58[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t60(float* out, const float* stream_t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t59[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t61(float* out, const float* stream_t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t60[0]);
}

// lemma: shape 1 4
__global__ void stream_t62(float* out, const float* stream_t56, const float* stream_t61) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t56[i] / stream_t61[0]);
}

// lemma: shape 1 6
__global__ void stream_t63(float* out, const float* layer_up_weight, const float* stream_t62) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t62[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t64(float* out, const float* stream_t63) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t63[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t65(float* out, const float* layer_down_weight, const float* stream_t64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t64[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret1(float* out, const float* stream_t56, const float* stream_t65) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t56[i] + stream_t65[i]);
}

// lemma: shape 1 4
__global__ void stream_t66(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((2 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t67(float* out, const float* stream_t66) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t66[i] * stream_t66[i]);
}

// lemma: shape 1 1
__global__ void stream_t68(float* out, const float* stream_t67) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t67[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t69(float* out, const float* stream_t68) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t68[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t70(float* out, const float* stream_t69) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t69[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t71(float* out, const float* stream_t70) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t70[0]);
}

// lemma: shape 1 4
__global__ void stream_t72(float* out, const float* stream_t66, const float* stream_t71) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t66[i] / stream_t71[0]);
}

// lemma: shape 1 3
__global__ void ret18(float* out, const float* layer_v_weight, const float* stream_t72) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t72[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t73(float* out, const float* layer_q_weight, const float* stream_t72) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t72[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t74(float* out, const float* stream_t73, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t73[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t75(float* out, const float* stream_t74) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t74[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t76(float* out, const float* stream_t75) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t75[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t77(float* out, const float* stream_t73, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t73[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t78(float* out, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t77[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t79(float* out, const float* stream_t78) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t78[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t80(float* out, const float* stream_t79, const float* stream_t76) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t76[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t79[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret10(float* out, const float* layer_k_weight, const float* stream_t72) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t72[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t81(float* out, const float* stream_t73, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t73[i] * ret10[i]);
}

// lemma: shape 1 1
__global__ void stream_t82(float* out, const float* stream_t81) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t81[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t83(float* out, const float* stream_t82) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t82[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t84(float* out, const float* stream_t83, const float* stream_t80) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t80[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t83[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t85(float* out, const float* stream_t83, const float* stream_t84) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t83[0] - stream_t84[0]);
}

// lemma: shape 1 1
__global__ void stream_t86(float* out, const float* stream_t85) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t85[0]);
}

// lemma: shape 1 1
__global__ void stream_t87(float* out, const float* stream_t79, const float* stream_t84) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t79[0] - stream_t84[0]);
}

// lemma: shape 1 1
__global__ void stream_t88(float* out, const float* stream_t87) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t87[0]);
}

// lemma: shape 1 1
__global__ void stream_t89(float* out, const float* stream_t76, const float* stream_t84) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t76[0] - stream_t84[0]);
}

// lemma: shape 1 1
__global__ void stream_t90(float* out, const float* stream_t89) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t89[0]);
}

// lemma: shape 1 1
__global__ void stream_t91(float* out, const float* stream_t90) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t90[0];
}

// lemma: shape 1 1
__global__ void stream_t92(float* out, const float* stream_t91, const float* stream_t88) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t91[0] + stream_t88[0]);
}

// lemma: shape 1 1
__global__ void stream_t93(float* out, const float* stream_t92, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t92[0] + stream_t86[0]);
}

// lemma: shape 1 1
__global__ void stream_t94(float* out, const float* stream_t86, const float* stream_t93) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t86[0] / stream_t93[0]);
}

// lemma: shape 1 3
__global__ void stream_t95(float* out, const float* stream_t94, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t94[0] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t96(float* out, const float* stream_t88, const float* stream_t93) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t88[0] / stream_t93[0]);
}

// lemma: shape 1 3
__global__ void stream_t97(float* out, const float* stream_t96, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t96[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t98(float* out, const float* stream_t90, const float* stream_t93) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t90[0] / stream_t93[0]);
}

// lemma: shape 1 3
__global__ void stream_t99(float* out, const float* stream_t98, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t98[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t100(float* out, const float* stream_t99) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t99[i];
}

// lemma: shape 1 3
__global__ void stream_t101(float* out, const float* stream_t100, const float* stream_t97) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t100[i] + stream_t97[i]);
}

// lemma: shape 1 3
__global__ void stream_t102(float* out, const float* stream_t101, const float* stream_t95) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t101[i] + stream_t95[i]);
}

// lemma: shape 1 4
__global__ void stream_t103(float* out, const float* layer_out_weight, const float* stream_t102) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t102[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t104(float* out, const float* stream_t66, const float* stream_t103) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t66[i] + stream_t103[i]);
}

// lemma: shape 1 4
__global__ void stream_t105(float* out, const float* stream_t104) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t104[i] * stream_t104[i]);
}

// lemma: shape 1 1
__global__ void stream_t106(float* out, const float* stream_t105) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t105[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t107(float* out, const float* stream_t106) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t106[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t108(float* out, const float* stream_t107) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t107[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t109(float* out, const float* stream_t108) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t108[0]);
}

// lemma: shape 1 4
__global__ void stream_t110(float* out, const float* stream_t104, const float* stream_t109) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t104[i] / stream_t109[0]);
}

// lemma: shape 1 6
__global__ void stream_t111(float* out, const float* layer_up_weight, const float* stream_t110) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t110[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t112(float* out, const float* stream_t111) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t111[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t113(float* out, const float* layer_down_weight, const float* stream_t112) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t112[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret2(float* out, const float* stream_t104, const float* stream_t113) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t104[i] + stream_t113[i]);
}

// lemma: shape 1 4
__global__ void stream_t114(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((3 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t115(float* out, const float* stream_t114) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t114[i] * stream_t114[i]);
}

// lemma: shape 1 1
__global__ void stream_t116(float* out, const float* stream_t115) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t115[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t117(float* out, const float* stream_t116) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t116[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t118(float* out, const float* stream_t117) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t117[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t119(float* out, const float* stream_t118) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t118[0]);
}

// lemma: shape 1 4
__global__ void stream_t120(float* out, const float* stream_t114, const float* stream_t119) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t114[i] / stream_t119[0]);
}

// lemma: shape 1 3
__global__ void ret19(float* out, const float* layer_v_weight, const float* stream_t120) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t120[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t121(float* out, const float* layer_q_weight, const float* stream_t120) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t120[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t122(float* out, const float* stream_t121, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t123(float* out, const float* stream_t122) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t122[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t124(float* out, const float* stream_t123) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t123[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t125(float* out, const float* stream_t121, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t126(float* out, const float* stream_t125) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t125[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t127(float* out, const float* stream_t126) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t126[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t128(float* out, const float* stream_t127, const float* stream_t124) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t124[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t127[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t129(float* out, const float* stream_t121, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret10[i]);
}

// lemma: shape 1 1
__global__ void stream_t130(float* out, const float* stream_t129) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t129[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t131(float* out, const float* stream_t130) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t130[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t132(float* out, const float* stream_t131, const float* stream_t128) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t128[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t131[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret11(float* out, const float* layer_k_weight, const float* stream_t120) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t120[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t133(float* out, const float* stream_t121, const float* ret11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret11[i]);
}

// lemma: shape 1 1
__global__ void stream_t134(float* out, const float* stream_t133) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t133[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t135(float* out, const float* stream_t134) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t134[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t136(float* out, const float* stream_t135, const float* stream_t132) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t132[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t135[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t137(float* out, const float* stream_t135, const float* stream_t136) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t135[0] - stream_t136[0]);
}

// lemma: shape 1 1
__global__ void stream_t138(float* out, const float* stream_t137) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t137[0]);
}

// lemma: shape 1 1
__global__ void stream_t139(float* out, const float* stream_t131, const float* stream_t136) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t131[0] - stream_t136[0]);
}

// lemma: shape 1 1
__global__ void stream_t140(float* out, const float* stream_t139) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t139[0]);
}

// lemma: shape 1 1
__global__ void stream_t141(float* out, const float* stream_t127, const float* stream_t136) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t127[0] - stream_t136[0]);
}

// lemma: shape 1 1
__global__ void stream_t142(float* out, const float* stream_t141) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t141[0]);
}

// lemma: shape 1 1
__global__ void stream_t143(float* out, const float* stream_t124, const float* stream_t136) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t124[0] - stream_t136[0]);
}

// lemma: shape 1 1
__global__ void stream_t144(float* out, const float* stream_t143) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t143[0]);
}

// lemma: shape 1 1
__global__ void stream_t145(float* out, const float* stream_t144) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t144[0];
}

// lemma: shape 1 1
__global__ void stream_t146(float* out, const float* stream_t145, const float* stream_t142) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t145[0] + stream_t142[0]);
}

// lemma: shape 1 1
__global__ void stream_t147(float* out, const float* stream_t146, const float* stream_t140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t146[0] + stream_t140[0]);
}

// lemma: shape 1 1
__global__ void stream_t148(float* out, const float* stream_t147, const float* stream_t138) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t147[0] + stream_t138[0]);
}

// lemma: shape 1 1
__global__ void stream_t149(float* out, const float* stream_t138, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t138[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t150(float* out, const float* stream_t149, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t149[0] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t151(float* out, const float* stream_t140, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t140[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t152(float* out, const float* stream_t151, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t151[0] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t153(float* out, const float* stream_t142, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t142[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t154(float* out, const float* stream_t153, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t153[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t155(float* out, const float* stream_t144, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t144[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t156(float* out, const float* stream_t155, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t155[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t157(float* out, const float* stream_t156) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t156[i];
}

// lemma: shape 1 3
__global__ void stream_t158(float* out, const float* stream_t157, const float* stream_t154) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t157[i] + stream_t154[i]);
}

// lemma: shape 1 3
__global__ void stream_t159(float* out, const float* stream_t158, const float* stream_t152) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t158[i] + stream_t152[i]);
}

// lemma: shape 1 3
__global__ void stream_t160(float* out, const float* stream_t159, const float* stream_t150) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t159[i] + stream_t150[i]);
}

// lemma: shape 1 4
__global__ void stream_t161(float* out, const float* layer_out_weight, const float* stream_t160) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t160[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t162(float* out, const float* stream_t114, const float* stream_t161) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t114[i] + stream_t161[i]);
}

// lemma: shape 1 4
__global__ void stream_t163(float* out, const float* stream_t162) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t162[i] * stream_t162[i]);
}

// lemma: shape 1 1
__global__ void stream_t164(float* out, const float* stream_t163) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t163[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t165(float* out, const float* stream_t164) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t164[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t166(float* out, const float* stream_t165) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t165[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t167(float* out, const float* stream_t166) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t166[0]);
}

// lemma: shape 1 4
__global__ void stream_t168(float* out, const float* stream_t162, const float* stream_t167) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t162[i] / stream_t167[0]);
}

// lemma: shape 1 6
__global__ void stream_t169(float* out, const float* layer_up_weight, const float* stream_t168) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t168[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t170(float* out, const float* stream_t169) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t169[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t171(float* out, const float* layer_down_weight, const float* stream_t170) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t170[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret3(float* out, const float* stream_t162, const float* stream_t171) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t162[i] + stream_t171[i]);
}

// lemma: shape 1 4
__global__ void stream_t172(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((4 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t173(float* out, const float* stream_t172) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t172[i] * stream_t172[i]);
}

// lemma: shape 1 1
__global__ void stream_t174(float* out, const float* stream_t173) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t173[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t175(float* out, const float* stream_t174) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t174[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t176(float* out, const float* stream_t175) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t175[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t177(float* out, const float* stream_t176) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t176[0]);
}

// lemma: shape 1 4
__global__ void stream_t178(float* out, const float* stream_t172, const float* stream_t177) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t172[i] / stream_t177[0]);
}

// lemma: shape 1 3
__global__ void ret20(float* out, const float* layer_v_weight, const float* stream_t178) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t178[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t179(float* out, const float* layer_q_weight, const float* stream_t178) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t178[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t180(float* out, const float* stream_t179, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t181(float* out, const float* stream_t180) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t180[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t182(float* out, const float* stream_t181) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t181[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t183(float* out, const float* stream_t179, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t184(float* out, const float* stream_t183) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t183[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t185(float* out, const float* stream_t184) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t184[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t186(float* out, const float* stream_t185, const float* stream_t182) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t182[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t185[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t187(float* out, const float* stream_t179, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret10[i]);
}

// lemma: shape 1 1
__global__ void stream_t188(float* out, const float* stream_t187) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t187[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t189(float* out, const float* stream_t188) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t188[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t190(float* out, const float* stream_t189, const float* stream_t186) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t186[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t189[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t191(float* out, const float* stream_t179, const float* ret11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret11[i]);
}

// lemma: shape 1 1
__global__ void stream_t192(float* out, const float* stream_t191) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t191[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t193(float* out, const float* stream_t192) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t192[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t194(float* out, const float* stream_t193, const float* stream_t190) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t190[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t193[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret12(float* out, const float* layer_k_weight, const float* stream_t178) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t178[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t195(float* out, const float* stream_t179, const float* ret12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret12[i]);
}

// lemma: shape 1 1
__global__ void stream_t196(float* out, const float* stream_t195) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t195[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t197(float* out, const float* stream_t196) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t196[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t198(float* out, const float* stream_t197, const float* stream_t194) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t194[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t197[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t199(float* out, const float* stream_t197, const float* stream_t198) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t197[0] - stream_t198[0]);
}

// lemma: shape 1 1
__global__ void stream_t200(float* out, const float* stream_t199) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t199[0]);
}

// lemma: shape 1 1
__global__ void stream_t201(float* out, const float* stream_t193, const float* stream_t198) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t193[0] - stream_t198[0]);
}

// lemma: shape 1 1
__global__ void stream_t202(float* out, const float* stream_t201) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t201[0]);
}

// lemma: shape 1 1
__global__ void stream_t203(float* out, const float* stream_t189, const float* stream_t198) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t189[0] - stream_t198[0]);
}

// lemma: shape 1 1
__global__ void stream_t204(float* out, const float* stream_t203) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t203[0]);
}

// lemma: shape 1 1
__global__ void stream_t205(float* out, const float* stream_t185, const float* stream_t198) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t185[0] - stream_t198[0]);
}

// lemma: shape 1 1
__global__ void stream_t206(float* out, const float* stream_t205) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t205[0]);
}

// lemma: shape 1 1
__global__ void stream_t207(float* out, const float* stream_t182, const float* stream_t198) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t182[0] - stream_t198[0]);
}

// lemma: shape 1 1
__global__ void stream_t208(float* out, const float* stream_t207) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t207[0]);
}

// lemma: shape 1 1
__global__ void stream_t209(float* out, const float* stream_t208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t208[0];
}

// lemma: shape 1 1
__global__ void stream_t210(float* out, const float* stream_t209, const float* stream_t206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t209[0] + stream_t206[0]);
}

// lemma: shape 1 1
__global__ void stream_t211(float* out, const float* stream_t210, const float* stream_t204) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t210[0] + stream_t204[0]);
}

// lemma: shape 1 1
__global__ void stream_t212(float* out, const float* stream_t211, const float* stream_t202) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t211[0] + stream_t202[0]);
}

// lemma: shape 1 1
__global__ void stream_t213(float* out, const float* stream_t212, const float* stream_t200) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t212[0] + stream_t200[0]);
}

// lemma: shape 1 1
__global__ void stream_t214(float* out, const float* stream_t200, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t200[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t215(float* out, const float* stream_t214, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t214[0] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t216(float* out, const float* stream_t202, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t202[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t217(float* out, const float* stream_t216, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t216[0] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t218(float* out, const float* stream_t204, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t204[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t219(float* out, const float* stream_t218, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t218[0] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t220(float* out, const float* stream_t206, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t206[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t221(float* out, const float* stream_t220, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t220[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t222(float* out, const float* stream_t208, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t208[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t223(float* out, const float* stream_t222, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t222[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t224(float* out, const float* stream_t223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t223[i];
}

// lemma: shape 1 3
__global__ void stream_t225(float* out, const float* stream_t224, const float* stream_t221) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t224[i] + stream_t221[i]);
}

// lemma: shape 1 3
__global__ void stream_t226(float* out, const float* stream_t225, const float* stream_t219) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t225[i] + stream_t219[i]);
}

// lemma: shape 1 3
__global__ void stream_t227(float* out, const float* stream_t226, const float* stream_t217) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t226[i] + stream_t217[i]);
}

// lemma: shape 1 3
__global__ void stream_t228(float* out, const float* stream_t227, const float* stream_t215) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t227[i] + stream_t215[i]);
}

// lemma: shape 1 4
__global__ void stream_t229(float* out, const float* layer_out_weight, const float* stream_t228) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t228[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t230(float* out, const float* stream_t172, const float* stream_t229) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t172[i] + stream_t229[i]);
}

// lemma: shape 1 4
__global__ void stream_t231(float* out, const float* stream_t230) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t230[i] * stream_t230[i]);
}

// lemma: shape 1 1
__global__ void stream_t232(float* out, const float* stream_t231) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t231[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t233(float* out, const float* stream_t232) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t232[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t234(float* out, const float* stream_t233) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t233[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t235(float* out, const float* stream_t234) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t234[0]);
}

// lemma: shape 1 4
__global__ void stream_t236(float* out, const float* stream_t230, const float* stream_t235) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t230[i] / stream_t235[0]);
}

// lemma: shape 1 6
__global__ void stream_t237(float* out, const float* layer_up_weight, const float* stream_t236) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t236[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t238(float* out, const float* stream_t237) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t237[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t239(float* out, const float* layer_down_weight, const float* stream_t238) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t238[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret4(float* out, const float* stream_t230, const float* stream_t239) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t230[i] + stream_t239[i]);
}

// lemma: shape 1 4
__global__ void stream_t240(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((5 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t241(float* out, const float* stream_t240) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t240[i] * stream_t240[i]);
}

// lemma: shape 1 1
__global__ void stream_t242(float* out, const float* stream_t241) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t241[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t243(float* out, const float* stream_t242) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t242[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t244(float* out, const float* stream_t243) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t243[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t245(float* out, const float* stream_t244) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t244[0]);
}

// lemma: shape 1 4
__global__ void stream_t246(float* out, const float* stream_t240, const float* stream_t245) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t240[i] / stream_t245[0]);
}

// lemma: shape 1 3
__global__ void ret21(float* out, const float* layer_v_weight, const float* stream_t246) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t246[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t247(float* out, const float* layer_q_weight, const float* stream_t246) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t246[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t248(float* out, const float* stream_t247, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t249(float* out, const float* stream_t248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t248[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t250(float* out, const float* stream_t249) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t249[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t251(float* out, const float* stream_t247, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t252(float* out, const float* stream_t251) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t251[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t253(float* out, const float* stream_t252) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t252[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t254(float* out, const float* stream_t253, const float* stream_t250) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t250[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t253[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t255(float* out, const float* stream_t247, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret10[i]);
}

// lemma: shape 1 1
__global__ void stream_t256(float* out, const float* stream_t255) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t255[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t257(float* out, const float* stream_t256) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t256[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t258(float* out, const float* stream_t257, const float* stream_t254) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t254[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t257[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t259(float* out, const float* stream_t247, const float* ret11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret11[i]);
}

// lemma: shape 1 1
__global__ void stream_t260(float* out, const float* stream_t259) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t259[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t261(float* out, const float* stream_t260) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t260[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t262(float* out, const float* stream_t261, const float* stream_t258) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t258[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t261[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t263(float* out, const float* stream_t247, const float* ret12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret12[i]);
}

// lemma: shape 1 1
__global__ void stream_t264(float* out, const float* stream_t263) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t263[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t265(float* out, const float* stream_t264) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t264[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t266(float* out, const float* stream_t265, const float* stream_t262) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t262[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t265[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret13(float* out, const float* layer_k_weight, const float* stream_t246) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t246[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t267(float* out, const float* stream_t247, const float* ret13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret13[i]);
}

// lemma: shape 1 1
__global__ void stream_t268(float* out, const float* stream_t267) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t267[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t269(float* out, const float* stream_t268) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t268[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t270(float* out, const float* stream_t269, const float* stream_t266) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t266[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t269[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t271(float* out, const float* stream_t269, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t269[0] - stream_t270[0]);
}

// lemma: shape 1 1
__global__ void stream_t272(float* out, const float* stream_t271) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t271[0]);
}

// lemma: shape 1 1
__global__ void stream_t273(float* out, const float* stream_t265, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t265[0] - stream_t270[0]);
}

// lemma: shape 1 1
__global__ void stream_t274(float* out, const float* stream_t273) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t273[0]);
}

// lemma: shape 1 1
__global__ void stream_t275(float* out, const float* stream_t261, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t261[0] - stream_t270[0]);
}

// lemma: shape 1 1
__global__ void stream_t276(float* out, const float* stream_t275) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t275[0]);
}

// lemma: shape 1 1
__global__ void stream_t277(float* out, const float* stream_t257, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t257[0] - stream_t270[0]);
}

// lemma: shape 1 1
__global__ void stream_t278(float* out, const float* stream_t277) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t277[0]);
}

// lemma: shape 1 1
__global__ void stream_t279(float* out, const float* stream_t253, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t253[0] - stream_t270[0]);
}

// lemma: shape 1 1
__global__ void stream_t280(float* out, const float* stream_t279) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t279[0]);
}

// lemma: shape 1 1
__global__ void stream_t281(float* out, const float* stream_t250, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t250[0] - stream_t270[0]);
}

// lemma: shape 1 1
__global__ void stream_t282(float* out, const float* stream_t281) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t281[0]);
}

// lemma: shape 1 1
__global__ void stream_t283(float* out, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t282[0];
}

// lemma: shape 1 1
__global__ void stream_t284(float* out, const float* stream_t283, const float* stream_t280) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t283[0] + stream_t280[0]);
}

// lemma: shape 1 1
__global__ void stream_t285(float* out, const float* stream_t284, const float* stream_t278) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t284[0] + stream_t278[0]);
}

// lemma: shape 1 1
__global__ void stream_t286(float* out, const float* stream_t285, const float* stream_t276) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t285[0] + stream_t276[0]);
}

// lemma: shape 1 1
__global__ void stream_t287(float* out, const float* stream_t286, const float* stream_t274) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t286[0] + stream_t274[0]);
}

// lemma: shape 1 1
__global__ void stream_t288(float* out, const float* stream_t287, const float* stream_t272) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t287[0] + stream_t272[0]);
}

// lemma: shape 1 1
__global__ void stream_t289(float* out, const float* stream_t272, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t272[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t290(float* out, const float* stream_t289, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t289[0] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t291(float* out, const float* stream_t274, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t274[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t292(float* out, const float* stream_t291, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t291[0] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t293(float* out, const float* stream_t276, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t276[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t294(float* out, const float* stream_t293, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t293[0] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t295(float* out, const float* stream_t278, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t278[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t296(float* out, const float* stream_t295, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t295[0] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t297(float* out, const float* stream_t280, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t280[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t298(float* out, const float* stream_t297, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t297[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t299(float* out, const float* stream_t282, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t282[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t300(float* out, const float* stream_t299, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t299[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t301(float* out, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t300[i];
}

// lemma: shape 1 3
__global__ void stream_t302(float* out, const float* stream_t301, const float* stream_t298) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t301[i] + stream_t298[i]);
}

// lemma: shape 1 3
__global__ void stream_t303(float* out, const float* stream_t302, const float* stream_t296) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t302[i] + stream_t296[i]);
}

// lemma: shape 1 3
__global__ void stream_t304(float* out, const float* stream_t303, const float* stream_t294) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t303[i] + stream_t294[i]);
}

// lemma: shape 1 3
__global__ void stream_t305(float* out, const float* stream_t304, const float* stream_t292) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t304[i] + stream_t292[i]);
}

// lemma: shape 1 3
__global__ void stream_t306(float* out, const float* stream_t305, const float* stream_t290) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t305[i] + stream_t290[i]);
}

// lemma: shape 1 4
__global__ void stream_t307(float* out, const float* layer_out_weight, const float* stream_t306) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t306[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t308(float* out, const float* stream_t240, const float* stream_t307) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t240[i] + stream_t307[i]);
}

// lemma: shape 1 4
__global__ void stream_t309(float* out, const float* stream_t308) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t308[i] * stream_t308[i]);
}

// lemma: shape 1 1
__global__ void stream_t310(float* out, const float* stream_t309) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t309[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t311(float* out, const float* stream_t310) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t310[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t312(float* out, const float* stream_t311) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t311[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t313(float* out, const float* stream_t312) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t312[0]);
}

// lemma: shape 1 4
__global__ void stream_t314(float* out, const float* stream_t308, const float* stream_t313) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t308[i] / stream_t313[0]);
}

// lemma: shape 1 6
__global__ void stream_t315(float* out, const float* layer_up_weight, const float* stream_t314) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t314[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t316(float* out, const float* stream_t315) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t315[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t317(float* out, const float* layer_down_weight, const float* stream_t316) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t316[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret5(float* out, const float* stream_t308, const float* stream_t317) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t308[i] + stream_t317[i]);
}

// lemma: shape 1 4
__global__ void stream_t318(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((6 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t319(float* out, const float* stream_t318) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t318[i] * stream_t318[i]);
}

// lemma: shape 1 1
__global__ void stream_t320(float* out, const float* stream_t319) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t319[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t321(float* out, const float* stream_t320) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t320[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t322(float* out, const float* stream_t321) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t321[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t323(float* out, const float* stream_t322) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t322[0]);
}

// lemma: shape 1 4
__global__ void stream_t324(float* out, const float* stream_t318, const float* stream_t323) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t318[i] / stream_t323[0]);
}

// lemma: shape 1 3
__global__ void ret22(float* out, const float* layer_v_weight, const float* stream_t324) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t324[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t325(float* out, const float* layer_q_weight, const float* stream_t324) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t324[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t326(float* out, const float* stream_t325, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t327(float* out, const float* stream_t326) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t326[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t328(float* out, const float* stream_t327) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t327[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t329(float* out, const float* stream_t325, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t330(float* out, const float* stream_t329) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t329[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t331(float* out, const float* stream_t330) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t330[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t332(float* out, const float* stream_t331, const float* stream_t328) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t328[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t331[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t333(float* out, const float* stream_t325, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret10[i]);
}

// lemma: shape 1 1
__global__ void stream_t334(float* out, const float* stream_t333) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t333[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t335(float* out, const float* stream_t334) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t334[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t336(float* out, const float* stream_t335, const float* stream_t332) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t332[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t335[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t337(float* out, const float* stream_t325, const float* ret11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret11[i]);
}

// lemma: shape 1 1
__global__ void stream_t338(float* out, const float* stream_t337) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t337[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t339(float* out, const float* stream_t338) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t338[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t340(float* out, const float* stream_t339, const float* stream_t336) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t336[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t339[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t341(float* out, const float* stream_t325, const float* ret12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret12[i]);
}

// lemma: shape 1 1
__global__ void stream_t342(float* out, const float* stream_t341) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t341[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t343(float* out, const float* stream_t342) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t342[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t344(float* out, const float* stream_t343, const float* stream_t340) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t340[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t343[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t345(float* out, const float* stream_t325, const float* ret13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret13[i]);
}

// lemma: shape 1 1
__global__ void stream_t346(float* out, const float* stream_t345) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t345[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t347(float* out, const float* stream_t346) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t346[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t348(float* out, const float* stream_t347, const float* stream_t344) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t344[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t347[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret14(float* out, const float* layer_k_weight, const float* stream_t324) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t324[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t349(float* out, const float* stream_t325, const float* ret14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret14[i]);
}

// lemma: shape 1 1
__global__ void stream_t350(float* out, const float* stream_t349) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t349[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t351(float* out, const float* stream_t350) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t350[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t352(float* out, const float* stream_t351, const float* stream_t348) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t348[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t351[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t353(float* out, const float* stream_t351, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t351[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t354(float* out, const float* stream_t353) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t353[0]);
}

// lemma: shape 1 1
__global__ void stream_t355(float* out, const float* stream_t347, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t347[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t356(float* out, const float* stream_t355) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t355[0]);
}

// lemma: shape 1 1
__global__ void stream_t357(float* out, const float* stream_t343, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t343[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t358(float* out, const float* stream_t357) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t357[0]);
}

// lemma: shape 1 1
__global__ void stream_t359(float* out, const float* stream_t339, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t339[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t360(float* out, const float* stream_t359) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t359[0]);
}

// lemma: shape 1 1
__global__ void stream_t361(float* out, const float* stream_t335, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t335[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t362(float* out, const float* stream_t361) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t361[0]);
}

// lemma: shape 1 1
__global__ void stream_t363(float* out, const float* stream_t331, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t331[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t364(float* out, const float* stream_t363) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t363[0]);
}

// lemma: shape 1 1
__global__ void stream_t365(float* out, const float* stream_t328, const float* stream_t352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t328[0] - stream_t352[0]);
}

// lemma: shape 1 1
__global__ void stream_t366(float* out, const float* stream_t365) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t365[0]);
}

// lemma: shape 1 1
__global__ void stream_t367(float* out, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t366[0];
}

// lemma: shape 1 1
__global__ void stream_t368(float* out, const float* stream_t367, const float* stream_t364) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t367[0] + stream_t364[0]);
}

// lemma: shape 1 1
__global__ void stream_t369(float* out, const float* stream_t368, const float* stream_t362) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t368[0] + stream_t362[0]);
}

// lemma: shape 1 1
__global__ void stream_t370(float* out, const float* stream_t369, const float* stream_t360) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t369[0] + stream_t360[0]);
}

// lemma: shape 1 1
__global__ void stream_t371(float* out, const float* stream_t370, const float* stream_t358) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t370[0] + stream_t358[0]);
}

// lemma: shape 1 1
__global__ void stream_t372(float* out, const float* stream_t371, const float* stream_t356) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t371[0] + stream_t356[0]);
}

// lemma: shape 1 1
__global__ void stream_t373(float* out, const float* stream_t372, const float* stream_t354) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t372[0] + stream_t354[0]);
}

// lemma: shape 1 1
__global__ void stream_t374(float* out, const float* stream_t354, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t354[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t375(float* out, const float* stream_t374, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t374[0] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t376(float* out, const float* stream_t356, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t356[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t377(float* out, const float* stream_t376, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t376[0] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t378(float* out, const float* stream_t358, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t358[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t379(float* out, const float* stream_t378, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t378[0] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t380(float* out, const float* stream_t360, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t360[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t381(float* out, const float* stream_t380, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t380[0] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t382(float* out, const float* stream_t362, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t362[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t383(float* out, const float* stream_t382, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t382[0] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t384(float* out, const float* stream_t364, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t364[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t385(float* out, const float* stream_t384, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t384[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t386(float* out, const float* stream_t366, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t366[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t387(float* out, const float* stream_t386, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t386[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t388(float* out, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t387[i];
}

// lemma: shape 1 3
__global__ void stream_t389(float* out, const float* stream_t388, const float* stream_t385) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t388[i] + stream_t385[i]);
}

// lemma: shape 1 3
__global__ void stream_t390(float* out, const float* stream_t389, const float* stream_t383) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t389[i] + stream_t383[i]);
}

// lemma: shape 1 3
__global__ void stream_t391(float* out, const float* stream_t390, const float* stream_t381) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t390[i] + stream_t381[i]);
}

// lemma: shape 1 3
__global__ void stream_t392(float* out, const float* stream_t391, const float* stream_t379) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t391[i] + stream_t379[i]);
}

// lemma: shape 1 3
__global__ void stream_t393(float* out, const float* stream_t392, const float* stream_t377) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t392[i] + stream_t377[i]);
}

// lemma: shape 1 3
__global__ void stream_t394(float* out, const float* stream_t393, const float* stream_t375) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t393[i] + stream_t375[i]);
}

// lemma: shape 1 4
__global__ void stream_t395(float* out, const float* layer_out_weight, const float* stream_t394) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t394[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t396(float* out, const float* stream_t318, const float* stream_t395) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t318[i] + stream_t395[i]);
}

// lemma: shape 1 4
__global__ void stream_t397(float* out, const float* stream_t396) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t396[i] * stream_t396[i]);
}

// lemma: shape 1 1
__global__ void stream_t398(float* out, const float* stream_t397) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t397[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t399(float* out, const float* stream_t398) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t398[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t400(float* out, const float* stream_t399) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t399[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t401(float* out, const float* stream_t400) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t400[0]);
}

// lemma: shape 1 4
__global__ void stream_t402(float* out, const float* stream_t396, const float* stream_t401) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t396[i] / stream_t401[0]);
}

// lemma: shape 1 6
__global__ void stream_t403(float* out, const float* layer_up_weight, const float* stream_t402) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t402[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t404(float* out, const float* stream_t403) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t403[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t405(float* out, const float* layer_down_weight, const float* stream_t404) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t404[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret6(float* out, const float* stream_t396, const float* stream_t405) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t396[i] + stream_t405[i]);
}

// lemma: shape 1 4
__global__ void stream_t406(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((7 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t407(float* out, const float* stream_t406) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t406[i] * stream_t406[i]);
}

// lemma: shape 1 1
__global__ void stream_t408(float* out, const float* stream_t407) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t407[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t409(float* out, const float* stream_t408) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t408[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t410(float* out, const float* stream_t409) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t409[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t411(float* out, const float* stream_t410) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t410[0]);
}

// lemma: shape 1 4
__global__ void stream_t412(float* out, const float* stream_t406, const float* stream_t411) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t406[i] / stream_t411[0]);
}

// lemma: shape 1 3
__global__ void ret23(float* out, const float* layer_v_weight, const float* stream_t412) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t412[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t413(float* out, const float* layer_q_weight, const float* stream_t412) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t412[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t414(float* out, const float* stream_t413, const float* ret8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret8[i]);
}

// lemma: shape 1 1
__global__ void stream_t415(float* out, const float* stream_t414) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t414[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t416(float* out, const float* stream_t415) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t415[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t417(float* out, const float* stream_t413, const float* ret9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret9[i]);
}

// lemma: shape 1 1
__global__ void stream_t418(float* out, const float* stream_t417) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t417[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t419(float* out, const float* stream_t418) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t418[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t420(float* out, const float* stream_t419, const float* stream_t416) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t416[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t419[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t421(float* out, const float* stream_t413, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret10[i]);
}

// lemma: shape 1 1
__global__ void stream_t422(float* out, const float* stream_t421) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t421[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t423(float* out, const float* stream_t422) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t422[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t424(float* out, const float* stream_t423, const float* stream_t420) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t420[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t423[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t425(float* out, const float* stream_t413, const float* ret11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret11[i]);
}

// lemma: shape 1 1
__global__ void stream_t426(float* out, const float* stream_t425) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t425[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t427(float* out, const float* stream_t426) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t426[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t428(float* out, const float* stream_t427, const float* stream_t424) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t424[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t427[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t429(float* out, const float* stream_t413, const float* ret12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret12[i]);
}

// lemma: shape 1 1
__global__ void stream_t430(float* out, const float* stream_t429) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t429[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t431(float* out, const float* stream_t430) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t430[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t432(float* out, const float* stream_t431, const float* stream_t428) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t428[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t431[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t433(float* out, const float* stream_t413, const float* ret13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret13[i]);
}

// lemma: shape 1 1
__global__ void stream_t434(float* out, const float* stream_t433) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t433[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t435(float* out, const float* stream_t434) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t434[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t436(float* out, const float* stream_t435, const float* stream_t432) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t432[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t435[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t437(float* out, const float* stream_t413, const float* ret14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret14[i]);
}

// lemma: shape 1 1
__global__ void stream_t438(float* out, const float* stream_t437) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t437[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t439(float* out, const float* stream_t438) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t438[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t440(float* out, const float* stream_t439, const float* stream_t436) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t436[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t439[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret15(float* out, const float* layer_k_weight, const float* stream_t412) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t412[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t441(float* out, const float* stream_t413, const float* ret15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret15[i]);
}

// lemma: shape 1 1
__global__ void stream_t442(float* out, const float* stream_t441) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t441[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t443(float* out, const float* stream_t442) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t442[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t444(float* out, const float* stream_t443, const float* stream_t440) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t440[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t443[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t445(float* out, const float* stream_t443, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t443[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t446(float* out, const float* stream_t445) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t445[0]);
}

// lemma: shape 1 1
__global__ void stream_t447(float* out, const float* stream_t439, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t439[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t448(float* out, const float* stream_t447) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t447[0]);
}

// lemma: shape 1 1
__global__ void stream_t449(float* out, const float* stream_t435, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t435[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t450(float* out, const float* stream_t449) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t449[0]);
}

// lemma: shape 1 1
__global__ void stream_t451(float* out, const float* stream_t431, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t431[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t452(float* out, const float* stream_t451) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t451[0]);
}

// lemma: shape 1 1
__global__ void stream_t453(float* out, const float* stream_t427, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t427[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t454(float* out, const float* stream_t453) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t453[0]);
}

// lemma: shape 1 1
__global__ void stream_t455(float* out, const float* stream_t423, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t423[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t456(float* out, const float* stream_t455) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t455[0]);
}

// lemma: shape 1 1
__global__ void stream_t457(float* out, const float* stream_t419, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t419[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t458(float* out, const float* stream_t457) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t457[0]);
}

// lemma: shape 1 1
__global__ void stream_t459(float* out, const float* stream_t416, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t416[0] - stream_t444[0]);
}

// lemma: shape 1 1
__global__ void stream_t460(float* out, const float* stream_t459) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t459[0]);
}

// lemma: shape 1 1
__global__ void stream_t461(float* out, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t460[0];
}

// lemma: shape 1 1
__global__ void stream_t462(float* out, const float* stream_t461, const float* stream_t458) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t461[0] + stream_t458[0]);
}

// lemma: shape 1 1
__global__ void stream_t463(float* out, const float* stream_t462, const float* stream_t456) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t462[0] + stream_t456[0]);
}

// lemma: shape 1 1
__global__ void stream_t464(float* out, const float* stream_t463, const float* stream_t454) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t463[0] + stream_t454[0]);
}

// lemma: shape 1 1
__global__ void stream_t465(float* out, const float* stream_t464, const float* stream_t452) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t464[0] + stream_t452[0]);
}

// lemma: shape 1 1
__global__ void stream_t466(float* out, const float* stream_t465, const float* stream_t450) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t465[0] + stream_t450[0]);
}

// lemma: shape 1 1
__global__ void stream_t467(float* out, const float* stream_t466, const float* stream_t448) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t466[0] + stream_t448[0]);
}

// lemma: shape 1 1
__global__ void stream_t468(float* out, const float* stream_t467, const float* stream_t446) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t467[0] + stream_t446[0]);
}

// lemma: shape 1 1
__global__ void stream_t469(float* out, const float* stream_t446, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t446[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t470(float* out, const float* stream_t469, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t469[0] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t471(float* out, const float* stream_t448, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t448[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t472(float* out, const float* stream_t471, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t471[0] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t473(float* out, const float* stream_t450, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t450[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t474(float* out, const float* stream_t473, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t473[0] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t475(float* out, const float* stream_t452, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t452[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t476(float* out, const float* stream_t475, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t475[0] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t477(float* out, const float* stream_t454, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t454[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t478(float* out, const float* stream_t477, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t477[0] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t479(float* out, const float* stream_t456, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t456[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t480(float* out, const float* stream_t479, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t479[0] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t481(float* out, const float* stream_t458, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t458[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t482(float* out, const float* stream_t481, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t481[0] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t483(float* out, const float* stream_t460, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t460[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t484(float* out, const float* stream_t483, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t483[0] * ret16[i]);
}

// lemma: shape 1 3
__global__ void stream_t485(float* out, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t484[i];
}

// lemma: shape 1 3
__global__ void stream_t486(float* out, const float* stream_t485, const float* stream_t482) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t485[i] + stream_t482[i]);
}

// lemma: shape 1 3
__global__ void stream_t487(float* out, const float* stream_t486, const float* stream_t480) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t486[i] + stream_t480[i]);
}

// lemma: shape 1 3
__global__ void stream_t488(float* out, const float* stream_t487, const float* stream_t478) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t487[i] + stream_t478[i]);
}

// lemma: shape 1 3
__global__ void stream_t489(float* out, const float* stream_t488, const float* stream_t476) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t488[i] + stream_t476[i]);
}

// lemma: shape 1 3
__global__ void stream_t490(float* out, const float* stream_t489, const float* stream_t474) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t489[i] + stream_t474[i]);
}

// lemma: shape 1 3
__global__ void stream_t491(float* out, const float* stream_t490, const float* stream_t472) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t490[i] + stream_t472[i]);
}

// lemma: shape 1 3
__global__ void stream_t492(float* out, const float* stream_t491, const float* stream_t470) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t491[i] + stream_t470[i]);
}

// lemma: shape 1 4
__global__ void stream_t493(float* out, const float* layer_out_weight, const float* stream_t492) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t492[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t494(float* out, const float* stream_t406, const float* stream_t493) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t406[i] + stream_t493[i]);
}

// lemma: shape 1 4
__global__ void stream_t495(float* out, const float* stream_t494) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t494[i] * stream_t494[i]);
}

// lemma: shape 1 1
__global__ void stream_t496(float* out, const float* stream_t495) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t495[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t497(float* out, const float* stream_t496) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t496[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t498(float* out, const float* stream_t497) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t497[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t499(float* out, const float* stream_t498) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t498[0]);
}

// lemma: shape 1 4
__global__ void stream_t500(float* out, const float* stream_t494, const float* stream_t499) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t494[i] / stream_t499[0]);
}

// lemma: shape 1 6
__global__ void stream_t501(float* out, const float* layer_up_weight, const float* stream_t500) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t500[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t502(float* out, const float* stream_t501) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t501[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t503(float* out, const float* layer_down_weight, const float* stream_t502) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t502[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret7(float* out, const float* stream_t494, const float* stream_t503) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t494[i] + stream_t503[i]);
}
