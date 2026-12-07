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
__global__ void stream_t7(float* out, const float* layer_v_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t8(float* out, const float* layer_k_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t9(float* out, const float* layer_q_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t10(float* out, const float* stream_t9, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t9[i] * stream_t8[i]);
}

// lemma: shape 1 1
__global__ void stream_t11(float* out, const float* stream_t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t10[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t12(float* out, const float* stream_t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t11[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t13(float* out, const float* stream_t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t12[0] - stream_t12[0]);
}

// lemma: shape 1 1
__global__ void stream_t14(float* out, const float* stream_t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t13[0]);
}

// lemma: shape 1 1
__global__ void stream_t15(float* out, const float* stream_t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t14[0];
}

// lemma: shape 1 1
__global__ void stream_t16(float* out, const float* stream_t14, const float* stream_t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t14[0] / stream_t15[0]);
}

// lemma: shape 1 3
__global__ void stream_t17(float* out, const float* stream_t16, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t16[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t18(float* out, const float* stream_t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t17[i];
}

// lemma: shape 1 4
__global__ void stream_t19(float* out, const float* layer_out_weight, const float* stream_t18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t18[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t20(float* out, const float* stream_t0, const float* stream_t19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t0[i] + stream_t19[i]);
}

// lemma: shape 1 4
__global__ void stream_t21(float* out, const float* stream_t20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t20[i] * stream_t20[i]);
}

// lemma: shape 1 1
__global__ void stream_t22(float* out, const float* stream_t21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t21[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t23(float* out, const float* stream_t22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t22[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t24(float* out, const float* stream_t23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t23[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t25(float* out, const float* stream_t24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t24[0]);
}

// lemma: shape 1 4
__global__ void stream_t26(float* out, const float* stream_t20, const float* stream_t25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t20[i] / stream_t25[0]);
}

// lemma: shape 1 6
__global__ void stream_t27(float* out, const float* layer_up_weight, const float* stream_t26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t26[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t28(float* out, const float* stream_t27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t27[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t29(float* out, const float* layer_down_weight, const float* stream_t28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t28[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret0(float* out, const float* stream_t20, const float* stream_t29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t20[i] + stream_t29[i]);
}

// lemma: shape 1 4
__global__ void stream_t30(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[(4 + i)];
}

// lemma: shape 1 4
__global__ void stream_t31(float* out, const float* stream_t30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t30[i] * stream_t30[i]);
}

// lemma: shape 1 1
__global__ void stream_t32(float* out, const float* stream_t31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t31[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t33(float* out, const float* stream_t32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t32[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t34(float* out, const float* stream_t33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t33[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t35(float* out, const float* stream_t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t34[0]);
}

// lemma: shape 1 4
__global__ void stream_t36(float* out, const float* stream_t30, const float* stream_t35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t30[i] / stream_t35[0]);
}

// lemma: shape 1 3
__global__ void stream_t37(float* out, const float* layer_v_weight, const float* stream_t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t36[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t38(float* out, const float* layer_q_weight, const float* stream_t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t36[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t39(float* out, const float* stream_t38, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t38[i] * stream_t8[i]);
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

// lemma: shape 1 3
__global__ void stream_t42(float* out, const float* layer_k_weight, const float* stream_t36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t36[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t43(float* out, const float* stream_t38, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t38[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t44(float* out, const float* stream_t43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t43[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t45(float* out, const float* stream_t44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t44[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t46(float* out, const float* stream_t45, const float* stream_t41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t41[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t45[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t47(float* out, const float* stream_t45, const float* stream_t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t45[0] - stream_t46[0]);
}

// lemma: shape 1 1
__global__ void stream_t48(float* out, const float* stream_t47) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t47[0]);
}

// lemma: shape 1 1
__global__ void stream_t49(float* out, const float* stream_t41, const float* stream_t46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t41[0] - stream_t46[0]);
}

// lemma: shape 1 1
__global__ void stream_t50(float* out, const float* stream_t49) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t49[0]);
}

// lemma: shape 1 1
__global__ void stream_t51(float* out, const float* stream_t50) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t50[0];
}

// lemma: shape 1 1
__global__ void stream_t52(float* out, const float* stream_t51, const float* stream_t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t51[0] + stream_t48[0]);
}

// lemma: shape 1 1
__global__ void stream_t53(float* out, const float* stream_t48, const float* stream_t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t48[0] / stream_t52[0]);
}

// lemma: shape 1 3
__global__ void stream_t54(float* out, const float* stream_t53, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t53[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t55(float* out, const float* stream_t50, const float* stream_t52) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t50[0] / stream_t52[0]);
}

// lemma: shape 1 3
__global__ void stream_t56(float* out, const float* stream_t55, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t55[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t57(float* out, const float* stream_t56) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t56[i];
}

// lemma: shape 1 3
__global__ void stream_t58(float* out, const float* stream_t57, const float* stream_t54) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t57[i] + stream_t54[i]);
}

// lemma: shape 1 4
__global__ void stream_t59(float* out, const float* layer_out_weight, const float* stream_t58) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t58[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t60(float* out, const float* stream_t30, const float* stream_t59) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t30[i] + stream_t59[i]);
}

// lemma: shape 1 4
__global__ void stream_t61(float* out, const float* stream_t60) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t60[i] * stream_t60[i]);
}

// lemma: shape 1 1
__global__ void stream_t62(float* out, const float* stream_t61) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t61[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t63(float* out, const float* stream_t62) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t62[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t64(float* out, const float* stream_t63) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t63[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t65(float* out, const float* stream_t64) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t64[0]);
}

// lemma: shape 1 4
__global__ void stream_t66(float* out, const float* stream_t60, const float* stream_t65) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t60[i] / stream_t65[0]);
}

// lemma: shape 1 6
__global__ void stream_t67(float* out, const float* layer_up_weight, const float* stream_t66) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t66[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t68(float* out, const float* stream_t67) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t67[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t69(float* out, const float* layer_down_weight, const float* stream_t68) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t68[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret1(float* out, const float* stream_t60, const float* stream_t69) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t60[i] + stream_t69[i]);
}

// lemma: shape 1 4
__global__ void stream_t70(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((2 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t71(float* out, const float* stream_t70) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t70[i] * stream_t70[i]);
}

// lemma: shape 1 1
__global__ void stream_t72(float* out, const float* stream_t71) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t71[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t73(float* out, const float* stream_t72) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t72[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t74(float* out, const float* stream_t73) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t73[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t75(float* out, const float* stream_t74) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t74[0]);
}

// lemma: shape 1 4
__global__ void stream_t76(float* out, const float* stream_t70, const float* stream_t75) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t70[i] / stream_t75[0]);
}

// lemma: shape 1 3
__global__ void stream_t77(float* out, const float* layer_v_weight, const float* stream_t76) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t76[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t78(float* out, const float* layer_q_weight, const float* stream_t76) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t76[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t79(float* out, const float* stream_t78, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t78[i] * stream_t8[i]);
}

// lemma: shape 1 1
__global__ void stream_t80(float* out, const float* stream_t79) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t79[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t81(float* out, const float* stream_t80) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t80[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t82(float* out, const float* stream_t78, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t78[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t83(float* out, const float* stream_t82) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t82[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t84(float* out, const float* stream_t83) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t83[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t85(float* out, const float* stream_t84, const float* stream_t81) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t81[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t84[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t86(float* out, const float* layer_k_weight, const float* stream_t76) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t76[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t87(float* out, const float* stream_t78, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t78[i] * stream_t86[i]);
}

// lemma: shape 1 1
__global__ void stream_t88(float* out, const float* stream_t87) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t87[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t89(float* out, const float* stream_t88) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t88[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t90(float* out, const float* stream_t89, const float* stream_t85) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t85[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t89[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t91(float* out, const float* stream_t89, const float* stream_t90) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t89[0] - stream_t90[0]);
}

// lemma: shape 1 1
__global__ void stream_t92(float* out, const float* stream_t91) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t91[0]);
}

// lemma: shape 1 1
__global__ void stream_t93(float* out, const float* stream_t84, const float* stream_t90) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t84[0] - stream_t90[0]);
}

// lemma: shape 1 1
__global__ void stream_t94(float* out, const float* stream_t93) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t93[0]);
}

// lemma: shape 1 1
__global__ void stream_t95(float* out, const float* stream_t81, const float* stream_t90) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t81[0] - stream_t90[0]);
}

// lemma: shape 1 1
__global__ void stream_t96(float* out, const float* stream_t95) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t95[0]);
}

// lemma: shape 1 1
__global__ void stream_t97(float* out, const float* stream_t96) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t96[0];
}

// lemma: shape 1 1
__global__ void stream_t98(float* out, const float* stream_t97, const float* stream_t94) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t97[0] + stream_t94[0]);
}

// lemma: shape 1 1
__global__ void stream_t99(float* out, const float* stream_t98, const float* stream_t92) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t98[0] + stream_t92[0]);
}

// lemma: shape 1 1
__global__ void stream_t100(float* out, const float* stream_t92, const float* stream_t99) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t92[0] / stream_t99[0]);
}

// lemma: shape 1 3
__global__ void stream_t101(float* out, const float* stream_t100, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t100[0] * stream_t77[i]);
}

// lemma: shape 1 1
__global__ void stream_t102(float* out, const float* stream_t94, const float* stream_t99) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t94[0] / stream_t99[0]);
}

// lemma: shape 1 3
__global__ void stream_t103(float* out, const float* stream_t102, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t102[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t104(float* out, const float* stream_t96, const float* stream_t99) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t96[0] / stream_t99[0]);
}

// lemma: shape 1 3
__global__ void stream_t105(float* out, const float* stream_t104, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t104[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t106(float* out, const float* stream_t105) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t105[i];
}

// lemma: shape 1 3
__global__ void stream_t107(float* out, const float* stream_t106, const float* stream_t103) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t106[i] + stream_t103[i]);
}

// lemma: shape 1 3
__global__ void stream_t108(float* out, const float* stream_t107, const float* stream_t101) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t107[i] + stream_t101[i]);
}

// lemma: shape 1 4
__global__ void stream_t109(float* out, const float* layer_out_weight, const float* stream_t108) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t108[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t110(float* out, const float* stream_t70, const float* stream_t109) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t70[i] + stream_t109[i]);
}

// lemma: shape 1 4
__global__ void stream_t111(float* out, const float* stream_t110) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t110[i] * stream_t110[i]);
}

// lemma: shape 1 1
__global__ void stream_t112(float* out, const float* stream_t111) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t111[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t113(float* out, const float* stream_t112) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t112[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t114(float* out, const float* stream_t113) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t113[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t115(float* out, const float* stream_t114) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t114[0]);
}

// lemma: shape 1 4
__global__ void stream_t116(float* out, const float* stream_t110, const float* stream_t115) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t110[i] / stream_t115[0]);
}

// lemma: shape 1 6
__global__ void stream_t117(float* out, const float* layer_up_weight, const float* stream_t116) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t116[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t118(float* out, const float* stream_t117) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t117[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t119(float* out, const float* layer_down_weight, const float* stream_t118) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t118[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret2(float* out, const float* stream_t110, const float* stream_t119) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t110[i] + stream_t119[i]);
}
