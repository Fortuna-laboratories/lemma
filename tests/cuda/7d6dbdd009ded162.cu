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

// lemma: shape 1 4
__global__ void stream_t120(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((3 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t121(float* out, const float* stream_t120) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t120[i] * stream_t120[i]);
}

// lemma: shape 1 1
__global__ void stream_t122(float* out, const float* stream_t121) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t121[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t123(float* out, const float* stream_t122) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t122[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t124(float* out, const float* stream_t123) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t123[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t125(float* out, const float* stream_t124) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t124[0]);
}

// lemma: shape 1 4
__global__ void stream_t126(float* out, const float* stream_t120, const float* stream_t125) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t120[i] / stream_t125[0]);
}

// lemma: shape 1 3
__global__ void stream_t127(float* out, const float* layer_v_weight, const float* stream_t126) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t126[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t128(float* out, const float* layer_q_weight, const float* stream_t126) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t126[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t129(float* out, const float* stream_t128, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t128[i] * stream_t8[i]);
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

// lemma: shape 1 3
__global__ void stream_t132(float* out, const float* stream_t128, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t128[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t133(float* out, const float* stream_t132) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t132[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t134(float* out, const float* stream_t133) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t133[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t135(float* out, const float* stream_t134, const float* stream_t131) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t131[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t134[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t136(float* out, const float* stream_t128, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t128[i] * stream_t86[i]);
}

// lemma: shape 1 1
__global__ void stream_t137(float* out, const float* stream_t136) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t136[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t138(float* out, const float* stream_t137) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t137[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t139(float* out, const float* stream_t138, const float* stream_t135) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t135[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t138[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t140(float* out, const float* layer_k_weight, const float* stream_t126) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t126[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t141(float* out, const float* stream_t128, const float* stream_t140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t128[i] * stream_t140[i]);
}

// lemma: shape 1 1
__global__ void stream_t142(float* out, const float* stream_t141) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t141[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t143(float* out, const float* stream_t142) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t142[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t144(float* out, const float* stream_t143, const float* stream_t139) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t139[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t143[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t145(float* out, const float* stream_t143, const float* stream_t144) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t143[0] - stream_t144[0]);
}

// lemma: shape 1 1
__global__ void stream_t146(float* out, const float* stream_t145) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t145[0]);
}

// lemma: shape 1 1
__global__ void stream_t147(float* out, const float* stream_t138, const float* stream_t144) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t138[0] - stream_t144[0]);
}

// lemma: shape 1 1
__global__ void stream_t148(float* out, const float* stream_t147) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t147[0]);
}

// lemma: shape 1 1
__global__ void stream_t149(float* out, const float* stream_t134, const float* stream_t144) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t134[0] - stream_t144[0]);
}

// lemma: shape 1 1
__global__ void stream_t150(float* out, const float* stream_t149) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t149[0]);
}

// lemma: shape 1 1
__global__ void stream_t151(float* out, const float* stream_t131, const float* stream_t144) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t131[0] - stream_t144[0]);
}

// lemma: shape 1 1
__global__ void stream_t152(float* out, const float* stream_t151) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t151[0]);
}

// lemma: shape 1 1
__global__ void stream_t153(float* out, const float* stream_t152) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t152[0];
}

// lemma: shape 1 1
__global__ void stream_t154(float* out, const float* stream_t153, const float* stream_t150) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t153[0] + stream_t150[0]);
}

// lemma: shape 1 1
__global__ void stream_t155(float* out, const float* stream_t154, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t154[0] + stream_t148[0]);
}

// lemma: shape 1 1
__global__ void stream_t156(float* out, const float* stream_t155, const float* stream_t146) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t155[0] + stream_t146[0]);
}

// lemma: shape 1 1
__global__ void stream_t157(float* out, const float* stream_t146, const float* stream_t156) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t146[0] / stream_t156[0]);
}

// lemma: shape 1 3
__global__ void stream_t158(float* out, const float* stream_t157, const float* stream_t127) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t157[0] * stream_t127[i]);
}

// lemma: shape 1 1
__global__ void stream_t159(float* out, const float* stream_t148, const float* stream_t156) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t148[0] / stream_t156[0]);
}

// lemma: shape 1 3
__global__ void stream_t160(float* out, const float* stream_t159, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t159[0] * stream_t77[i]);
}

// lemma: shape 1 1
__global__ void stream_t161(float* out, const float* stream_t150, const float* stream_t156) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t150[0] / stream_t156[0]);
}

// lemma: shape 1 3
__global__ void stream_t162(float* out, const float* stream_t161, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t161[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t163(float* out, const float* stream_t152, const float* stream_t156) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t152[0] / stream_t156[0]);
}

// lemma: shape 1 3
__global__ void stream_t164(float* out, const float* stream_t163, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t163[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t165(float* out, const float* stream_t164) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t164[i];
}

// lemma: shape 1 3
__global__ void stream_t166(float* out, const float* stream_t165, const float* stream_t162) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t165[i] + stream_t162[i]);
}

// lemma: shape 1 3
__global__ void stream_t167(float* out, const float* stream_t166, const float* stream_t160) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t166[i] + stream_t160[i]);
}

// lemma: shape 1 3
__global__ void stream_t168(float* out, const float* stream_t167, const float* stream_t158) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t167[i] + stream_t158[i]);
}

// lemma: shape 1 4
__global__ void stream_t169(float* out, const float* layer_out_weight, const float* stream_t168) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t168[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t170(float* out, const float* stream_t120, const float* stream_t169) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t120[i] + stream_t169[i]);
}

// lemma: shape 1 4
__global__ void stream_t171(float* out, const float* stream_t170) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t170[i] * stream_t170[i]);
}

// lemma: shape 1 1
__global__ void stream_t172(float* out, const float* stream_t171) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t171[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t173(float* out, const float* stream_t172) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t172[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t174(float* out, const float* stream_t173) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t173[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t175(float* out, const float* stream_t174) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t174[0]);
}

// lemma: shape 1 4
__global__ void stream_t176(float* out, const float* stream_t170, const float* stream_t175) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t170[i] / stream_t175[0]);
}

// lemma: shape 1 6
__global__ void stream_t177(float* out, const float* layer_up_weight, const float* stream_t176) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t176[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t178(float* out, const float* stream_t177) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t177[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t179(float* out, const float* layer_down_weight, const float* stream_t178) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t178[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret3(float* out, const float* stream_t170, const float* stream_t179) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t170[i] + stream_t179[i]);
}

// lemma: shape 1 4
__global__ void stream_t180(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((4 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t181(float* out, const float* stream_t180) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t180[i] * stream_t180[i]);
}

// lemma: shape 1 1
__global__ void stream_t182(float* out, const float* stream_t181) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t181[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t183(float* out, const float* stream_t182) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t182[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t184(float* out, const float* stream_t183) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t183[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t185(float* out, const float* stream_t184) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t184[0]);
}

// lemma: shape 1 4
__global__ void stream_t186(float* out, const float* stream_t180, const float* stream_t185) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t180[i] / stream_t185[0]);
}

// lemma: shape 1 3
__global__ void stream_t187(float* out, const float* layer_v_weight, const float* stream_t186) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t186[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t188(float* out, const float* layer_q_weight, const float* stream_t186) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t186[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t189(float* out, const float* stream_t188, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t188[i] * stream_t8[i]);
}

// lemma: shape 1 1
__global__ void stream_t190(float* out, const float* stream_t189) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t189[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t191(float* out, const float* stream_t190) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t190[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t192(float* out, const float* stream_t188, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t188[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t193(float* out, const float* stream_t192) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t192[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t194(float* out, const float* stream_t193) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t193[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t195(float* out, const float* stream_t194, const float* stream_t191) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t191[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t194[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t196(float* out, const float* stream_t188, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t188[i] * stream_t86[i]);
}

// lemma: shape 1 1
__global__ void stream_t197(float* out, const float* stream_t196) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t196[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t198(float* out, const float* stream_t197) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t197[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t199(float* out, const float* stream_t198, const float* stream_t195) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t195[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t198[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t200(float* out, const float* stream_t188, const float* stream_t140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t188[i] * stream_t140[i]);
}

// lemma: shape 1 1
__global__ void stream_t201(float* out, const float* stream_t200) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t200[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t202(float* out, const float* stream_t201) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t201[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t203(float* out, const float* stream_t202, const float* stream_t199) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t199[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t202[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t204(float* out, const float* layer_k_weight, const float* stream_t186) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t186[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t205(float* out, const float* stream_t188, const float* stream_t204) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t188[i] * stream_t204[i]);
}

// lemma: shape 1 1
__global__ void stream_t206(float* out, const float* stream_t205) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t205[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t207(float* out, const float* stream_t206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t206[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t208(float* out, const float* stream_t207, const float* stream_t203) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t203[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t207[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t209(float* out, const float* stream_t207, const float* stream_t208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t207[0] - stream_t208[0]);
}

// lemma: shape 1 1
__global__ void stream_t210(float* out, const float* stream_t209) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t209[0]);
}

// lemma: shape 1 1
__global__ void stream_t211(float* out, const float* stream_t202, const float* stream_t208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t202[0] - stream_t208[0]);
}

// lemma: shape 1 1
__global__ void stream_t212(float* out, const float* stream_t211) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t211[0]);
}

// lemma: shape 1 1
__global__ void stream_t213(float* out, const float* stream_t198, const float* stream_t208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t198[0] - stream_t208[0]);
}

// lemma: shape 1 1
__global__ void stream_t214(float* out, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t213[0]);
}

// lemma: shape 1 1
__global__ void stream_t215(float* out, const float* stream_t194, const float* stream_t208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t194[0] - stream_t208[0]);
}

// lemma: shape 1 1
__global__ void stream_t216(float* out, const float* stream_t215) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t215[0]);
}

// lemma: shape 1 1
__global__ void stream_t217(float* out, const float* stream_t191, const float* stream_t208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t191[0] - stream_t208[0]);
}

// lemma: shape 1 1
__global__ void stream_t218(float* out, const float* stream_t217) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t217[0]);
}

// lemma: shape 1 1
__global__ void stream_t219(float* out, const float* stream_t218) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t218[0];
}

// lemma: shape 1 1
__global__ void stream_t220(float* out, const float* stream_t219, const float* stream_t216) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t219[0] + stream_t216[0]);
}

// lemma: shape 1 1
__global__ void stream_t221(float* out, const float* stream_t220, const float* stream_t214) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t220[0] + stream_t214[0]);
}

// lemma: shape 1 1
__global__ void stream_t222(float* out, const float* stream_t221, const float* stream_t212) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t221[0] + stream_t212[0]);
}

// lemma: shape 1 1
__global__ void stream_t223(float* out, const float* stream_t222, const float* stream_t210) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t222[0] + stream_t210[0]);
}

// lemma: shape 1 1
__global__ void stream_t224(float* out, const float* stream_t210, const float* stream_t223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t210[0] / stream_t223[0]);
}

// lemma: shape 1 3
__global__ void stream_t225(float* out, const float* stream_t224, const float* stream_t187) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t224[0] * stream_t187[i]);
}

// lemma: shape 1 1
__global__ void stream_t226(float* out, const float* stream_t212, const float* stream_t223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t212[0] / stream_t223[0]);
}

// lemma: shape 1 3
__global__ void stream_t227(float* out, const float* stream_t226, const float* stream_t127) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t226[0] * stream_t127[i]);
}

// lemma: shape 1 1
__global__ void stream_t228(float* out, const float* stream_t214, const float* stream_t223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t214[0] / stream_t223[0]);
}

// lemma: shape 1 3
__global__ void stream_t229(float* out, const float* stream_t228, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t228[0] * stream_t77[i]);
}

// lemma: shape 1 1
__global__ void stream_t230(float* out, const float* stream_t216, const float* stream_t223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t216[0] / stream_t223[0]);
}

// lemma: shape 1 3
__global__ void stream_t231(float* out, const float* stream_t230, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t230[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t232(float* out, const float* stream_t218, const float* stream_t223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t218[0] / stream_t223[0]);
}

// lemma: shape 1 3
__global__ void stream_t233(float* out, const float* stream_t232, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t232[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t234(float* out, const float* stream_t233) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t233[i];
}

// lemma: shape 1 3
__global__ void stream_t235(float* out, const float* stream_t234, const float* stream_t231) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t234[i] + stream_t231[i]);
}

// lemma: shape 1 3
__global__ void stream_t236(float* out, const float* stream_t235, const float* stream_t229) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t235[i] + stream_t229[i]);
}

// lemma: shape 1 3
__global__ void stream_t237(float* out, const float* stream_t236, const float* stream_t227) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t236[i] + stream_t227[i]);
}

// lemma: shape 1 3
__global__ void stream_t238(float* out, const float* stream_t237, const float* stream_t225) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t237[i] + stream_t225[i]);
}

// lemma: shape 1 4
__global__ void stream_t239(float* out, const float* layer_out_weight, const float* stream_t238) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t238[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t240(float* out, const float* stream_t180, const float* stream_t239) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t180[i] + stream_t239[i]);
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

// lemma: shape 1 6
__global__ void stream_t247(float* out, const float* layer_up_weight, const float* stream_t246) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t246[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t248(float* out, const float* stream_t247) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t247[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t249(float* out, const float* layer_down_weight, const float* stream_t248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t248[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret4(float* out, const float* stream_t240, const float* stream_t249) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t240[i] + stream_t249[i]);
}

// lemma: shape 1 4
__global__ void stream_t250(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((5 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t251(float* out, const float* stream_t250) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t250[i] * stream_t250[i]);
}

// lemma: shape 1 1
__global__ void stream_t252(float* out, const float* stream_t251) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t251[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t253(float* out, const float* stream_t252) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t252[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t254(float* out, const float* stream_t253) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t253[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t255(float* out, const float* stream_t254) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t254[0]);
}

// lemma: shape 1 4
__global__ void stream_t256(float* out, const float* stream_t250, const float* stream_t255) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t250[i] / stream_t255[0]);
}

// lemma: shape 1 3
__global__ void stream_t257(float* out, const float* layer_v_weight, const float* stream_t256) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t256[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t258(float* out, const float* layer_q_weight, const float* stream_t256) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t256[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t259(float* out, const float* stream_t258, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t258[i] * stream_t8[i]);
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

// lemma: shape 1 3
__global__ void stream_t262(float* out, const float* stream_t258, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t258[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t263(float* out, const float* stream_t262) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t262[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t264(float* out, const float* stream_t263) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t263[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t265(float* out, const float* stream_t264, const float* stream_t261) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t261[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t264[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t266(float* out, const float* stream_t258, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t258[i] * stream_t86[i]);
}

// lemma: shape 1 1
__global__ void stream_t267(float* out, const float* stream_t266) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t266[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t268(float* out, const float* stream_t267) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t267[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t269(float* out, const float* stream_t268, const float* stream_t265) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t265[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t268[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t270(float* out, const float* stream_t258, const float* stream_t140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t258[i] * stream_t140[i]);
}

// lemma: shape 1 1
__global__ void stream_t271(float* out, const float* stream_t270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t270[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t272(float* out, const float* stream_t271) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t271[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t273(float* out, const float* stream_t272, const float* stream_t269) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t269[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t272[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t274(float* out, const float* stream_t258, const float* stream_t204) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t258[i] * stream_t204[i]);
}

// lemma: shape 1 1
__global__ void stream_t275(float* out, const float* stream_t274) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t274[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t276(float* out, const float* stream_t275) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t275[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t277(float* out, const float* stream_t276, const float* stream_t273) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t273[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t276[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t278(float* out, const float* layer_k_weight, const float* stream_t256) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t256[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t279(float* out, const float* stream_t258, const float* stream_t278) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t258[i] * stream_t278[i]);
}

// lemma: shape 1 1
__global__ void stream_t280(float* out, const float* stream_t279) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t279[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t281(float* out, const float* stream_t280) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t280[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t282(float* out, const float* stream_t281, const float* stream_t277) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t277[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t281[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t283(float* out, const float* stream_t281, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t281[0] - stream_t282[0]);
}

// lemma: shape 1 1
__global__ void stream_t284(float* out, const float* stream_t283) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t283[0]);
}

// lemma: shape 1 1
__global__ void stream_t285(float* out, const float* stream_t276, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t276[0] - stream_t282[0]);
}

// lemma: shape 1 1
__global__ void stream_t286(float* out, const float* stream_t285) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t285[0]);
}

// lemma: shape 1 1
__global__ void stream_t287(float* out, const float* stream_t272, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t272[0] - stream_t282[0]);
}

// lemma: shape 1 1
__global__ void stream_t288(float* out, const float* stream_t287) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t287[0]);
}

// lemma: shape 1 1
__global__ void stream_t289(float* out, const float* stream_t268, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t268[0] - stream_t282[0]);
}

// lemma: shape 1 1
__global__ void stream_t290(float* out, const float* stream_t289) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t289[0]);
}

// lemma: shape 1 1
__global__ void stream_t291(float* out, const float* stream_t264, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t264[0] - stream_t282[0]);
}

// lemma: shape 1 1
__global__ void stream_t292(float* out, const float* stream_t291) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t291[0]);
}

// lemma: shape 1 1
__global__ void stream_t293(float* out, const float* stream_t261, const float* stream_t282) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t261[0] - stream_t282[0]);
}

// lemma: shape 1 1
__global__ void stream_t294(float* out, const float* stream_t293) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t293[0]);
}

// lemma: shape 1 1
__global__ void stream_t295(float* out, const float* stream_t294) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t294[0];
}

// lemma: shape 1 1
__global__ void stream_t296(float* out, const float* stream_t295, const float* stream_t292) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t295[0] + stream_t292[0]);
}

// lemma: shape 1 1
__global__ void stream_t297(float* out, const float* stream_t296, const float* stream_t290) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t296[0] + stream_t290[0]);
}

// lemma: shape 1 1
__global__ void stream_t298(float* out, const float* stream_t297, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t297[0] + stream_t288[0]);
}

// lemma: shape 1 1
__global__ void stream_t299(float* out, const float* stream_t298, const float* stream_t286) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t298[0] + stream_t286[0]);
}

// lemma: shape 1 1
__global__ void stream_t300(float* out, const float* stream_t299, const float* stream_t284) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t299[0] + stream_t284[0]);
}

// lemma: shape 1 1
__global__ void stream_t301(float* out, const float* stream_t284, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t284[0] / stream_t300[0]);
}

// lemma: shape 1 3
__global__ void stream_t302(float* out, const float* stream_t301, const float* stream_t257) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t301[0] * stream_t257[i]);
}

// lemma: shape 1 1
__global__ void stream_t303(float* out, const float* stream_t286, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t286[0] / stream_t300[0]);
}

// lemma: shape 1 3
__global__ void stream_t304(float* out, const float* stream_t303, const float* stream_t187) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t303[0] * stream_t187[i]);
}

// lemma: shape 1 1
__global__ void stream_t305(float* out, const float* stream_t288, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t288[0] / stream_t300[0]);
}

// lemma: shape 1 3
__global__ void stream_t306(float* out, const float* stream_t305, const float* stream_t127) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t305[0] * stream_t127[i]);
}

// lemma: shape 1 1
__global__ void stream_t307(float* out, const float* stream_t290, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t290[0] / stream_t300[0]);
}

// lemma: shape 1 3
__global__ void stream_t308(float* out, const float* stream_t307, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t307[0] * stream_t77[i]);
}

// lemma: shape 1 1
__global__ void stream_t309(float* out, const float* stream_t292, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t292[0] / stream_t300[0]);
}

// lemma: shape 1 3
__global__ void stream_t310(float* out, const float* stream_t309, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t309[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t311(float* out, const float* stream_t294, const float* stream_t300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t294[0] / stream_t300[0]);
}

// lemma: shape 1 3
__global__ void stream_t312(float* out, const float* stream_t311, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t311[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t313(float* out, const float* stream_t312) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t312[i];
}

// lemma: shape 1 3
__global__ void stream_t314(float* out, const float* stream_t313, const float* stream_t310) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t313[i] + stream_t310[i]);
}

// lemma: shape 1 3
__global__ void stream_t315(float* out, const float* stream_t314, const float* stream_t308) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t314[i] + stream_t308[i]);
}

// lemma: shape 1 3
__global__ void stream_t316(float* out, const float* stream_t315, const float* stream_t306) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t315[i] + stream_t306[i]);
}

// lemma: shape 1 3
__global__ void stream_t317(float* out, const float* stream_t316, const float* stream_t304) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t316[i] + stream_t304[i]);
}

// lemma: shape 1 3
__global__ void stream_t318(float* out, const float* stream_t317, const float* stream_t302) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t317[i] + stream_t302[i]);
}

// lemma: shape 1 4
__global__ void stream_t319(float* out, const float* layer_out_weight, const float* stream_t318) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t318[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t320(float* out, const float* stream_t250, const float* stream_t319) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t250[i] + stream_t319[i]);
}

// lemma: shape 1 4
__global__ void stream_t321(float* out, const float* stream_t320) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t320[i] * stream_t320[i]);
}

// lemma: shape 1 1
__global__ void stream_t322(float* out, const float* stream_t321) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t321[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t323(float* out, const float* stream_t322) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t322[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t324(float* out, const float* stream_t323) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t323[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t325(float* out, const float* stream_t324) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t324[0]);
}

// lemma: shape 1 4
__global__ void stream_t326(float* out, const float* stream_t320, const float* stream_t325) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t320[i] / stream_t325[0]);
}

// lemma: shape 1 6
__global__ void stream_t327(float* out, const float* layer_up_weight, const float* stream_t326) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t326[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t328(float* out, const float* stream_t327) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t327[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t329(float* out, const float* layer_down_weight, const float* stream_t328) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t328[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret5(float* out, const float* stream_t320, const float* stream_t329) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t320[i] + stream_t329[i]);
}

// lemma: shape 1 4
__global__ void stream_t330(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((6 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t331(float* out, const float* stream_t330) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t330[i] * stream_t330[i]);
}

// lemma: shape 1 1
__global__ void stream_t332(float* out, const float* stream_t331) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t331[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t333(float* out, const float* stream_t332) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t332[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t334(float* out, const float* stream_t333) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t333[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t335(float* out, const float* stream_t334) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t334[0]);
}

// lemma: shape 1 4
__global__ void stream_t336(float* out, const float* stream_t330, const float* stream_t335) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t330[i] / stream_t335[0]);
}

// lemma: shape 1 3
__global__ void stream_t337(float* out, const float* layer_v_weight, const float* stream_t336) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t336[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t338(float* out, const float* layer_q_weight, const float* stream_t336) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t336[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t339(float* out, const float* stream_t338, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t8[i]);
}

// lemma: shape 1 1
__global__ void stream_t340(float* out, const float* stream_t339) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t339[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t341(float* out, const float* stream_t340) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t340[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t342(float* out, const float* stream_t338, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t343(float* out, const float* stream_t342) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t342[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t344(float* out, const float* stream_t343) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t343[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t345(float* out, const float* stream_t344, const float* stream_t341) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t341[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t344[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t346(float* out, const float* stream_t338, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t86[i]);
}

// lemma: shape 1 1
__global__ void stream_t347(float* out, const float* stream_t346) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t346[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t348(float* out, const float* stream_t347) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t347[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t349(float* out, const float* stream_t348, const float* stream_t345) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t345[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t348[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t350(float* out, const float* stream_t338, const float* stream_t140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t140[i]);
}

// lemma: shape 1 1
__global__ void stream_t351(float* out, const float* stream_t350) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t350[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t352(float* out, const float* stream_t351) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t351[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t353(float* out, const float* stream_t352, const float* stream_t349) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t349[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t352[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t354(float* out, const float* stream_t338, const float* stream_t204) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t204[i]);
}

// lemma: shape 1 1
__global__ void stream_t355(float* out, const float* stream_t354) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t354[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t356(float* out, const float* stream_t355) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t355[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t357(float* out, const float* stream_t356, const float* stream_t353) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t353[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t356[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t358(float* out, const float* stream_t338, const float* stream_t278) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t278[i]);
}

// lemma: shape 1 1
__global__ void stream_t359(float* out, const float* stream_t358) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t358[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t360(float* out, const float* stream_t359) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t359[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t361(float* out, const float* stream_t360, const float* stream_t357) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t357[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t360[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t362(float* out, const float* layer_k_weight, const float* stream_t336) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t336[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t363(float* out, const float* stream_t338, const float* stream_t362) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t338[i] * stream_t362[i]);
}

// lemma: shape 1 1
__global__ void stream_t364(float* out, const float* stream_t363) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t363[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t365(float* out, const float* stream_t364) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t364[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t366(float* out, const float* stream_t365, const float* stream_t361) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t361[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t365[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t367(float* out, const float* stream_t365, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t365[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t368(float* out, const float* stream_t367) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t367[0]);
}

// lemma: shape 1 1
__global__ void stream_t369(float* out, const float* stream_t360, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t360[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t370(float* out, const float* stream_t369) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t369[0]);
}

// lemma: shape 1 1
__global__ void stream_t371(float* out, const float* stream_t356, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t356[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t372(float* out, const float* stream_t371) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t371[0]);
}

// lemma: shape 1 1
__global__ void stream_t373(float* out, const float* stream_t352, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t352[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t374(float* out, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t373[0]);
}

// lemma: shape 1 1
__global__ void stream_t375(float* out, const float* stream_t348, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t348[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t376(float* out, const float* stream_t375) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t375[0]);
}

// lemma: shape 1 1
__global__ void stream_t377(float* out, const float* stream_t344, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t344[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t378(float* out, const float* stream_t377) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t377[0]);
}

// lemma: shape 1 1
__global__ void stream_t379(float* out, const float* stream_t341, const float* stream_t366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t341[0] - stream_t366[0]);
}

// lemma: shape 1 1
__global__ void stream_t380(float* out, const float* stream_t379) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t379[0]);
}

// lemma: shape 1 1
__global__ void stream_t381(float* out, const float* stream_t380) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t380[0];
}

// lemma: shape 1 1
__global__ void stream_t382(float* out, const float* stream_t381, const float* stream_t378) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t381[0] + stream_t378[0]);
}

// lemma: shape 1 1
__global__ void stream_t383(float* out, const float* stream_t382, const float* stream_t376) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t382[0] + stream_t376[0]);
}

// lemma: shape 1 1
__global__ void stream_t384(float* out, const float* stream_t383, const float* stream_t374) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t383[0] + stream_t374[0]);
}

// lemma: shape 1 1
__global__ void stream_t385(float* out, const float* stream_t384, const float* stream_t372) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t384[0] + stream_t372[0]);
}

// lemma: shape 1 1
__global__ void stream_t386(float* out, const float* stream_t385, const float* stream_t370) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t385[0] + stream_t370[0]);
}

// lemma: shape 1 1
__global__ void stream_t387(float* out, const float* stream_t386, const float* stream_t368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t386[0] + stream_t368[0]);
}

// lemma: shape 1 1
__global__ void stream_t388(float* out, const float* stream_t368, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t368[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t389(float* out, const float* stream_t388, const float* stream_t337) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t388[0] * stream_t337[i]);
}

// lemma: shape 1 1
__global__ void stream_t390(float* out, const float* stream_t370, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t370[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t391(float* out, const float* stream_t390, const float* stream_t257) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t390[0] * stream_t257[i]);
}

// lemma: shape 1 1
__global__ void stream_t392(float* out, const float* stream_t372, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t372[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t393(float* out, const float* stream_t392, const float* stream_t187) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t392[0] * stream_t187[i]);
}

// lemma: shape 1 1
__global__ void stream_t394(float* out, const float* stream_t374, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t374[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t395(float* out, const float* stream_t394, const float* stream_t127) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t394[0] * stream_t127[i]);
}

// lemma: shape 1 1
__global__ void stream_t396(float* out, const float* stream_t376, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t376[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t397(float* out, const float* stream_t396, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t396[0] * stream_t77[i]);
}

// lemma: shape 1 1
__global__ void stream_t398(float* out, const float* stream_t378, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t378[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t399(float* out, const float* stream_t398, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t398[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t400(float* out, const float* stream_t380, const float* stream_t387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t380[0] / stream_t387[0]);
}

// lemma: shape 1 3
__global__ void stream_t401(float* out, const float* stream_t400, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t400[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t402(float* out, const float* stream_t401) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t401[i];
}

// lemma: shape 1 3
__global__ void stream_t403(float* out, const float* stream_t402, const float* stream_t399) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t402[i] + stream_t399[i]);
}

// lemma: shape 1 3
__global__ void stream_t404(float* out, const float* stream_t403, const float* stream_t397) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t403[i] + stream_t397[i]);
}

// lemma: shape 1 3
__global__ void stream_t405(float* out, const float* stream_t404, const float* stream_t395) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t404[i] + stream_t395[i]);
}

// lemma: shape 1 3
__global__ void stream_t406(float* out, const float* stream_t405, const float* stream_t393) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t405[i] + stream_t393[i]);
}

// lemma: shape 1 3
__global__ void stream_t407(float* out, const float* stream_t406, const float* stream_t391) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t406[i] + stream_t391[i]);
}

// lemma: shape 1 3
__global__ void stream_t408(float* out, const float* stream_t407, const float* stream_t389) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t407[i] + stream_t389[i]);
}

// lemma: shape 1 4
__global__ void stream_t409(float* out, const float* layer_out_weight, const float* stream_t408) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t408[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t410(float* out, const float* stream_t330, const float* stream_t409) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t330[i] + stream_t409[i]);
}

// lemma: shape 1 4
__global__ void stream_t411(float* out, const float* stream_t410) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t410[i] * stream_t410[i]);
}

// lemma: shape 1 1
__global__ void stream_t412(float* out, const float* stream_t411) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t411[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t413(float* out, const float* stream_t412) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t412[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t414(float* out, const float* stream_t413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t413[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t415(float* out, const float* stream_t414) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t414[0]);
}

// lemma: shape 1 4
__global__ void stream_t416(float* out, const float* stream_t410, const float* stream_t415) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t410[i] / stream_t415[0]);
}

// lemma: shape 1 6
__global__ void stream_t417(float* out, const float* layer_up_weight, const float* stream_t416) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t416[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t418(float* out, const float* stream_t417) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t417[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t419(float* out, const float* layer_down_weight, const float* stream_t418) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t418[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret6(float* out, const float* stream_t410, const float* stream_t419) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t410[i] + stream_t419[i]);
}

// lemma: shape 1 4
__global__ void stream_t420(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((7 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t421(float* out, const float* stream_t420) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t420[i] * stream_t420[i]);
}

// lemma: shape 1 1
__global__ void stream_t422(float* out, const float* stream_t421) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t421[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t423(float* out, const float* stream_t422) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t422[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t424(float* out, const float* stream_t423) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t423[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t425(float* out, const float* stream_t424) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t424[0]);
}

// lemma: shape 1 4
__global__ void stream_t426(float* out, const float* stream_t420, const float* stream_t425) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t420[i] / stream_t425[0]);
}

// lemma: shape 1 3
__global__ void stream_t427(float* out, const float* layer_v_weight, const float* stream_t426) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t426[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t428(float* out, const float* layer_q_weight, const float* stream_t426) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t426[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t429(float* out, const float* stream_t428, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t8[i]);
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

// lemma: shape 1 3
__global__ void stream_t432(float* out, const float* stream_t428, const float* stream_t42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t42[i]);
}

// lemma: shape 1 1
__global__ void stream_t433(float* out, const float* stream_t432) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t432[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t434(float* out, const float* stream_t433) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t433[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t435(float* out, const float* stream_t434, const float* stream_t431) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t431[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t434[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t436(float* out, const float* stream_t428, const float* stream_t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t86[i]);
}

// lemma: shape 1 1
__global__ void stream_t437(float* out, const float* stream_t436) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t436[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t438(float* out, const float* stream_t437) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t437[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t439(float* out, const float* stream_t438, const float* stream_t435) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t435[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t438[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t440(float* out, const float* stream_t428, const float* stream_t140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t140[i]);
}

// lemma: shape 1 1
__global__ void stream_t441(float* out, const float* stream_t440) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t440[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t442(float* out, const float* stream_t441) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t441[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t443(float* out, const float* stream_t442, const float* stream_t439) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t439[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t442[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t444(float* out, const float* stream_t428, const float* stream_t204) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t204[i]);
}

// lemma: shape 1 1
__global__ void stream_t445(float* out, const float* stream_t444) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t444[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t446(float* out, const float* stream_t445) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t445[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t447(float* out, const float* stream_t446, const float* stream_t443) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t443[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t446[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t448(float* out, const float* stream_t428, const float* stream_t278) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t278[i]);
}

// lemma: shape 1 1
__global__ void stream_t449(float* out, const float* stream_t448) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t448[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t450(float* out, const float* stream_t449) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t449[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t451(float* out, const float* stream_t450, const float* stream_t447) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t447[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t450[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t452(float* out, const float* stream_t428, const float* stream_t362) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t362[i]);
}

// lemma: shape 1 1
__global__ void stream_t453(float* out, const float* stream_t452) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t452[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t454(float* out, const float* stream_t453) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t453[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t455(float* out, const float* stream_t454, const float* stream_t451) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t451[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t454[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t456(float* out, const float* layer_k_weight, const float* stream_t426) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t426[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t457(float* out, const float* stream_t428, const float* stream_t456) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t428[i] * stream_t456[i]);
}

// lemma: shape 1 1
__global__ void stream_t458(float* out, const float* stream_t457) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t457[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t459(float* out, const float* stream_t458) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t458[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t460(float* out, const float* stream_t459, const float* stream_t455) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t455[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t459[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t461(float* out, const float* stream_t459, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t459[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t462(float* out, const float* stream_t461) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t461[0]);
}

// lemma: shape 1 1
__global__ void stream_t463(float* out, const float* stream_t454, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t454[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t464(float* out, const float* stream_t463) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t463[0]);
}

// lemma: shape 1 1
__global__ void stream_t465(float* out, const float* stream_t450, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t450[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t466(float* out, const float* stream_t465) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t465[0]);
}

// lemma: shape 1 1
__global__ void stream_t467(float* out, const float* stream_t446, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t446[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t468(float* out, const float* stream_t467) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t467[0]);
}

// lemma: shape 1 1
__global__ void stream_t469(float* out, const float* stream_t442, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t442[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t470(float* out, const float* stream_t469) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t469[0]);
}

// lemma: shape 1 1
__global__ void stream_t471(float* out, const float* stream_t438, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t438[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t472(float* out, const float* stream_t471) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t471[0]);
}

// lemma: shape 1 1
__global__ void stream_t473(float* out, const float* stream_t434, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t434[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t474(float* out, const float* stream_t473) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t473[0]);
}

// lemma: shape 1 1
__global__ void stream_t475(float* out, const float* stream_t431, const float* stream_t460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t431[0] - stream_t460[0]);
}

// lemma: shape 1 1
__global__ void stream_t476(float* out, const float* stream_t475) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t475[0]);
}

// lemma: shape 1 1
__global__ void stream_t477(float* out, const float* stream_t476) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t476[0];
}

// lemma: shape 1 1
__global__ void stream_t478(float* out, const float* stream_t477, const float* stream_t474) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t477[0] + stream_t474[0]);
}

// lemma: shape 1 1
__global__ void stream_t479(float* out, const float* stream_t478, const float* stream_t472) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t478[0] + stream_t472[0]);
}

// lemma: shape 1 1
__global__ void stream_t480(float* out, const float* stream_t479, const float* stream_t470) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t479[0] + stream_t470[0]);
}

// lemma: shape 1 1
__global__ void stream_t481(float* out, const float* stream_t480, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t480[0] + stream_t468[0]);
}

// lemma: shape 1 1
__global__ void stream_t482(float* out, const float* stream_t481, const float* stream_t466) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t481[0] + stream_t466[0]);
}

// lemma: shape 1 1
__global__ void stream_t483(float* out, const float* stream_t482, const float* stream_t464) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t482[0] + stream_t464[0]);
}

// lemma: shape 1 1
__global__ void stream_t484(float* out, const float* stream_t483, const float* stream_t462) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t483[0] + stream_t462[0]);
}

// lemma: shape 1 1
__global__ void stream_t485(float* out, const float* stream_t462, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t462[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t486(float* out, const float* stream_t485, const float* stream_t427) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t485[0] * stream_t427[i]);
}

// lemma: shape 1 1
__global__ void stream_t487(float* out, const float* stream_t464, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t464[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t488(float* out, const float* stream_t487, const float* stream_t337) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t487[0] * stream_t337[i]);
}

// lemma: shape 1 1
__global__ void stream_t489(float* out, const float* stream_t466, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t466[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t490(float* out, const float* stream_t489, const float* stream_t257) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t489[0] * stream_t257[i]);
}

// lemma: shape 1 1
__global__ void stream_t491(float* out, const float* stream_t468, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t468[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t492(float* out, const float* stream_t491, const float* stream_t187) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t491[0] * stream_t187[i]);
}

// lemma: shape 1 1
__global__ void stream_t493(float* out, const float* stream_t470, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t470[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t494(float* out, const float* stream_t493, const float* stream_t127) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t493[0] * stream_t127[i]);
}

// lemma: shape 1 1
__global__ void stream_t495(float* out, const float* stream_t472, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t472[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t496(float* out, const float* stream_t495, const float* stream_t77) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t495[0] * stream_t77[i]);
}

// lemma: shape 1 1
__global__ void stream_t497(float* out, const float* stream_t474, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t474[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t498(float* out, const float* stream_t497, const float* stream_t37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t497[0] * stream_t37[i]);
}

// lemma: shape 1 1
__global__ void stream_t499(float* out, const float* stream_t476, const float* stream_t484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t476[0] / stream_t484[0]);
}

// lemma: shape 1 3
__global__ void stream_t500(float* out, const float* stream_t499, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t499[0] * stream_t7[i]);
}

// lemma: shape 1 3
__global__ void stream_t501(float* out, const float* stream_t500) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t500[i];
}

// lemma: shape 1 3
__global__ void stream_t502(float* out, const float* stream_t501, const float* stream_t498) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t501[i] + stream_t498[i]);
}

// lemma: shape 1 3
__global__ void stream_t503(float* out, const float* stream_t502, const float* stream_t496) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t502[i] + stream_t496[i]);
}

// lemma: shape 1 3
__global__ void stream_t504(float* out, const float* stream_t503, const float* stream_t494) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t503[i] + stream_t494[i]);
}

// lemma: shape 1 3
__global__ void stream_t505(float* out, const float* stream_t504, const float* stream_t492) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t504[i] + stream_t492[i]);
}

// lemma: shape 1 3
__global__ void stream_t506(float* out, const float* stream_t505, const float* stream_t490) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t505[i] + stream_t490[i]);
}

// lemma: shape 1 3
__global__ void stream_t507(float* out, const float* stream_t506, const float* stream_t488) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t506[i] + stream_t488[i]);
}

// lemma: shape 1 3
__global__ void stream_t508(float* out, const float* stream_t507, const float* stream_t486) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t507[i] + stream_t486[i]);
}

// lemma: shape 1 4
__global__ void stream_t509(float* out, const float* layer_out_weight, const float* stream_t508) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t508[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t510(float* out, const float* stream_t420, const float* stream_t509) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t420[i] + stream_t509[i]);
}

// lemma: shape 1 4
__global__ void stream_t511(float* out, const float* stream_t510) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t510[i] * stream_t510[i]);
}

// lemma: shape 1 1
__global__ void stream_t512(float* out, const float* stream_t511) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t511[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t513(float* out, const float* stream_t512) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t512[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t514(float* out, const float* stream_t513) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t513[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t515(float* out, const float* stream_t514) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t514[0]);
}

// lemma: shape 1 4
__global__ void stream_t516(float* out, const float* stream_t510, const float* stream_t515) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t510[i] / stream_t515[0]);
}

// lemma: shape 1 6
__global__ void stream_t517(float* out, const float* layer_up_weight, const float* stream_t516) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t516[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t518(float* out, const float* stream_t517) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t517[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t519(float* out, const float* layer_down_weight, const float* stream_t518) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t518[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret7(float* out, const float* stream_t510, const float* stream_t519) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t510[i] + stream_t519[i]);
}
