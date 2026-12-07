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
__global__ void ret32(float* out, const float* layer_v_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret16(float* out, const float* layer_k_weight, const float* stream_t6) {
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
__global__ void stream_t8(float* out, const float* stream_t7, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t7[i] * ret16[i]);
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
__global__ void stream_t15(float* out, const float* stream_t14, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t14[0] * ret32[i]);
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
__global__ void ret33(float* out, const float* layer_v_weight, const float* stream_t34) {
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
__global__ void stream_t36(float* out, const float* stream_t35, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t35[i] * ret16[i]);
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
__global__ void ret17(float* out, const float* layer_k_weight, const float* stream_t34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t34[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t39(float* out, const float* stream_t35, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t35[i] * ret17[i]);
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
__global__ void stream_t50(float* out, const float* stream_t49, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t49[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t51(float* out, const float* stream_t46, const float* stream_t48) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t46[0] / stream_t48[0]);
}

// lemma: shape 1 3
__global__ void stream_t52(float* out, const float* stream_t51, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t51[0] * ret32[i]);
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
__global__ void ret34(float* out, const float* layer_v_weight, const float* stream_t72) {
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
__global__ void stream_t74(float* out, const float* stream_t73, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t73[i] * ret16[i]);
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
__global__ void stream_t77(float* out, const float* stream_t73, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t73[i] * ret17[i]);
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
__global__ void ret18(float* out, const float* layer_k_weight, const float* stream_t72) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t72[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t81(float* out, const float* stream_t73, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t73[i] * ret18[i]);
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
__global__ void stream_t95(float* out, const float* stream_t94, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t94[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t96(float* out, const float* stream_t88, const float* stream_t93) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t88[0] / stream_t93[0]);
}

// lemma: shape 1 3
__global__ void stream_t97(float* out, const float* stream_t96, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t96[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t98(float* out, const float* stream_t90, const float* stream_t93) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t90[0] / stream_t93[0]);
}

// lemma: shape 1 3
__global__ void stream_t99(float* out, const float* stream_t98, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t98[0] * ret32[i]);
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
__global__ void ret35(float* out, const float* layer_v_weight, const float* stream_t120) {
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
__global__ void stream_t122(float* out, const float* stream_t121, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret16[i]);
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
__global__ void stream_t125(float* out, const float* stream_t121, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret17[i]);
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
__global__ void stream_t129(float* out, const float* stream_t121, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret18[i]);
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
__global__ void ret19(float* out, const float* layer_k_weight, const float* stream_t120) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t120[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t133(float* out, const float* stream_t121, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t121[i] * ret19[i]);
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
__global__ void stream_t150(float* out, const float* stream_t149, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t149[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t151(float* out, const float* stream_t140, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t140[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t152(float* out, const float* stream_t151, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t151[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t153(float* out, const float* stream_t142, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t142[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t154(float* out, const float* stream_t153, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t153[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t155(float* out, const float* stream_t144, const float* stream_t148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t144[0] / stream_t148[0]);
}

// lemma: shape 1 3
__global__ void stream_t156(float* out, const float* stream_t155, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t155[0] * ret32[i]);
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
__global__ void ret36(float* out, const float* layer_v_weight, const float* stream_t178) {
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
__global__ void stream_t180(float* out, const float* stream_t179, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret16[i]);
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
__global__ void stream_t183(float* out, const float* stream_t179, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret17[i]);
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
__global__ void stream_t187(float* out, const float* stream_t179, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret18[i]);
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
__global__ void stream_t191(float* out, const float* stream_t179, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret19[i]);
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
__global__ void ret20(float* out, const float* layer_k_weight, const float* stream_t178) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t178[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t195(float* out, const float* stream_t179, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t179[i] * ret20[i]);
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
__global__ void stream_t215(float* out, const float* stream_t214, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t214[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t216(float* out, const float* stream_t202, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t202[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t217(float* out, const float* stream_t216, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t216[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t218(float* out, const float* stream_t204, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t204[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t219(float* out, const float* stream_t218, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t218[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t220(float* out, const float* stream_t206, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t206[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t221(float* out, const float* stream_t220, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t220[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t222(float* out, const float* stream_t208, const float* stream_t213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t208[0] / stream_t213[0]);
}

// lemma: shape 1 3
__global__ void stream_t223(float* out, const float* stream_t222, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t222[0] * ret32[i]);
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
__global__ void ret37(float* out, const float* layer_v_weight, const float* stream_t246) {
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
__global__ void stream_t248(float* out, const float* stream_t247, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret16[i]);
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
__global__ void stream_t251(float* out, const float* stream_t247, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret17[i]);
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
__global__ void stream_t255(float* out, const float* stream_t247, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret18[i]);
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
__global__ void stream_t259(float* out, const float* stream_t247, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret19[i]);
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
__global__ void stream_t263(float* out, const float* stream_t247, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret20[i]);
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
__global__ void ret21(float* out, const float* layer_k_weight, const float* stream_t246) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t246[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t267(float* out, const float* stream_t247, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t247[i] * ret21[i]);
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
__global__ void stream_t290(float* out, const float* stream_t289, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t289[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t291(float* out, const float* stream_t274, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t274[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t292(float* out, const float* stream_t291, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t291[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t293(float* out, const float* stream_t276, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t276[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t294(float* out, const float* stream_t293, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t293[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t295(float* out, const float* stream_t278, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t278[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t296(float* out, const float* stream_t295, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t295[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t297(float* out, const float* stream_t280, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t280[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t298(float* out, const float* stream_t297, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t297[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t299(float* out, const float* stream_t282, const float* stream_t288) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t282[0] / stream_t288[0]);
}

// lemma: shape 1 3
__global__ void stream_t300(float* out, const float* stream_t299, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t299[0] * ret32[i]);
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
__global__ void ret38(float* out, const float* layer_v_weight, const float* stream_t324) {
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
__global__ void stream_t326(float* out, const float* stream_t325, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret16[i]);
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
__global__ void stream_t329(float* out, const float* stream_t325, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret17[i]);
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
__global__ void stream_t333(float* out, const float* stream_t325, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret18[i]);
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
__global__ void stream_t337(float* out, const float* stream_t325, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret19[i]);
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
__global__ void stream_t341(float* out, const float* stream_t325, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret20[i]);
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
__global__ void stream_t345(float* out, const float* stream_t325, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret21[i]);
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
__global__ void ret22(float* out, const float* layer_k_weight, const float* stream_t324) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t324[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t349(float* out, const float* stream_t325, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t325[i] * ret22[i]);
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
__global__ void stream_t375(float* out, const float* stream_t374, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t374[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t376(float* out, const float* stream_t356, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t356[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t377(float* out, const float* stream_t376, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t376[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t378(float* out, const float* stream_t358, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t358[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t379(float* out, const float* stream_t378, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t378[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t380(float* out, const float* stream_t360, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t360[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t381(float* out, const float* stream_t380, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t380[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t382(float* out, const float* stream_t362, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t362[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t383(float* out, const float* stream_t382, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t382[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t384(float* out, const float* stream_t364, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t364[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t385(float* out, const float* stream_t384, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t384[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t386(float* out, const float* stream_t366, const float* stream_t373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t366[0] / stream_t373[0]);
}

// lemma: shape 1 3
__global__ void stream_t387(float* out, const float* stream_t386, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t386[0] * ret32[i]);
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
__global__ void ret39(float* out, const float* layer_v_weight, const float* stream_t412) {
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
__global__ void stream_t414(float* out, const float* stream_t413, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret16[i]);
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
__global__ void stream_t417(float* out, const float* stream_t413, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret17[i]);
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
__global__ void stream_t421(float* out, const float* stream_t413, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret18[i]);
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
__global__ void stream_t425(float* out, const float* stream_t413, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret19[i]);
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
__global__ void stream_t429(float* out, const float* stream_t413, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret20[i]);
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
__global__ void stream_t433(float* out, const float* stream_t413, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret21[i]);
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
__global__ void stream_t437(float* out, const float* stream_t413, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret22[i]);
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
__global__ void ret23(float* out, const float* layer_k_weight, const float* stream_t412) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t412[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t441(float* out, const float* stream_t413, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t413[i] * ret23[i]);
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
__global__ void stream_t470(float* out, const float* stream_t469, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t469[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t471(float* out, const float* stream_t448, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t448[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t472(float* out, const float* stream_t471, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t471[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t473(float* out, const float* stream_t450, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t450[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t474(float* out, const float* stream_t473, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t473[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t475(float* out, const float* stream_t452, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t452[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t476(float* out, const float* stream_t475, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t475[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t477(float* out, const float* stream_t454, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t454[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t478(float* out, const float* stream_t477, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t477[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t479(float* out, const float* stream_t456, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t456[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t480(float* out, const float* stream_t479, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t479[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t481(float* out, const float* stream_t458, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t458[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t482(float* out, const float* stream_t481, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t481[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t483(float* out, const float* stream_t460, const float* stream_t468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t460[0] / stream_t468[0]);
}

// lemma: shape 1 3
__global__ void stream_t484(float* out, const float* stream_t483, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t483[0] * ret32[i]);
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

// lemma: shape 1 4
__global__ void stream_t504(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((8 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t505(float* out, const float* stream_t504) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t504[i] * stream_t504[i]);
}

// lemma: shape 1 1
__global__ void stream_t506(float* out, const float* stream_t505) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t505[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t507(float* out, const float* stream_t506) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t506[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t508(float* out, const float* stream_t507) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t507[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t509(float* out, const float* stream_t508) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t508[0]);
}

// lemma: shape 1 4
__global__ void stream_t510(float* out, const float* stream_t504, const float* stream_t509) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t504[i] / stream_t509[0]);
}

// lemma: shape 1 3
__global__ void ret40(float* out, const float* layer_v_weight, const float* stream_t510) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t510[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t511(float* out, const float* layer_q_weight, const float* stream_t510) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t510[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t512(float* out, const float* stream_t511, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t513(float* out, const float* stream_t512) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t512[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t514(float* out, const float* stream_t513) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t513[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t515(float* out, const float* stream_t511, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t516(float* out, const float* stream_t515) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t515[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t517(float* out, const float* stream_t516) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t516[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t518(float* out, const float* stream_t517, const float* stream_t514) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t514[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t517[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t519(float* out, const float* stream_t511, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t520(float* out, const float* stream_t519) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t519[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t521(float* out, const float* stream_t520) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t520[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t522(float* out, const float* stream_t521, const float* stream_t518) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t518[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t521[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t523(float* out, const float* stream_t511, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t524(float* out, const float* stream_t523) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t523[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t525(float* out, const float* stream_t524) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t524[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t526(float* out, const float* stream_t525, const float* stream_t522) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t522[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t525[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t527(float* out, const float* stream_t511, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t528(float* out, const float* stream_t527) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t527[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t529(float* out, const float* stream_t528) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t528[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t530(float* out, const float* stream_t529, const float* stream_t526) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t526[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t529[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t531(float* out, const float* stream_t511, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t532(float* out, const float* stream_t531) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t531[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t533(float* out, const float* stream_t532) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t532[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t534(float* out, const float* stream_t533, const float* stream_t530) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t530[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t533[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t535(float* out, const float* stream_t511, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t536(float* out, const float* stream_t535) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t535[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t537(float* out, const float* stream_t536) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t536[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t538(float* out, const float* stream_t537, const float* stream_t534) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t534[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t537[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t539(float* out, const float* stream_t511, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t540(float* out, const float* stream_t539) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t539[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t541(float* out, const float* stream_t540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t540[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t542(float* out, const float* stream_t541, const float* stream_t538) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t538[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t541[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret24(float* out, const float* layer_k_weight, const float* stream_t510) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t510[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t543(float* out, const float* stream_t511, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t511[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t544(float* out, const float* stream_t543) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t543[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t545(float* out, const float* stream_t544) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t544[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t546(float* out, const float* stream_t545, const float* stream_t542) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t542[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t545[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t547(float* out, const float* stream_t545, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t545[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t548(float* out, const float* stream_t547) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t547[0]);
}

// lemma: shape 1 1
__global__ void stream_t549(float* out, const float* stream_t541, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t541[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t550(float* out, const float* stream_t549) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t549[0]);
}

// lemma: shape 1 1
__global__ void stream_t551(float* out, const float* stream_t537, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t537[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t552(float* out, const float* stream_t551) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t551[0]);
}

// lemma: shape 1 1
__global__ void stream_t553(float* out, const float* stream_t533, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t533[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t554(float* out, const float* stream_t553) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t553[0]);
}

// lemma: shape 1 1
__global__ void stream_t555(float* out, const float* stream_t529, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t529[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t556(float* out, const float* stream_t555) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t555[0]);
}

// lemma: shape 1 1
__global__ void stream_t557(float* out, const float* stream_t525, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t525[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t558(float* out, const float* stream_t557) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t557[0]);
}

// lemma: shape 1 1
__global__ void stream_t559(float* out, const float* stream_t521, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t521[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t560(float* out, const float* stream_t559) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t559[0]);
}

// lemma: shape 1 1
__global__ void stream_t561(float* out, const float* stream_t517, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t517[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t562(float* out, const float* stream_t561) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t561[0]);
}

// lemma: shape 1 1
__global__ void stream_t563(float* out, const float* stream_t514, const float* stream_t546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t514[0] - stream_t546[0]);
}

// lemma: shape 1 1
__global__ void stream_t564(float* out, const float* stream_t563) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t563[0]);
}

// lemma: shape 1 1
__global__ void stream_t565(float* out, const float* stream_t564) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t564[0];
}

// lemma: shape 1 1
__global__ void stream_t566(float* out, const float* stream_t565, const float* stream_t562) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t565[0] + stream_t562[0]);
}

// lemma: shape 1 1
__global__ void stream_t567(float* out, const float* stream_t566, const float* stream_t560) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t566[0] + stream_t560[0]);
}

// lemma: shape 1 1
__global__ void stream_t568(float* out, const float* stream_t567, const float* stream_t558) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t567[0] + stream_t558[0]);
}

// lemma: shape 1 1
__global__ void stream_t569(float* out, const float* stream_t568, const float* stream_t556) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t568[0] + stream_t556[0]);
}

// lemma: shape 1 1
__global__ void stream_t570(float* out, const float* stream_t569, const float* stream_t554) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t569[0] + stream_t554[0]);
}

// lemma: shape 1 1
__global__ void stream_t571(float* out, const float* stream_t570, const float* stream_t552) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t570[0] + stream_t552[0]);
}

// lemma: shape 1 1
__global__ void stream_t572(float* out, const float* stream_t571, const float* stream_t550) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t571[0] + stream_t550[0]);
}

// lemma: shape 1 1
__global__ void stream_t573(float* out, const float* stream_t572, const float* stream_t548) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t572[0] + stream_t548[0]);
}

// lemma: shape 1 1
__global__ void stream_t574(float* out, const float* stream_t548, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t548[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t575(float* out, const float* stream_t574, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t574[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t576(float* out, const float* stream_t550, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t550[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t577(float* out, const float* stream_t576, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t576[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t578(float* out, const float* stream_t552, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t552[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t579(float* out, const float* stream_t578, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t578[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t580(float* out, const float* stream_t554, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t554[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t581(float* out, const float* stream_t580, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t580[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t582(float* out, const float* stream_t556, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t556[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t583(float* out, const float* stream_t582, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t582[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t584(float* out, const float* stream_t558, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t558[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t585(float* out, const float* stream_t584, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t584[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t586(float* out, const float* stream_t560, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t560[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t587(float* out, const float* stream_t586, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t586[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t588(float* out, const float* stream_t562, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t562[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t589(float* out, const float* stream_t588, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t588[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t590(float* out, const float* stream_t564, const float* stream_t573) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t564[0] / stream_t573[0]);
}

// lemma: shape 1 3
__global__ void stream_t591(float* out, const float* stream_t590, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t590[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t592(float* out, const float* stream_t591) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t591[i];
}

// lemma: shape 1 3
__global__ void stream_t593(float* out, const float* stream_t592, const float* stream_t589) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t592[i] + stream_t589[i]);
}

// lemma: shape 1 3
__global__ void stream_t594(float* out, const float* stream_t593, const float* stream_t587) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t593[i] + stream_t587[i]);
}

// lemma: shape 1 3
__global__ void stream_t595(float* out, const float* stream_t594, const float* stream_t585) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t594[i] + stream_t585[i]);
}

// lemma: shape 1 3
__global__ void stream_t596(float* out, const float* stream_t595, const float* stream_t583) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t595[i] + stream_t583[i]);
}

// lemma: shape 1 3
__global__ void stream_t597(float* out, const float* stream_t596, const float* stream_t581) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t596[i] + stream_t581[i]);
}

// lemma: shape 1 3
__global__ void stream_t598(float* out, const float* stream_t597, const float* stream_t579) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t597[i] + stream_t579[i]);
}

// lemma: shape 1 3
__global__ void stream_t599(float* out, const float* stream_t598, const float* stream_t577) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t598[i] + stream_t577[i]);
}

// lemma: shape 1 3
__global__ void stream_t600(float* out, const float* stream_t599, const float* stream_t575) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t599[i] + stream_t575[i]);
}

// lemma: shape 1 4
__global__ void stream_t601(float* out, const float* layer_out_weight, const float* stream_t600) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t600[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t602(float* out, const float* stream_t504, const float* stream_t601) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t504[i] + stream_t601[i]);
}

// lemma: shape 1 4
__global__ void stream_t603(float* out, const float* stream_t602) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t602[i] * stream_t602[i]);
}

// lemma: shape 1 1
__global__ void stream_t604(float* out, const float* stream_t603) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t603[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t605(float* out, const float* stream_t604) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t604[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t606(float* out, const float* stream_t605) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t605[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t607(float* out, const float* stream_t606) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t606[0]);
}

// lemma: shape 1 4
__global__ void stream_t608(float* out, const float* stream_t602, const float* stream_t607) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t602[i] / stream_t607[0]);
}

// lemma: shape 1 6
__global__ void stream_t609(float* out, const float* layer_up_weight, const float* stream_t608) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t608[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t610(float* out, const float* stream_t609) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t609[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t611(float* out, const float* layer_down_weight, const float* stream_t610) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t610[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret8(float* out, const float* stream_t602, const float* stream_t611) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t602[i] + stream_t611[i]);
}

// lemma: shape 1 4
__global__ void stream_t612(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((9 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t613(float* out, const float* stream_t612) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t612[i] * stream_t612[i]);
}

// lemma: shape 1 1
__global__ void stream_t614(float* out, const float* stream_t613) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t613[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t615(float* out, const float* stream_t614) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t614[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t616(float* out, const float* stream_t615) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t615[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t617(float* out, const float* stream_t616) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t616[0]);
}

// lemma: shape 1 4
__global__ void stream_t618(float* out, const float* stream_t612, const float* stream_t617) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t612[i] / stream_t617[0]);
}

// lemma: shape 1 3
__global__ void ret41(float* out, const float* layer_v_weight, const float* stream_t618) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t618[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t619(float* out, const float* layer_q_weight, const float* stream_t618) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t618[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t620(float* out, const float* stream_t619, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t621(float* out, const float* stream_t620) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t620[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t622(float* out, const float* stream_t621) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t621[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t623(float* out, const float* stream_t619, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t624(float* out, const float* stream_t623) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t623[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t625(float* out, const float* stream_t624) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t624[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t626(float* out, const float* stream_t625, const float* stream_t622) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t622[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t625[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t627(float* out, const float* stream_t619, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t628(float* out, const float* stream_t627) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t627[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t629(float* out, const float* stream_t628) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t628[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t630(float* out, const float* stream_t629, const float* stream_t626) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t626[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t629[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t631(float* out, const float* stream_t619, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t632(float* out, const float* stream_t631) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t631[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t633(float* out, const float* stream_t632) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t632[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t634(float* out, const float* stream_t633, const float* stream_t630) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t630[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t633[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t635(float* out, const float* stream_t619, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t636(float* out, const float* stream_t635) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t635[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t637(float* out, const float* stream_t636) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t636[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t638(float* out, const float* stream_t637, const float* stream_t634) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t634[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t637[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t639(float* out, const float* stream_t619, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t640(float* out, const float* stream_t639) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t639[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t641(float* out, const float* stream_t640) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t640[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t642(float* out, const float* stream_t641, const float* stream_t638) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t638[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t641[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t643(float* out, const float* stream_t619, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t644(float* out, const float* stream_t643) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t643[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t645(float* out, const float* stream_t644) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t644[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t646(float* out, const float* stream_t645, const float* stream_t642) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t642[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t645[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t647(float* out, const float* stream_t619, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t648(float* out, const float* stream_t647) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t647[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t649(float* out, const float* stream_t648) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t648[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t650(float* out, const float* stream_t649, const float* stream_t646) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t646[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t649[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t651(float* out, const float* stream_t619, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t652(float* out, const float* stream_t651) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t651[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t653(float* out, const float* stream_t652) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t652[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t654(float* out, const float* stream_t653, const float* stream_t650) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t650[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t653[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret25(float* out, const float* layer_k_weight, const float* stream_t618) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t618[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t655(float* out, const float* stream_t619, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t619[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t656(float* out, const float* stream_t655) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t655[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t657(float* out, const float* stream_t656) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t656[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t658(float* out, const float* stream_t657, const float* stream_t654) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t654[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t657[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t659(float* out, const float* stream_t657, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t657[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t660(float* out, const float* stream_t659) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t659[0]);
}

// lemma: shape 1 1
__global__ void stream_t661(float* out, const float* stream_t653, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t653[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t662(float* out, const float* stream_t661) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t661[0]);
}

// lemma: shape 1 1
__global__ void stream_t663(float* out, const float* stream_t649, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t649[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t664(float* out, const float* stream_t663) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t663[0]);
}

// lemma: shape 1 1
__global__ void stream_t665(float* out, const float* stream_t645, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t645[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t666(float* out, const float* stream_t665) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t665[0]);
}

// lemma: shape 1 1
__global__ void stream_t667(float* out, const float* stream_t641, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t641[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t668(float* out, const float* stream_t667) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t667[0]);
}

// lemma: shape 1 1
__global__ void stream_t669(float* out, const float* stream_t637, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t637[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t670(float* out, const float* stream_t669) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t669[0]);
}

// lemma: shape 1 1
__global__ void stream_t671(float* out, const float* stream_t633, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t633[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t672(float* out, const float* stream_t671) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t671[0]);
}

// lemma: shape 1 1
__global__ void stream_t673(float* out, const float* stream_t629, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t629[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t674(float* out, const float* stream_t673) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t673[0]);
}

// lemma: shape 1 1
__global__ void stream_t675(float* out, const float* stream_t625, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t625[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t676(float* out, const float* stream_t675) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t675[0]);
}

// lemma: shape 1 1
__global__ void stream_t677(float* out, const float* stream_t622, const float* stream_t658) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t622[0] - stream_t658[0]);
}

// lemma: shape 1 1
__global__ void stream_t678(float* out, const float* stream_t677) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t677[0]);
}

// lemma: shape 1 1
__global__ void stream_t679(float* out, const float* stream_t678) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t678[0];
}

// lemma: shape 1 1
__global__ void stream_t680(float* out, const float* stream_t679, const float* stream_t676) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t679[0] + stream_t676[0]);
}

// lemma: shape 1 1
__global__ void stream_t681(float* out, const float* stream_t680, const float* stream_t674) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t680[0] + stream_t674[0]);
}

// lemma: shape 1 1
__global__ void stream_t682(float* out, const float* stream_t681, const float* stream_t672) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t681[0] + stream_t672[0]);
}

// lemma: shape 1 1
__global__ void stream_t683(float* out, const float* stream_t682, const float* stream_t670) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t682[0] + stream_t670[0]);
}

// lemma: shape 1 1
__global__ void stream_t684(float* out, const float* stream_t683, const float* stream_t668) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t683[0] + stream_t668[0]);
}

// lemma: shape 1 1
__global__ void stream_t685(float* out, const float* stream_t684, const float* stream_t666) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t684[0] + stream_t666[0]);
}

// lemma: shape 1 1
__global__ void stream_t686(float* out, const float* stream_t685, const float* stream_t664) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t685[0] + stream_t664[0]);
}

// lemma: shape 1 1
__global__ void stream_t687(float* out, const float* stream_t686, const float* stream_t662) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t686[0] + stream_t662[0]);
}

// lemma: shape 1 1
__global__ void stream_t688(float* out, const float* stream_t687, const float* stream_t660) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t687[0] + stream_t660[0]);
}

// lemma: shape 1 1
__global__ void stream_t689(float* out, const float* stream_t660, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t660[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t690(float* out, const float* stream_t689, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t689[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t691(float* out, const float* stream_t662, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t662[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t692(float* out, const float* stream_t691, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t691[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t693(float* out, const float* stream_t664, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t664[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t694(float* out, const float* stream_t693, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t693[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t695(float* out, const float* stream_t666, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t666[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t696(float* out, const float* stream_t695, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t695[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t697(float* out, const float* stream_t668, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t668[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t698(float* out, const float* stream_t697, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t697[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t699(float* out, const float* stream_t670, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t670[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t700(float* out, const float* stream_t699, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t699[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t701(float* out, const float* stream_t672, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t672[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t702(float* out, const float* stream_t701, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t701[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t703(float* out, const float* stream_t674, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t674[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t704(float* out, const float* stream_t703, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t703[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t705(float* out, const float* stream_t676, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t676[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t706(float* out, const float* stream_t705, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t705[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t707(float* out, const float* stream_t678, const float* stream_t688) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t678[0] / stream_t688[0]);
}

// lemma: shape 1 3
__global__ void stream_t708(float* out, const float* stream_t707, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t707[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t709(float* out, const float* stream_t708) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t708[i];
}

// lemma: shape 1 3
__global__ void stream_t710(float* out, const float* stream_t709, const float* stream_t706) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t709[i] + stream_t706[i]);
}

// lemma: shape 1 3
__global__ void stream_t711(float* out, const float* stream_t710, const float* stream_t704) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t710[i] + stream_t704[i]);
}

// lemma: shape 1 3
__global__ void stream_t712(float* out, const float* stream_t711, const float* stream_t702) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t711[i] + stream_t702[i]);
}

// lemma: shape 1 3
__global__ void stream_t713(float* out, const float* stream_t712, const float* stream_t700) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t712[i] + stream_t700[i]);
}

// lemma: shape 1 3
__global__ void stream_t714(float* out, const float* stream_t713, const float* stream_t698) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t713[i] + stream_t698[i]);
}

// lemma: shape 1 3
__global__ void stream_t715(float* out, const float* stream_t714, const float* stream_t696) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t714[i] + stream_t696[i]);
}

// lemma: shape 1 3
__global__ void stream_t716(float* out, const float* stream_t715, const float* stream_t694) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t715[i] + stream_t694[i]);
}

// lemma: shape 1 3
__global__ void stream_t717(float* out, const float* stream_t716, const float* stream_t692) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t716[i] + stream_t692[i]);
}

// lemma: shape 1 3
__global__ void stream_t718(float* out, const float* stream_t717, const float* stream_t690) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t717[i] + stream_t690[i]);
}

// lemma: shape 1 4
__global__ void stream_t719(float* out, const float* layer_out_weight, const float* stream_t718) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t718[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t720(float* out, const float* stream_t612, const float* stream_t719) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t612[i] + stream_t719[i]);
}

// lemma: shape 1 4
__global__ void stream_t721(float* out, const float* stream_t720) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t720[i] * stream_t720[i]);
}

// lemma: shape 1 1
__global__ void stream_t722(float* out, const float* stream_t721) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t721[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t723(float* out, const float* stream_t722) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t722[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t724(float* out, const float* stream_t723) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t723[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t725(float* out, const float* stream_t724) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t724[0]);
}

// lemma: shape 1 4
__global__ void stream_t726(float* out, const float* stream_t720, const float* stream_t725) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t720[i] / stream_t725[0]);
}

// lemma: shape 1 6
__global__ void stream_t727(float* out, const float* layer_up_weight, const float* stream_t726) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t726[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t728(float* out, const float* stream_t727) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t727[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t729(float* out, const float* layer_down_weight, const float* stream_t728) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t728[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret9(float* out, const float* stream_t720, const float* stream_t729) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t720[i] + stream_t729[i]);
}

// lemma: shape 1 4
__global__ void stream_t730(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((10 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t731(float* out, const float* stream_t730) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t730[i] * stream_t730[i]);
}

// lemma: shape 1 1
__global__ void stream_t732(float* out, const float* stream_t731) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t731[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t733(float* out, const float* stream_t732) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t732[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t734(float* out, const float* stream_t733) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t733[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t735(float* out, const float* stream_t734) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t734[0]);
}

// lemma: shape 1 4
__global__ void stream_t736(float* out, const float* stream_t730, const float* stream_t735) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t730[i] / stream_t735[0]);
}

// lemma: shape 1 3
__global__ void ret42(float* out, const float* layer_v_weight, const float* stream_t736) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t736[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t737(float* out, const float* layer_q_weight, const float* stream_t736) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t736[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t738(float* out, const float* stream_t737, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t739(float* out, const float* stream_t738) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t738[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t740(float* out, const float* stream_t739) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t739[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t741(float* out, const float* stream_t737, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t742(float* out, const float* stream_t741) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t741[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t743(float* out, const float* stream_t742) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t742[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t744(float* out, const float* stream_t743, const float* stream_t740) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t740[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t743[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t745(float* out, const float* stream_t737, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t746(float* out, const float* stream_t745) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t745[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t747(float* out, const float* stream_t746) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t746[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t748(float* out, const float* stream_t747, const float* stream_t744) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t744[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t747[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t749(float* out, const float* stream_t737, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t750(float* out, const float* stream_t749) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t749[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t751(float* out, const float* stream_t750) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t750[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t752(float* out, const float* stream_t751, const float* stream_t748) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t748[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t751[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t753(float* out, const float* stream_t737, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t754(float* out, const float* stream_t753) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t753[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t755(float* out, const float* stream_t754) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t754[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t756(float* out, const float* stream_t755, const float* stream_t752) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t752[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t755[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t757(float* out, const float* stream_t737, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t758(float* out, const float* stream_t757) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t757[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t759(float* out, const float* stream_t758) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t758[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t760(float* out, const float* stream_t759, const float* stream_t756) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t756[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t759[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t761(float* out, const float* stream_t737, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t762(float* out, const float* stream_t761) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t761[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t763(float* out, const float* stream_t762) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t762[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t764(float* out, const float* stream_t763, const float* stream_t760) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t760[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t763[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t765(float* out, const float* stream_t737, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t766(float* out, const float* stream_t765) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t765[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t767(float* out, const float* stream_t766) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t766[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t768(float* out, const float* stream_t767, const float* stream_t764) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t764[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t767[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t769(float* out, const float* stream_t737, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t770(float* out, const float* stream_t769) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t769[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t771(float* out, const float* stream_t770) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t770[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t772(float* out, const float* stream_t771, const float* stream_t768) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t768[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t771[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t773(float* out, const float* stream_t737, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t774(float* out, const float* stream_t773) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t773[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t775(float* out, const float* stream_t774) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t774[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t776(float* out, const float* stream_t775, const float* stream_t772) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t772[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t775[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret26(float* out, const float* layer_k_weight, const float* stream_t736) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t736[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t777(float* out, const float* stream_t737, const float* ret26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t737[i] * ret26[i]);
}

// lemma: shape 1 1
__global__ void stream_t778(float* out, const float* stream_t777) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t777[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t779(float* out, const float* stream_t778) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t778[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t780(float* out, const float* stream_t779, const float* stream_t776) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t776[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t779[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t781(float* out, const float* stream_t779, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t779[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t782(float* out, const float* stream_t781) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t781[0]);
}

// lemma: shape 1 1
__global__ void stream_t783(float* out, const float* stream_t775, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t775[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t784(float* out, const float* stream_t783) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t783[0]);
}

// lemma: shape 1 1
__global__ void stream_t785(float* out, const float* stream_t771, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t771[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t786(float* out, const float* stream_t785) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t785[0]);
}

// lemma: shape 1 1
__global__ void stream_t787(float* out, const float* stream_t767, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t767[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t788(float* out, const float* stream_t787) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t787[0]);
}

// lemma: shape 1 1
__global__ void stream_t789(float* out, const float* stream_t763, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t763[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t790(float* out, const float* stream_t789) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t789[0]);
}

// lemma: shape 1 1
__global__ void stream_t791(float* out, const float* stream_t759, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t759[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t792(float* out, const float* stream_t791) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t791[0]);
}

// lemma: shape 1 1
__global__ void stream_t793(float* out, const float* stream_t755, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t755[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t794(float* out, const float* stream_t793) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t793[0]);
}

// lemma: shape 1 1
__global__ void stream_t795(float* out, const float* stream_t751, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t751[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t796(float* out, const float* stream_t795) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t795[0]);
}

// lemma: shape 1 1
__global__ void stream_t797(float* out, const float* stream_t747, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t747[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t798(float* out, const float* stream_t797) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t797[0]);
}

// lemma: shape 1 1
__global__ void stream_t799(float* out, const float* stream_t743, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t743[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t800(float* out, const float* stream_t799) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t799[0]);
}

// lemma: shape 1 1
__global__ void stream_t801(float* out, const float* stream_t740, const float* stream_t780) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t740[0] - stream_t780[0]);
}

// lemma: shape 1 1
__global__ void stream_t802(float* out, const float* stream_t801) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t801[0]);
}

// lemma: shape 1 1
__global__ void stream_t803(float* out, const float* stream_t802) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t802[0];
}

// lemma: shape 1 1
__global__ void stream_t804(float* out, const float* stream_t803, const float* stream_t800) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t803[0] + stream_t800[0]);
}

// lemma: shape 1 1
__global__ void stream_t805(float* out, const float* stream_t804, const float* stream_t798) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t804[0] + stream_t798[0]);
}

// lemma: shape 1 1
__global__ void stream_t806(float* out, const float* stream_t805, const float* stream_t796) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t805[0] + stream_t796[0]);
}

// lemma: shape 1 1
__global__ void stream_t807(float* out, const float* stream_t806, const float* stream_t794) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t806[0] + stream_t794[0]);
}

// lemma: shape 1 1
__global__ void stream_t808(float* out, const float* stream_t807, const float* stream_t792) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t807[0] + stream_t792[0]);
}

// lemma: shape 1 1
__global__ void stream_t809(float* out, const float* stream_t808, const float* stream_t790) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t808[0] + stream_t790[0]);
}

// lemma: shape 1 1
__global__ void stream_t810(float* out, const float* stream_t809, const float* stream_t788) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t809[0] + stream_t788[0]);
}

// lemma: shape 1 1
__global__ void stream_t811(float* out, const float* stream_t810, const float* stream_t786) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t810[0] + stream_t786[0]);
}

// lemma: shape 1 1
__global__ void stream_t812(float* out, const float* stream_t811, const float* stream_t784) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t811[0] + stream_t784[0]);
}

// lemma: shape 1 1
__global__ void stream_t813(float* out, const float* stream_t812, const float* stream_t782) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t812[0] + stream_t782[0]);
}

// lemma: shape 1 1
__global__ void stream_t814(float* out, const float* stream_t782, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t782[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t815(float* out, const float* stream_t814, const float* ret42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t814[0] * ret42[i]);
}

// lemma: shape 1 1
__global__ void stream_t816(float* out, const float* stream_t784, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t784[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t817(float* out, const float* stream_t816, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t816[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t818(float* out, const float* stream_t786, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t786[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t819(float* out, const float* stream_t818, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t818[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t820(float* out, const float* stream_t788, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t788[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t821(float* out, const float* stream_t820, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t820[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t822(float* out, const float* stream_t790, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t790[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t823(float* out, const float* stream_t822, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t822[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t824(float* out, const float* stream_t792, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t792[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t825(float* out, const float* stream_t824, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t824[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t826(float* out, const float* stream_t794, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t794[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t827(float* out, const float* stream_t826, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t826[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t828(float* out, const float* stream_t796, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t796[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t829(float* out, const float* stream_t828, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t828[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t830(float* out, const float* stream_t798, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t798[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t831(float* out, const float* stream_t830, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t830[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t832(float* out, const float* stream_t800, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t800[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t833(float* out, const float* stream_t832, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t832[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t834(float* out, const float* stream_t802, const float* stream_t813) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t802[0] / stream_t813[0]);
}

// lemma: shape 1 3
__global__ void stream_t835(float* out, const float* stream_t834, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t834[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t836(float* out, const float* stream_t835) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t835[i];
}

// lemma: shape 1 3
__global__ void stream_t837(float* out, const float* stream_t836, const float* stream_t833) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t836[i] + stream_t833[i]);
}

// lemma: shape 1 3
__global__ void stream_t838(float* out, const float* stream_t837, const float* stream_t831) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t837[i] + stream_t831[i]);
}

// lemma: shape 1 3
__global__ void stream_t839(float* out, const float* stream_t838, const float* stream_t829) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t838[i] + stream_t829[i]);
}

// lemma: shape 1 3
__global__ void stream_t840(float* out, const float* stream_t839, const float* stream_t827) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t839[i] + stream_t827[i]);
}

// lemma: shape 1 3
__global__ void stream_t841(float* out, const float* stream_t840, const float* stream_t825) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t840[i] + stream_t825[i]);
}

// lemma: shape 1 3
__global__ void stream_t842(float* out, const float* stream_t841, const float* stream_t823) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t841[i] + stream_t823[i]);
}

// lemma: shape 1 3
__global__ void stream_t843(float* out, const float* stream_t842, const float* stream_t821) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t842[i] + stream_t821[i]);
}

// lemma: shape 1 3
__global__ void stream_t844(float* out, const float* stream_t843, const float* stream_t819) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t843[i] + stream_t819[i]);
}

// lemma: shape 1 3
__global__ void stream_t845(float* out, const float* stream_t844, const float* stream_t817) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t844[i] + stream_t817[i]);
}

// lemma: shape 1 3
__global__ void stream_t846(float* out, const float* stream_t845, const float* stream_t815) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t845[i] + stream_t815[i]);
}

// lemma: shape 1 4
__global__ void stream_t847(float* out, const float* layer_out_weight, const float* stream_t846) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t846[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t848(float* out, const float* stream_t730, const float* stream_t847) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t730[i] + stream_t847[i]);
}

// lemma: shape 1 4
__global__ void stream_t849(float* out, const float* stream_t848) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t848[i] * stream_t848[i]);
}

// lemma: shape 1 1
__global__ void stream_t850(float* out, const float* stream_t849) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t849[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t851(float* out, const float* stream_t850) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t850[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t852(float* out, const float* stream_t851) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t851[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t853(float* out, const float* stream_t852) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t852[0]);
}

// lemma: shape 1 4
__global__ void stream_t854(float* out, const float* stream_t848, const float* stream_t853) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t848[i] / stream_t853[0]);
}

// lemma: shape 1 6
__global__ void stream_t855(float* out, const float* layer_up_weight, const float* stream_t854) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t854[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t856(float* out, const float* stream_t855) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t855[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t857(float* out, const float* layer_down_weight, const float* stream_t856) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t856[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret10(float* out, const float* stream_t848, const float* stream_t857) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t848[i] + stream_t857[i]);
}

// lemma: shape 1 4
__global__ void stream_t858(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((11 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t859(float* out, const float* stream_t858) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t858[i] * stream_t858[i]);
}

// lemma: shape 1 1
__global__ void stream_t860(float* out, const float* stream_t859) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t859[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t861(float* out, const float* stream_t860) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t860[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t862(float* out, const float* stream_t861) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t861[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t863(float* out, const float* stream_t862) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t862[0]);
}

// lemma: shape 1 4
__global__ void stream_t864(float* out, const float* stream_t858, const float* stream_t863) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t858[i] / stream_t863[0]);
}

// lemma: shape 1 3
__global__ void ret43(float* out, const float* layer_v_weight, const float* stream_t864) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t864[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t865(float* out, const float* layer_q_weight, const float* stream_t864) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t864[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t866(float* out, const float* stream_t865, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t867(float* out, const float* stream_t866) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t866[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t868(float* out, const float* stream_t867) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t867[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t869(float* out, const float* stream_t865, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t870(float* out, const float* stream_t869) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t869[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t871(float* out, const float* stream_t870) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t870[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t872(float* out, const float* stream_t871, const float* stream_t868) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t868[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t871[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t873(float* out, const float* stream_t865, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t874(float* out, const float* stream_t873) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t873[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t875(float* out, const float* stream_t874) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t874[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t876(float* out, const float* stream_t875, const float* stream_t872) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t872[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t875[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t877(float* out, const float* stream_t865, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t878(float* out, const float* stream_t877) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t877[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t879(float* out, const float* stream_t878) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t878[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t880(float* out, const float* stream_t879, const float* stream_t876) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t876[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t879[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t881(float* out, const float* stream_t865, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t882(float* out, const float* stream_t881) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t881[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t883(float* out, const float* stream_t882) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t882[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t884(float* out, const float* stream_t883, const float* stream_t880) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t880[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t883[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t885(float* out, const float* stream_t865, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t886(float* out, const float* stream_t885) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t885[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t887(float* out, const float* stream_t886) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t886[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t888(float* out, const float* stream_t887, const float* stream_t884) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t884[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t887[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t889(float* out, const float* stream_t865, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t890(float* out, const float* stream_t889) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t889[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t891(float* out, const float* stream_t890) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t890[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t892(float* out, const float* stream_t891, const float* stream_t888) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t888[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t891[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t893(float* out, const float* stream_t865, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t894(float* out, const float* stream_t893) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t893[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t895(float* out, const float* stream_t894) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t894[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t896(float* out, const float* stream_t895, const float* stream_t892) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t892[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t895[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t897(float* out, const float* stream_t865, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t898(float* out, const float* stream_t897) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t897[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t899(float* out, const float* stream_t898) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t898[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t900(float* out, const float* stream_t899, const float* stream_t896) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t896[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t899[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t901(float* out, const float* stream_t865, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t902(float* out, const float* stream_t901) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t901[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t903(float* out, const float* stream_t902) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t902[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t904(float* out, const float* stream_t903, const float* stream_t900) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t900[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t903[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t905(float* out, const float* stream_t865, const float* ret26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret26[i]);
}

// lemma: shape 1 1
__global__ void stream_t906(float* out, const float* stream_t905) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t905[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t907(float* out, const float* stream_t906) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t906[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t908(float* out, const float* stream_t907, const float* stream_t904) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t904[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t907[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret27(float* out, const float* layer_k_weight, const float* stream_t864) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t864[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t909(float* out, const float* stream_t865, const float* ret27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t865[i] * ret27[i]);
}

// lemma: shape 1 1
__global__ void stream_t910(float* out, const float* stream_t909) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t909[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t911(float* out, const float* stream_t910) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t910[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t912(float* out, const float* stream_t911, const float* stream_t908) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t908[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t911[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t913(float* out, const float* stream_t911, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t911[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t914(float* out, const float* stream_t913) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t913[0]);
}

// lemma: shape 1 1
__global__ void stream_t915(float* out, const float* stream_t907, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t907[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t916(float* out, const float* stream_t915) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t915[0]);
}

// lemma: shape 1 1
__global__ void stream_t917(float* out, const float* stream_t903, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t903[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t918(float* out, const float* stream_t917) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t917[0]);
}

// lemma: shape 1 1
__global__ void stream_t919(float* out, const float* stream_t899, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t899[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t920(float* out, const float* stream_t919) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t919[0]);
}

// lemma: shape 1 1
__global__ void stream_t921(float* out, const float* stream_t895, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t895[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t922(float* out, const float* stream_t921) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t921[0]);
}

// lemma: shape 1 1
__global__ void stream_t923(float* out, const float* stream_t891, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t891[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t924(float* out, const float* stream_t923) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t923[0]);
}

// lemma: shape 1 1
__global__ void stream_t925(float* out, const float* stream_t887, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t887[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t926(float* out, const float* stream_t925) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t925[0]);
}

// lemma: shape 1 1
__global__ void stream_t927(float* out, const float* stream_t883, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t883[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t928(float* out, const float* stream_t927) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t927[0]);
}

// lemma: shape 1 1
__global__ void stream_t929(float* out, const float* stream_t879, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t879[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t930(float* out, const float* stream_t929) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t929[0]);
}

// lemma: shape 1 1
__global__ void stream_t931(float* out, const float* stream_t875, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t875[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t932(float* out, const float* stream_t931) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t931[0]);
}

// lemma: shape 1 1
__global__ void stream_t933(float* out, const float* stream_t871, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t871[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t934(float* out, const float* stream_t933) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t933[0]);
}

// lemma: shape 1 1
__global__ void stream_t935(float* out, const float* stream_t868, const float* stream_t912) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t868[0] - stream_t912[0]);
}

// lemma: shape 1 1
__global__ void stream_t936(float* out, const float* stream_t935) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t935[0]);
}

// lemma: shape 1 1
__global__ void stream_t937(float* out, const float* stream_t936) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t936[0];
}

// lemma: shape 1 1
__global__ void stream_t938(float* out, const float* stream_t937, const float* stream_t934) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t937[0] + stream_t934[0]);
}

// lemma: shape 1 1
__global__ void stream_t939(float* out, const float* stream_t938, const float* stream_t932) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t938[0] + stream_t932[0]);
}

// lemma: shape 1 1
__global__ void stream_t940(float* out, const float* stream_t939, const float* stream_t930) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t939[0] + stream_t930[0]);
}

// lemma: shape 1 1
__global__ void stream_t941(float* out, const float* stream_t940, const float* stream_t928) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t940[0] + stream_t928[0]);
}

// lemma: shape 1 1
__global__ void stream_t942(float* out, const float* stream_t941, const float* stream_t926) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t941[0] + stream_t926[0]);
}

// lemma: shape 1 1
__global__ void stream_t943(float* out, const float* stream_t942, const float* stream_t924) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t942[0] + stream_t924[0]);
}

// lemma: shape 1 1
__global__ void stream_t944(float* out, const float* stream_t943, const float* stream_t922) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t943[0] + stream_t922[0]);
}

// lemma: shape 1 1
__global__ void stream_t945(float* out, const float* stream_t944, const float* stream_t920) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t944[0] + stream_t920[0]);
}

// lemma: shape 1 1
__global__ void stream_t946(float* out, const float* stream_t945, const float* stream_t918) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t945[0] + stream_t918[0]);
}

// lemma: shape 1 1
__global__ void stream_t947(float* out, const float* stream_t946, const float* stream_t916) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t946[0] + stream_t916[0]);
}

// lemma: shape 1 1
__global__ void stream_t948(float* out, const float* stream_t947, const float* stream_t914) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t947[0] + stream_t914[0]);
}

// lemma: shape 1 1
__global__ void stream_t949(float* out, const float* stream_t914, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t914[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t950(float* out, const float* stream_t949, const float* ret43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t949[0] * ret43[i]);
}

// lemma: shape 1 1
__global__ void stream_t951(float* out, const float* stream_t916, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t916[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t952(float* out, const float* stream_t951, const float* ret42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t951[0] * ret42[i]);
}

// lemma: shape 1 1
__global__ void stream_t953(float* out, const float* stream_t918, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t918[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t954(float* out, const float* stream_t953, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t953[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t955(float* out, const float* stream_t920, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t920[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t956(float* out, const float* stream_t955, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t955[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t957(float* out, const float* stream_t922, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t922[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t958(float* out, const float* stream_t957, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t957[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t959(float* out, const float* stream_t924, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t924[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t960(float* out, const float* stream_t959, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t959[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t961(float* out, const float* stream_t926, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t926[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t962(float* out, const float* stream_t961, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t961[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t963(float* out, const float* stream_t928, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t928[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t964(float* out, const float* stream_t963, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t963[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t965(float* out, const float* stream_t930, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t930[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t966(float* out, const float* stream_t965, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t965[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t967(float* out, const float* stream_t932, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t932[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t968(float* out, const float* stream_t967, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t967[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t969(float* out, const float* stream_t934, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t934[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t970(float* out, const float* stream_t969, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t969[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t971(float* out, const float* stream_t936, const float* stream_t948) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t936[0] / stream_t948[0]);
}

// lemma: shape 1 3
__global__ void stream_t972(float* out, const float* stream_t971, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t971[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t973(float* out, const float* stream_t972) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t972[i];
}

// lemma: shape 1 3
__global__ void stream_t974(float* out, const float* stream_t973, const float* stream_t970) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t973[i] + stream_t970[i]);
}

// lemma: shape 1 3
__global__ void stream_t975(float* out, const float* stream_t974, const float* stream_t968) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t974[i] + stream_t968[i]);
}

// lemma: shape 1 3
__global__ void stream_t976(float* out, const float* stream_t975, const float* stream_t966) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t975[i] + stream_t966[i]);
}

// lemma: shape 1 3
__global__ void stream_t977(float* out, const float* stream_t976, const float* stream_t964) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t976[i] + stream_t964[i]);
}

// lemma: shape 1 3
__global__ void stream_t978(float* out, const float* stream_t977, const float* stream_t962) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t977[i] + stream_t962[i]);
}

// lemma: shape 1 3
__global__ void stream_t979(float* out, const float* stream_t978, const float* stream_t960) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t978[i] + stream_t960[i]);
}

// lemma: shape 1 3
__global__ void stream_t980(float* out, const float* stream_t979, const float* stream_t958) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t979[i] + stream_t958[i]);
}

// lemma: shape 1 3
__global__ void stream_t981(float* out, const float* stream_t980, const float* stream_t956) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t980[i] + stream_t956[i]);
}

// lemma: shape 1 3
__global__ void stream_t982(float* out, const float* stream_t981, const float* stream_t954) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t981[i] + stream_t954[i]);
}

// lemma: shape 1 3
__global__ void stream_t983(float* out, const float* stream_t982, const float* stream_t952) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t982[i] + stream_t952[i]);
}

// lemma: shape 1 3
__global__ void stream_t984(float* out, const float* stream_t983, const float* stream_t950) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t983[i] + stream_t950[i]);
}

// lemma: shape 1 4
__global__ void stream_t985(float* out, const float* layer_out_weight, const float* stream_t984) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t984[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t986(float* out, const float* stream_t858, const float* stream_t985) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t858[i] + stream_t985[i]);
}

// lemma: shape 1 4
__global__ void stream_t987(float* out, const float* stream_t986) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t986[i] * stream_t986[i]);
}

// lemma: shape 1 1
__global__ void stream_t988(float* out, const float* stream_t987) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t987[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t989(float* out, const float* stream_t988) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t988[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t990(float* out, const float* stream_t989) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t989[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t991(float* out, const float* stream_t990) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t990[0]);
}

// lemma: shape 1 4
__global__ void stream_t992(float* out, const float* stream_t986, const float* stream_t991) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t986[i] / stream_t991[0]);
}

// lemma: shape 1 6
__global__ void stream_t993(float* out, const float* layer_up_weight, const float* stream_t992) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t992[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t994(float* out, const float* stream_t993) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t993[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t995(float* out, const float* layer_down_weight, const float* stream_t994) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t994[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret11(float* out, const float* stream_t986, const float* stream_t995) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t986[i] + stream_t995[i]);
}

// lemma: shape 1 4
__global__ void stream_t996(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((12 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t997(float* out, const float* stream_t996) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t996[i] * stream_t996[i]);
}

// lemma: shape 1 1
__global__ void stream_t998(float* out, const float* stream_t997) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t997[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t999(float* out, const float* stream_t998) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t998[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1000(float* out, const float* stream_t999) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t999[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1001(float* out, const float* stream_t1000) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1000[0]);
}

// lemma: shape 1 4
__global__ void stream_t1002(float* out, const float* stream_t996, const float* stream_t1001) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t996[i] / stream_t1001[0]);
}

// lemma: shape 1 3
__global__ void ret44(float* out, const float* layer_v_weight, const float* stream_t1002) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t1002[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1003(float* out, const float* layer_q_weight, const float* stream_t1002) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t1002[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1004(float* out, const float* stream_t1003, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t1005(float* out, const float* stream_t1004) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1004[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1006(float* out, const float* stream_t1005) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1005[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t1007(float* out, const float* stream_t1003, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t1008(float* out, const float* stream_t1007) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1007[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1009(float* out, const float* stream_t1008) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1008[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1010(float* out, const float* stream_t1009, const float* stream_t1006) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1006[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1009[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1011(float* out, const float* stream_t1003, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t1012(float* out, const float* stream_t1011) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1011[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1013(float* out, const float* stream_t1012) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1012[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1014(float* out, const float* stream_t1013, const float* stream_t1010) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1010[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1013[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1015(float* out, const float* stream_t1003, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t1016(float* out, const float* stream_t1015) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1015[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1017(float* out, const float* stream_t1016) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1016[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1018(float* out, const float* stream_t1017, const float* stream_t1014) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1014[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1017[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1019(float* out, const float* stream_t1003, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t1020(float* out, const float* stream_t1019) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1019[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1021(float* out, const float* stream_t1020) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1020[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1022(float* out, const float* stream_t1021, const float* stream_t1018) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1018[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1021[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1023(float* out, const float* stream_t1003, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t1024(float* out, const float* stream_t1023) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1023[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1025(float* out, const float* stream_t1024) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1024[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1026(float* out, const float* stream_t1025, const float* stream_t1022) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1022[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1025[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1027(float* out, const float* stream_t1003, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t1028(float* out, const float* stream_t1027) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1027[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1029(float* out, const float* stream_t1028) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1028[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1030(float* out, const float* stream_t1029, const float* stream_t1026) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1026[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1029[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1031(float* out, const float* stream_t1003, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t1032(float* out, const float* stream_t1031) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1031[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1033(float* out, const float* stream_t1032) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1032[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1034(float* out, const float* stream_t1033, const float* stream_t1030) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1030[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1033[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1035(float* out, const float* stream_t1003, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t1036(float* out, const float* stream_t1035) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1035[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1037(float* out, const float* stream_t1036) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1036[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1038(float* out, const float* stream_t1037, const float* stream_t1034) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1034[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1037[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1039(float* out, const float* stream_t1003, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t1040(float* out, const float* stream_t1039) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1039[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1041(float* out, const float* stream_t1040) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1040[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1042(float* out, const float* stream_t1041, const float* stream_t1038) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1038[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1041[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1043(float* out, const float* stream_t1003, const float* ret26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret26[i]);
}

// lemma: shape 1 1
__global__ void stream_t1044(float* out, const float* stream_t1043) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1043[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1045(float* out, const float* stream_t1044) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1044[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1046(float* out, const float* stream_t1045, const float* stream_t1042) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1042[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1045[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1047(float* out, const float* stream_t1003, const float* ret27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret27[i]);
}

// lemma: shape 1 1
__global__ void stream_t1048(float* out, const float* stream_t1047) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1047[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1049(float* out, const float* stream_t1048) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1048[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1050(float* out, const float* stream_t1049, const float* stream_t1046) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1046[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1049[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret28(float* out, const float* layer_k_weight, const float* stream_t1002) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t1002[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1051(float* out, const float* stream_t1003, const float* ret28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1003[i] * ret28[i]);
}

// lemma: shape 1 1
__global__ void stream_t1052(float* out, const float* stream_t1051) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1051[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1053(float* out, const float* stream_t1052) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1052[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1054(float* out, const float* stream_t1053, const float* stream_t1050) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1050[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1053[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1055(float* out, const float* stream_t1053, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1053[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1056(float* out, const float* stream_t1055) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1055[0]);
}

// lemma: shape 1 1
__global__ void stream_t1057(float* out, const float* stream_t1049, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1049[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1058(float* out, const float* stream_t1057) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1057[0]);
}

// lemma: shape 1 1
__global__ void stream_t1059(float* out, const float* stream_t1045, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1045[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1060(float* out, const float* stream_t1059) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1059[0]);
}

// lemma: shape 1 1
__global__ void stream_t1061(float* out, const float* stream_t1041, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1041[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1062(float* out, const float* stream_t1061) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1061[0]);
}

// lemma: shape 1 1
__global__ void stream_t1063(float* out, const float* stream_t1037, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1037[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1064(float* out, const float* stream_t1063) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1063[0]);
}

// lemma: shape 1 1
__global__ void stream_t1065(float* out, const float* stream_t1033, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1033[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1066(float* out, const float* stream_t1065) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1065[0]);
}

// lemma: shape 1 1
__global__ void stream_t1067(float* out, const float* stream_t1029, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1029[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1068(float* out, const float* stream_t1067) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1067[0]);
}

// lemma: shape 1 1
__global__ void stream_t1069(float* out, const float* stream_t1025, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1025[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1070(float* out, const float* stream_t1069) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1069[0]);
}

// lemma: shape 1 1
__global__ void stream_t1071(float* out, const float* stream_t1021, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1021[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1072(float* out, const float* stream_t1071) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1071[0]);
}

// lemma: shape 1 1
__global__ void stream_t1073(float* out, const float* stream_t1017, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1017[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1074(float* out, const float* stream_t1073) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1073[0]);
}

// lemma: shape 1 1
__global__ void stream_t1075(float* out, const float* stream_t1013, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1013[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1076(float* out, const float* stream_t1075) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1075[0]);
}

// lemma: shape 1 1
__global__ void stream_t1077(float* out, const float* stream_t1009, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1009[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1078(float* out, const float* stream_t1077) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1077[0]);
}

// lemma: shape 1 1
__global__ void stream_t1079(float* out, const float* stream_t1006, const float* stream_t1054) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1006[0] - stream_t1054[0]);
}

// lemma: shape 1 1
__global__ void stream_t1080(float* out, const float* stream_t1079) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1079[0]);
}

// lemma: shape 1 1
__global__ void stream_t1081(float* out, const float* stream_t1080) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t1080[0];
}

// lemma: shape 1 1
__global__ void stream_t1082(float* out, const float* stream_t1081, const float* stream_t1078) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1081[0] + stream_t1078[0]);
}

// lemma: shape 1 1
__global__ void stream_t1083(float* out, const float* stream_t1082, const float* stream_t1076) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1082[0] + stream_t1076[0]);
}

// lemma: shape 1 1
__global__ void stream_t1084(float* out, const float* stream_t1083, const float* stream_t1074) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1083[0] + stream_t1074[0]);
}

// lemma: shape 1 1
__global__ void stream_t1085(float* out, const float* stream_t1084, const float* stream_t1072) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1084[0] + stream_t1072[0]);
}

// lemma: shape 1 1
__global__ void stream_t1086(float* out, const float* stream_t1085, const float* stream_t1070) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1085[0] + stream_t1070[0]);
}

// lemma: shape 1 1
__global__ void stream_t1087(float* out, const float* stream_t1086, const float* stream_t1068) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1086[0] + stream_t1068[0]);
}

// lemma: shape 1 1
__global__ void stream_t1088(float* out, const float* stream_t1087, const float* stream_t1066) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1087[0] + stream_t1066[0]);
}

// lemma: shape 1 1
__global__ void stream_t1089(float* out, const float* stream_t1088, const float* stream_t1064) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1088[0] + stream_t1064[0]);
}

// lemma: shape 1 1
__global__ void stream_t1090(float* out, const float* stream_t1089, const float* stream_t1062) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1089[0] + stream_t1062[0]);
}

// lemma: shape 1 1
__global__ void stream_t1091(float* out, const float* stream_t1090, const float* stream_t1060) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1090[0] + stream_t1060[0]);
}

// lemma: shape 1 1
__global__ void stream_t1092(float* out, const float* stream_t1091, const float* stream_t1058) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1091[0] + stream_t1058[0]);
}

// lemma: shape 1 1
__global__ void stream_t1093(float* out, const float* stream_t1092, const float* stream_t1056) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1092[0] + stream_t1056[0]);
}

// lemma: shape 1 1
__global__ void stream_t1094(float* out, const float* stream_t1056, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1056[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1095(float* out, const float* stream_t1094, const float* ret44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1094[0] * ret44[i]);
}

// lemma: shape 1 1
__global__ void stream_t1096(float* out, const float* stream_t1058, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1058[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1097(float* out, const float* stream_t1096, const float* ret43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1096[0] * ret43[i]);
}

// lemma: shape 1 1
__global__ void stream_t1098(float* out, const float* stream_t1060, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1060[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1099(float* out, const float* stream_t1098, const float* ret42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1098[0] * ret42[i]);
}

// lemma: shape 1 1
__global__ void stream_t1100(float* out, const float* stream_t1062, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1062[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1101(float* out, const float* stream_t1100, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1100[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t1102(float* out, const float* stream_t1064, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1064[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1103(float* out, const float* stream_t1102, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1102[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t1104(float* out, const float* stream_t1066, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1066[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1105(float* out, const float* stream_t1104, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1104[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t1106(float* out, const float* stream_t1068, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1068[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1107(float* out, const float* stream_t1106, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1106[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t1108(float* out, const float* stream_t1070, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1070[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1109(float* out, const float* stream_t1108, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1108[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t1110(float* out, const float* stream_t1072, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1072[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1111(float* out, const float* stream_t1110, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1110[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t1112(float* out, const float* stream_t1074, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1074[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1113(float* out, const float* stream_t1112, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1112[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t1114(float* out, const float* stream_t1076, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1076[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1115(float* out, const float* stream_t1114, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1114[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t1116(float* out, const float* stream_t1078, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1078[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1117(float* out, const float* stream_t1116, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1116[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t1118(float* out, const float* stream_t1080, const float* stream_t1093) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1080[0] / stream_t1093[0]);
}

// lemma: shape 1 3
__global__ void stream_t1119(float* out, const float* stream_t1118, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1118[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t1120(float* out, const float* stream_t1119) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t1119[i];
}

// lemma: shape 1 3
__global__ void stream_t1121(float* out, const float* stream_t1120, const float* stream_t1117) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1120[i] + stream_t1117[i]);
}

// lemma: shape 1 3
__global__ void stream_t1122(float* out, const float* stream_t1121, const float* stream_t1115) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1121[i] + stream_t1115[i]);
}

// lemma: shape 1 3
__global__ void stream_t1123(float* out, const float* stream_t1122, const float* stream_t1113) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1122[i] + stream_t1113[i]);
}

// lemma: shape 1 3
__global__ void stream_t1124(float* out, const float* stream_t1123, const float* stream_t1111) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1123[i] + stream_t1111[i]);
}

// lemma: shape 1 3
__global__ void stream_t1125(float* out, const float* stream_t1124, const float* stream_t1109) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1124[i] + stream_t1109[i]);
}

// lemma: shape 1 3
__global__ void stream_t1126(float* out, const float* stream_t1125, const float* stream_t1107) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1125[i] + stream_t1107[i]);
}

// lemma: shape 1 3
__global__ void stream_t1127(float* out, const float* stream_t1126, const float* stream_t1105) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1126[i] + stream_t1105[i]);
}

// lemma: shape 1 3
__global__ void stream_t1128(float* out, const float* stream_t1127, const float* stream_t1103) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1127[i] + stream_t1103[i]);
}

// lemma: shape 1 3
__global__ void stream_t1129(float* out, const float* stream_t1128, const float* stream_t1101) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1128[i] + stream_t1101[i]);
}

// lemma: shape 1 3
__global__ void stream_t1130(float* out, const float* stream_t1129, const float* stream_t1099) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1129[i] + stream_t1099[i]);
}

// lemma: shape 1 3
__global__ void stream_t1131(float* out, const float* stream_t1130, const float* stream_t1097) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1130[i] + stream_t1097[i]);
}

// lemma: shape 1 3
__global__ void stream_t1132(float* out, const float* stream_t1131, const float* stream_t1095) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1131[i] + stream_t1095[i]);
}

// lemma: shape 1 4
__global__ void stream_t1133(float* out, const float* layer_out_weight, const float* stream_t1132) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t1132[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t1134(float* out, const float* stream_t996, const float* stream_t1133) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t996[i] + stream_t1133[i]);
}

// lemma: shape 1 4
__global__ void stream_t1135(float* out, const float* stream_t1134) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1134[i] * stream_t1134[i]);
}

// lemma: shape 1 1
__global__ void stream_t1136(float* out, const float* stream_t1135) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1135[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1137(float* out, const float* stream_t1136) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1136[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1138(float* out, const float* stream_t1137) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1137[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1139(float* out, const float* stream_t1138) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1138[0]);
}

// lemma: shape 1 4
__global__ void stream_t1140(float* out, const float* stream_t1134, const float* stream_t1139) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1134[i] / stream_t1139[0]);
}

// lemma: shape 1 6
__global__ void stream_t1141(float* out, const float* layer_up_weight, const float* stream_t1140) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t1140[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t1142(float* out, const float* stream_t1141) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t1141[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t1143(float* out, const float* layer_down_weight, const float* stream_t1142) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t1142[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret12(float* out, const float* stream_t1134, const float* stream_t1143) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1134[i] + stream_t1143[i]);
}

// lemma: shape 1 4
__global__ void stream_t1144(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((13 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t1145(float* out, const float* stream_t1144) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1144[i] * stream_t1144[i]);
}

// lemma: shape 1 1
__global__ void stream_t1146(float* out, const float* stream_t1145) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1145[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1147(float* out, const float* stream_t1146) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1146[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1148(float* out, const float* stream_t1147) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1147[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1149(float* out, const float* stream_t1148) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1148[0]);
}

// lemma: shape 1 4
__global__ void stream_t1150(float* out, const float* stream_t1144, const float* stream_t1149) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1144[i] / stream_t1149[0]);
}

// lemma: shape 1 3
__global__ void ret45(float* out, const float* layer_v_weight, const float* stream_t1150) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t1150[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1151(float* out, const float* layer_q_weight, const float* stream_t1150) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t1150[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1152(float* out, const float* stream_t1151, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t1153(float* out, const float* stream_t1152) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1152[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1154(float* out, const float* stream_t1153) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1153[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t1155(float* out, const float* stream_t1151, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t1156(float* out, const float* stream_t1155) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1155[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1157(float* out, const float* stream_t1156) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1156[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1158(float* out, const float* stream_t1157, const float* stream_t1154) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1154[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1157[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1159(float* out, const float* stream_t1151, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t1160(float* out, const float* stream_t1159) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1159[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1161(float* out, const float* stream_t1160) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1160[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1162(float* out, const float* stream_t1161, const float* stream_t1158) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1158[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1161[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1163(float* out, const float* stream_t1151, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t1164(float* out, const float* stream_t1163) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1163[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1165(float* out, const float* stream_t1164) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1164[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1166(float* out, const float* stream_t1165, const float* stream_t1162) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1162[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1165[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1167(float* out, const float* stream_t1151, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t1168(float* out, const float* stream_t1167) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1167[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1169(float* out, const float* stream_t1168) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1168[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1170(float* out, const float* stream_t1169, const float* stream_t1166) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1166[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1169[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1171(float* out, const float* stream_t1151, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t1172(float* out, const float* stream_t1171) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1171[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1173(float* out, const float* stream_t1172) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1172[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1174(float* out, const float* stream_t1173, const float* stream_t1170) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1170[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1173[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1175(float* out, const float* stream_t1151, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t1176(float* out, const float* stream_t1175) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1175[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1177(float* out, const float* stream_t1176) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1176[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1178(float* out, const float* stream_t1177, const float* stream_t1174) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1174[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1177[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1179(float* out, const float* stream_t1151, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t1180(float* out, const float* stream_t1179) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1179[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1181(float* out, const float* stream_t1180) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1180[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1182(float* out, const float* stream_t1181, const float* stream_t1178) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1178[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1181[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1183(float* out, const float* stream_t1151, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t1184(float* out, const float* stream_t1183) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1183[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1185(float* out, const float* stream_t1184) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1184[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1186(float* out, const float* stream_t1185, const float* stream_t1182) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1182[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1185[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1187(float* out, const float* stream_t1151, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t1188(float* out, const float* stream_t1187) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1187[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1189(float* out, const float* stream_t1188) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1188[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1190(float* out, const float* stream_t1189, const float* stream_t1186) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1186[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1189[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1191(float* out, const float* stream_t1151, const float* ret26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret26[i]);
}

// lemma: shape 1 1
__global__ void stream_t1192(float* out, const float* stream_t1191) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1191[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1193(float* out, const float* stream_t1192) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1192[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1194(float* out, const float* stream_t1193, const float* stream_t1190) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1190[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1193[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1195(float* out, const float* stream_t1151, const float* ret27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret27[i]);
}

// lemma: shape 1 1
__global__ void stream_t1196(float* out, const float* stream_t1195) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1195[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1197(float* out, const float* stream_t1196) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1196[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1198(float* out, const float* stream_t1197, const float* stream_t1194) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1194[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1197[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1199(float* out, const float* stream_t1151, const float* ret28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret28[i]);
}

// lemma: shape 1 1
__global__ void stream_t1200(float* out, const float* stream_t1199) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1199[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1201(float* out, const float* stream_t1200) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1200[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1202(float* out, const float* stream_t1201, const float* stream_t1198) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1198[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1201[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret29(float* out, const float* layer_k_weight, const float* stream_t1150) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t1150[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1203(float* out, const float* stream_t1151, const float* ret29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1151[i] * ret29[i]);
}

// lemma: shape 1 1
__global__ void stream_t1204(float* out, const float* stream_t1203) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1203[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1205(float* out, const float* stream_t1204) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1204[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1206(float* out, const float* stream_t1205, const float* stream_t1202) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1202[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1205[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1207(float* out, const float* stream_t1205, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1205[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1208(float* out, const float* stream_t1207) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1207[0]);
}

// lemma: shape 1 1
__global__ void stream_t1209(float* out, const float* stream_t1201, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1201[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1210(float* out, const float* stream_t1209) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1209[0]);
}

// lemma: shape 1 1
__global__ void stream_t1211(float* out, const float* stream_t1197, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1197[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1212(float* out, const float* stream_t1211) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1211[0]);
}

// lemma: shape 1 1
__global__ void stream_t1213(float* out, const float* stream_t1193, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1193[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1214(float* out, const float* stream_t1213) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1213[0]);
}

// lemma: shape 1 1
__global__ void stream_t1215(float* out, const float* stream_t1189, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1189[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1216(float* out, const float* stream_t1215) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1215[0]);
}

// lemma: shape 1 1
__global__ void stream_t1217(float* out, const float* stream_t1185, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1185[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1218(float* out, const float* stream_t1217) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1217[0]);
}

// lemma: shape 1 1
__global__ void stream_t1219(float* out, const float* stream_t1181, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1181[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1220(float* out, const float* stream_t1219) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1219[0]);
}

// lemma: shape 1 1
__global__ void stream_t1221(float* out, const float* stream_t1177, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1177[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1222(float* out, const float* stream_t1221) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1221[0]);
}

// lemma: shape 1 1
__global__ void stream_t1223(float* out, const float* stream_t1173, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1173[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1224(float* out, const float* stream_t1223) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1223[0]);
}

// lemma: shape 1 1
__global__ void stream_t1225(float* out, const float* stream_t1169, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1169[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1226(float* out, const float* stream_t1225) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1225[0]);
}

// lemma: shape 1 1
__global__ void stream_t1227(float* out, const float* stream_t1165, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1165[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1228(float* out, const float* stream_t1227) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1227[0]);
}

// lemma: shape 1 1
__global__ void stream_t1229(float* out, const float* stream_t1161, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1161[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1230(float* out, const float* stream_t1229) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1229[0]);
}

// lemma: shape 1 1
__global__ void stream_t1231(float* out, const float* stream_t1157, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1157[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1232(float* out, const float* stream_t1231) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1231[0]);
}

// lemma: shape 1 1
__global__ void stream_t1233(float* out, const float* stream_t1154, const float* stream_t1206) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1154[0] - stream_t1206[0]);
}

// lemma: shape 1 1
__global__ void stream_t1234(float* out, const float* stream_t1233) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1233[0]);
}

// lemma: shape 1 1
__global__ void stream_t1235(float* out, const float* stream_t1234) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t1234[0];
}

// lemma: shape 1 1
__global__ void stream_t1236(float* out, const float* stream_t1235, const float* stream_t1232) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1235[0] + stream_t1232[0]);
}

// lemma: shape 1 1
__global__ void stream_t1237(float* out, const float* stream_t1236, const float* stream_t1230) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1236[0] + stream_t1230[0]);
}

// lemma: shape 1 1
__global__ void stream_t1238(float* out, const float* stream_t1237, const float* stream_t1228) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1237[0] + stream_t1228[0]);
}

// lemma: shape 1 1
__global__ void stream_t1239(float* out, const float* stream_t1238, const float* stream_t1226) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1238[0] + stream_t1226[0]);
}

// lemma: shape 1 1
__global__ void stream_t1240(float* out, const float* stream_t1239, const float* stream_t1224) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1239[0] + stream_t1224[0]);
}

// lemma: shape 1 1
__global__ void stream_t1241(float* out, const float* stream_t1240, const float* stream_t1222) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1240[0] + stream_t1222[0]);
}

// lemma: shape 1 1
__global__ void stream_t1242(float* out, const float* stream_t1241, const float* stream_t1220) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1241[0] + stream_t1220[0]);
}

// lemma: shape 1 1
__global__ void stream_t1243(float* out, const float* stream_t1242, const float* stream_t1218) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1242[0] + stream_t1218[0]);
}

// lemma: shape 1 1
__global__ void stream_t1244(float* out, const float* stream_t1243, const float* stream_t1216) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1243[0] + stream_t1216[0]);
}

// lemma: shape 1 1
__global__ void stream_t1245(float* out, const float* stream_t1244, const float* stream_t1214) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1244[0] + stream_t1214[0]);
}

// lemma: shape 1 1
__global__ void stream_t1246(float* out, const float* stream_t1245, const float* stream_t1212) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1245[0] + stream_t1212[0]);
}

// lemma: shape 1 1
__global__ void stream_t1247(float* out, const float* stream_t1246, const float* stream_t1210) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1246[0] + stream_t1210[0]);
}

// lemma: shape 1 1
__global__ void stream_t1248(float* out, const float* stream_t1247, const float* stream_t1208) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1247[0] + stream_t1208[0]);
}

// lemma: shape 1 1
__global__ void stream_t1249(float* out, const float* stream_t1208, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1208[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1250(float* out, const float* stream_t1249, const float* ret45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1249[0] * ret45[i]);
}

// lemma: shape 1 1
__global__ void stream_t1251(float* out, const float* stream_t1210, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1210[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1252(float* out, const float* stream_t1251, const float* ret44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1251[0] * ret44[i]);
}

// lemma: shape 1 1
__global__ void stream_t1253(float* out, const float* stream_t1212, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1212[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1254(float* out, const float* stream_t1253, const float* ret43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1253[0] * ret43[i]);
}

// lemma: shape 1 1
__global__ void stream_t1255(float* out, const float* stream_t1214, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1214[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1256(float* out, const float* stream_t1255, const float* ret42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1255[0] * ret42[i]);
}

// lemma: shape 1 1
__global__ void stream_t1257(float* out, const float* stream_t1216, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1216[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1258(float* out, const float* stream_t1257, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1257[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t1259(float* out, const float* stream_t1218, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1218[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1260(float* out, const float* stream_t1259, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1259[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t1261(float* out, const float* stream_t1220, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1220[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1262(float* out, const float* stream_t1261, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1261[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t1263(float* out, const float* stream_t1222, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1222[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1264(float* out, const float* stream_t1263, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1263[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t1265(float* out, const float* stream_t1224, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1224[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1266(float* out, const float* stream_t1265, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1265[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t1267(float* out, const float* stream_t1226, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1226[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1268(float* out, const float* stream_t1267, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1267[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t1269(float* out, const float* stream_t1228, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1228[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1270(float* out, const float* stream_t1269, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1269[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t1271(float* out, const float* stream_t1230, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1230[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1272(float* out, const float* stream_t1271, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1271[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t1273(float* out, const float* stream_t1232, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1232[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1274(float* out, const float* stream_t1273, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1273[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t1275(float* out, const float* stream_t1234, const float* stream_t1248) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1234[0] / stream_t1248[0]);
}

// lemma: shape 1 3
__global__ void stream_t1276(float* out, const float* stream_t1275, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1275[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t1277(float* out, const float* stream_t1276) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t1276[i];
}

// lemma: shape 1 3
__global__ void stream_t1278(float* out, const float* stream_t1277, const float* stream_t1274) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1277[i] + stream_t1274[i]);
}

// lemma: shape 1 3
__global__ void stream_t1279(float* out, const float* stream_t1278, const float* stream_t1272) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1278[i] + stream_t1272[i]);
}

// lemma: shape 1 3
__global__ void stream_t1280(float* out, const float* stream_t1279, const float* stream_t1270) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1279[i] + stream_t1270[i]);
}

// lemma: shape 1 3
__global__ void stream_t1281(float* out, const float* stream_t1280, const float* stream_t1268) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1280[i] + stream_t1268[i]);
}

// lemma: shape 1 3
__global__ void stream_t1282(float* out, const float* stream_t1281, const float* stream_t1266) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1281[i] + stream_t1266[i]);
}

// lemma: shape 1 3
__global__ void stream_t1283(float* out, const float* stream_t1282, const float* stream_t1264) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1282[i] + stream_t1264[i]);
}

// lemma: shape 1 3
__global__ void stream_t1284(float* out, const float* stream_t1283, const float* stream_t1262) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1283[i] + stream_t1262[i]);
}

// lemma: shape 1 3
__global__ void stream_t1285(float* out, const float* stream_t1284, const float* stream_t1260) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1284[i] + stream_t1260[i]);
}

// lemma: shape 1 3
__global__ void stream_t1286(float* out, const float* stream_t1285, const float* stream_t1258) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1285[i] + stream_t1258[i]);
}

// lemma: shape 1 3
__global__ void stream_t1287(float* out, const float* stream_t1286, const float* stream_t1256) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1286[i] + stream_t1256[i]);
}

// lemma: shape 1 3
__global__ void stream_t1288(float* out, const float* stream_t1287, const float* stream_t1254) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1287[i] + stream_t1254[i]);
}

// lemma: shape 1 3
__global__ void stream_t1289(float* out, const float* stream_t1288, const float* stream_t1252) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1288[i] + stream_t1252[i]);
}

// lemma: shape 1 3
__global__ void stream_t1290(float* out, const float* stream_t1289, const float* stream_t1250) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1289[i] + stream_t1250[i]);
}

// lemma: shape 1 4
__global__ void stream_t1291(float* out, const float* layer_out_weight, const float* stream_t1290) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t1290[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t1292(float* out, const float* stream_t1144, const float* stream_t1291) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1144[i] + stream_t1291[i]);
}

// lemma: shape 1 4
__global__ void stream_t1293(float* out, const float* stream_t1292) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1292[i] * stream_t1292[i]);
}

// lemma: shape 1 1
__global__ void stream_t1294(float* out, const float* stream_t1293) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1293[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1295(float* out, const float* stream_t1294) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1294[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1296(float* out, const float* stream_t1295) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1295[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1297(float* out, const float* stream_t1296) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1296[0]);
}

// lemma: shape 1 4
__global__ void stream_t1298(float* out, const float* stream_t1292, const float* stream_t1297) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1292[i] / stream_t1297[0]);
}

// lemma: shape 1 6
__global__ void stream_t1299(float* out, const float* layer_up_weight, const float* stream_t1298) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t1298[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t1300(float* out, const float* stream_t1299) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t1299[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t1301(float* out, const float* layer_down_weight, const float* stream_t1300) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t1300[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret13(float* out, const float* stream_t1292, const float* stream_t1301) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1292[i] + stream_t1301[i]);
}

// lemma: shape 1 4
__global__ void stream_t1302(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((14 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t1303(float* out, const float* stream_t1302) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1302[i] * stream_t1302[i]);
}

// lemma: shape 1 1
__global__ void stream_t1304(float* out, const float* stream_t1303) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1303[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1305(float* out, const float* stream_t1304) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1304[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1306(float* out, const float* stream_t1305) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1305[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1307(float* out, const float* stream_t1306) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1306[0]);
}

// lemma: shape 1 4
__global__ void stream_t1308(float* out, const float* stream_t1302, const float* stream_t1307) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1302[i] / stream_t1307[0]);
}

// lemma: shape 1 3
__global__ void ret46(float* out, const float* layer_v_weight, const float* stream_t1308) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t1308[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1309(float* out, const float* layer_q_weight, const float* stream_t1308) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t1308[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1310(float* out, const float* stream_t1309, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t1311(float* out, const float* stream_t1310) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1310[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1312(float* out, const float* stream_t1311) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1311[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t1313(float* out, const float* stream_t1309, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t1314(float* out, const float* stream_t1313) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1313[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1315(float* out, const float* stream_t1314) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1314[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1316(float* out, const float* stream_t1315, const float* stream_t1312) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1312[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1315[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1317(float* out, const float* stream_t1309, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t1318(float* out, const float* stream_t1317) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1317[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1319(float* out, const float* stream_t1318) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1318[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1320(float* out, const float* stream_t1319, const float* stream_t1316) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1316[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1319[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1321(float* out, const float* stream_t1309, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t1322(float* out, const float* stream_t1321) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1321[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1323(float* out, const float* stream_t1322) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1322[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1324(float* out, const float* stream_t1323, const float* stream_t1320) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1320[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1323[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1325(float* out, const float* stream_t1309, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t1326(float* out, const float* stream_t1325) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1325[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1327(float* out, const float* stream_t1326) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1326[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1328(float* out, const float* stream_t1327, const float* stream_t1324) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1324[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1327[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1329(float* out, const float* stream_t1309, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t1330(float* out, const float* stream_t1329) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1329[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1331(float* out, const float* stream_t1330) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1330[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1332(float* out, const float* stream_t1331, const float* stream_t1328) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1328[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1331[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1333(float* out, const float* stream_t1309, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t1334(float* out, const float* stream_t1333) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1333[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1335(float* out, const float* stream_t1334) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1334[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1336(float* out, const float* stream_t1335, const float* stream_t1332) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1332[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1335[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1337(float* out, const float* stream_t1309, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t1338(float* out, const float* stream_t1337) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1337[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1339(float* out, const float* stream_t1338) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1338[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1340(float* out, const float* stream_t1339, const float* stream_t1336) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1336[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1339[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1341(float* out, const float* stream_t1309, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t1342(float* out, const float* stream_t1341) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1341[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1343(float* out, const float* stream_t1342) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1342[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1344(float* out, const float* stream_t1343, const float* stream_t1340) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1340[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1343[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1345(float* out, const float* stream_t1309, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t1346(float* out, const float* stream_t1345) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1345[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1347(float* out, const float* stream_t1346) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1346[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1348(float* out, const float* stream_t1347, const float* stream_t1344) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1344[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1347[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1349(float* out, const float* stream_t1309, const float* ret26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret26[i]);
}

// lemma: shape 1 1
__global__ void stream_t1350(float* out, const float* stream_t1349) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1349[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1351(float* out, const float* stream_t1350) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1350[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1352(float* out, const float* stream_t1351, const float* stream_t1348) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1348[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1351[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1353(float* out, const float* stream_t1309, const float* ret27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret27[i]);
}

// lemma: shape 1 1
__global__ void stream_t1354(float* out, const float* stream_t1353) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1353[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1355(float* out, const float* stream_t1354) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1354[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1356(float* out, const float* stream_t1355, const float* stream_t1352) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1352[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1355[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1357(float* out, const float* stream_t1309, const float* ret28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret28[i]);
}

// lemma: shape 1 1
__global__ void stream_t1358(float* out, const float* stream_t1357) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1357[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1359(float* out, const float* stream_t1358) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1358[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1360(float* out, const float* stream_t1359, const float* stream_t1356) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1356[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1359[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1361(float* out, const float* stream_t1309, const float* ret29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret29[i]);
}

// lemma: shape 1 1
__global__ void stream_t1362(float* out, const float* stream_t1361) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1361[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1363(float* out, const float* stream_t1362) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1362[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1364(float* out, const float* stream_t1363, const float* stream_t1360) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1360[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1363[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret30(float* out, const float* layer_k_weight, const float* stream_t1308) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t1308[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1365(float* out, const float* stream_t1309, const float* ret30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1309[i] * ret30[i]);
}

// lemma: shape 1 1
__global__ void stream_t1366(float* out, const float* stream_t1365) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1365[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1367(float* out, const float* stream_t1366) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1366[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1368(float* out, const float* stream_t1367, const float* stream_t1364) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1364[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1367[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1369(float* out, const float* stream_t1367, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1367[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1370(float* out, const float* stream_t1369) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1369[0]);
}

// lemma: shape 1 1
__global__ void stream_t1371(float* out, const float* stream_t1363, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1363[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1372(float* out, const float* stream_t1371) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1371[0]);
}

// lemma: shape 1 1
__global__ void stream_t1373(float* out, const float* stream_t1359, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1359[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1374(float* out, const float* stream_t1373) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1373[0]);
}

// lemma: shape 1 1
__global__ void stream_t1375(float* out, const float* stream_t1355, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1355[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1376(float* out, const float* stream_t1375) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1375[0]);
}

// lemma: shape 1 1
__global__ void stream_t1377(float* out, const float* stream_t1351, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1351[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1378(float* out, const float* stream_t1377) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1377[0]);
}

// lemma: shape 1 1
__global__ void stream_t1379(float* out, const float* stream_t1347, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1347[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1380(float* out, const float* stream_t1379) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1379[0]);
}

// lemma: shape 1 1
__global__ void stream_t1381(float* out, const float* stream_t1343, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1343[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1382(float* out, const float* stream_t1381) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1381[0]);
}

// lemma: shape 1 1
__global__ void stream_t1383(float* out, const float* stream_t1339, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1339[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1384(float* out, const float* stream_t1383) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1383[0]);
}

// lemma: shape 1 1
__global__ void stream_t1385(float* out, const float* stream_t1335, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1335[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1386(float* out, const float* stream_t1385) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1385[0]);
}

// lemma: shape 1 1
__global__ void stream_t1387(float* out, const float* stream_t1331, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1331[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1388(float* out, const float* stream_t1387) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1387[0]);
}

// lemma: shape 1 1
__global__ void stream_t1389(float* out, const float* stream_t1327, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1327[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1390(float* out, const float* stream_t1389) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1389[0]);
}

// lemma: shape 1 1
__global__ void stream_t1391(float* out, const float* stream_t1323, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1323[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1392(float* out, const float* stream_t1391) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1391[0]);
}

// lemma: shape 1 1
__global__ void stream_t1393(float* out, const float* stream_t1319, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1319[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1394(float* out, const float* stream_t1393) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1393[0]);
}

// lemma: shape 1 1
__global__ void stream_t1395(float* out, const float* stream_t1315, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1315[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1396(float* out, const float* stream_t1395) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1395[0]);
}

// lemma: shape 1 1
__global__ void stream_t1397(float* out, const float* stream_t1312, const float* stream_t1368) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1312[0] - stream_t1368[0]);
}

// lemma: shape 1 1
__global__ void stream_t1398(float* out, const float* stream_t1397) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1397[0]);
}

// lemma: shape 1 1
__global__ void stream_t1399(float* out, const float* stream_t1398) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t1398[0];
}

// lemma: shape 1 1
__global__ void stream_t1400(float* out, const float* stream_t1399, const float* stream_t1396) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1399[0] + stream_t1396[0]);
}

// lemma: shape 1 1
__global__ void stream_t1401(float* out, const float* stream_t1400, const float* stream_t1394) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1400[0] + stream_t1394[0]);
}

// lemma: shape 1 1
__global__ void stream_t1402(float* out, const float* stream_t1401, const float* stream_t1392) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1401[0] + stream_t1392[0]);
}

// lemma: shape 1 1
__global__ void stream_t1403(float* out, const float* stream_t1402, const float* stream_t1390) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1402[0] + stream_t1390[0]);
}

// lemma: shape 1 1
__global__ void stream_t1404(float* out, const float* stream_t1403, const float* stream_t1388) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1403[0] + stream_t1388[0]);
}

// lemma: shape 1 1
__global__ void stream_t1405(float* out, const float* stream_t1404, const float* stream_t1386) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1404[0] + stream_t1386[0]);
}

// lemma: shape 1 1
__global__ void stream_t1406(float* out, const float* stream_t1405, const float* stream_t1384) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1405[0] + stream_t1384[0]);
}

// lemma: shape 1 1
__global__ void stream_t1407(float* out, const float* stream_t1406, const float* stream_t1382) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1406[0] + stream_t1382[0]);
}

// lemma: shape 1 1
__global__ void stream_t1408(float* out, const float* stream_t1407, const float* stream_t1380) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1407[0] + stream_t1380[0]);
}

// lemma: shape 1 1
__global__ void stream_t1409(float* out, const float* stream_t1408, const float* stream_t1378) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1408[0] + stream_t1378[0]);
}

// lemma: shape 1 1
__global__ void stream_t1410(float* out, const float* stream_t1409, const float* stream_t1376) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1409[0] + stream_t1376[0]);
}

// lemma: shape 1 1
__global__ void stream_t1411(float* out, const float* stream_t1410, const float* stream_t1374) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1410[0] + stream_t1374[0]);
}

// lemma: shape 1 1
__global__ void stream_t1412(float* out, const float* stream_t1411, const float* stream_t1372) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1411[0] + stream_t1372[0]);
}

// lemma: shape 1 1
__global__ void stream_t1413(float* out, const float* stream_t1412, const float* stream_t1370) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1412[0] + stream_t1370[0]);
}

// lemma: shape 1 1
__global__ void stream_t1414(float* out, const float* stream_t1370, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1370[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1415(float* out, const float* stream_t1414, const float* ret46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1414[0] * ret46[i]);
}

// lemma: shape 1 1
__global__ void stream_t1416(float* out, const float* stream_t1372, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1372[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1417(float* out, const float* stream_t1416, const float* ret45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1416[0] * ret45[i]);
}

// lemma: shape 1 1
__global__ void stream_t1418(float* out, const float* stream_t1374, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1374[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1419(float* out, const float* stream_t1418, const float* ret44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1418[0] * ret44[i]);
}

// lemma: shape 1 1
__global__ void stream_t1420(float* out, const float* stream_t1376, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1376[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1421(float* out, const float* stream_t1420, const float* ret43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1420[0] * ret43[i]);
}

// lemma: shape 1 1
__global__ void stream_t1422(float* out, const float* stream_t1378, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1378[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1423(float* out, const float* stream_t1422, const float* ret42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1422[0] * ret42[i]);
}

// lemma: shape 1 1
__global__ void stream_t1424(float* out, const float* stream_t1380, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1380[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1425(float* out, const float* stream_t1424, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1424[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t1426(float* out, const float* stream_t1382, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1382[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1427(float* out, const float* stream_t1426, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1426[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t1428(float* out, const float* stream_t1384, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1384[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1429(float* out, const float* stream_t1428, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1428[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t1430(float* out, const float* stream_t1386, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1386[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1431(float* out, const float* stream_t1430, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1430[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t1432(float* out, const float* stream_t1388, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1388[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1433(float* out, const float* stream_t1432, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1432[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t1434(float* out, const float* stream_t1390, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1390[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1435(float* out, const float* stream_t1434, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1434[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t1436(float* out, const float* stream_t1392, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1392[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1437(float* out, const float* stream_t1436, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1436[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t1438(float* out, const float* stream_t1394, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1394[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1439(float* out, const float* stream_t1438, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1438[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t1440(float* out, const float* stream_t1396, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1396[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1441(float* out, const float* stream_t1440, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1440[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t1442(float* out, const float* stream_t1398, const float* stream_t1413) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1398[0] / stream_t1413[0]);
}

// lemma: shape 1 3
__global__ void stream_t1443(float* out, const float* stream_t1442, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1442[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t1444(float* out, const float* stream_t1443) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t1443[i];
}

// lemma: shape 1 3
__global__ void stream_t1445(float* out, const float* stream_t1444, const float* stream_t1441) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1444[i] + stream_t1441[i]);
}

// lemma: shape 1 3
__global__ void stream_t1446(float* out, const float* stream_t1445, const float* stream_t1439) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1445[i] + stream_t1439[i]);
}

// lemma: shape 1 3
__global__ void stream_t1447(float* out, const float* stream_t1446, const float* stream_t1437) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1446[i] + stream_t1437[i]);
}

// lemma: shape 1 3
__global__ void stream_t1448(float* out, const float* stream_t1447, const float* stream_t1435) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1447[i] + stream_t1435[i]);
}

// lemma: shape 1 3
__global__ void stream_t1449(float* out, const float* stream_t1448, const float* stream_t1433) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1448[i] + stream_t1433[i]);
}

// lemma: shape 1 3
__global__ void stream_t1450(float* out, const float* stream_t1449, const float* stream_t1431) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1449[i] + stream_t1431[i]);
}

// lemma: shape 1 3
__global__ void stream_t1451(float* out, const float* stream_t1450, const float* stream_t1429) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1450[i] + stream_t1429[i]);
}

// lemma: shape 1 3
__global__ void stream_t1452(float* out, const float* stream_t1451, const float* stream_t1427) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1451[i] + stream_t1427[i]);
}

// lemma: shape 1 3
__global__ void stream_t1453(float* out, const float* stream_t1452, const float* stream_t1425) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1452[i] + stream_t1425[i]);
}

// lemma: shape 1 3
__global__ void stream_t1454(float* out, const float* stream_t1453, const float* stream_t1423) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1453[i] + stream_t1423[i]);
}

// lemma: shape 1 3
__global__ void stream_t1455(float* out, const float* stream_t1454, const float* stream_t1421) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1454[i] + stream_t1421[i]);
}

// lemma: shape 1 3
__global__ void stream_t1456(float* out, const float* stream_t1455, const float* stream_t1419) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1455[i] + stream_t1419[i]);
}

// lemma: shape 1 3
__global__ void stream_t1457(float* out, const float* stream_t1456, const float* stream_t1417) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1456[i] + stream_t1417[i]);
}

// lemma: shape 1 3
__global__ void stream_t1458(float* out, const float* stream_t1457, const float* stream_t1415) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1457[i] + stream_t1415[i]);
}

// lemma: shape 1 4
__global__ void stream_t1459(float* out, const float* layer_out_weight, const float* stream_t1458) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t1458[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t1460(float* out, const float* stream_t1302, const float* stream_t1459) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1302[i] + stream_t1459[i]);
}

// lemma: shape 1 4
__global__ void stream_t1461(float* out, const float* stream_t1460) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1460[i] * stream_t1460[i]);
}

// lemma: shape 1 1
__global__ void stream_t1462(float* out, const float* stream_t1461) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1461[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1463(float* out, const float* stream_t1462) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1462[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1464(float* out, const float* stream_t1463) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1463[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1465(float* out, const float* stream_t1464) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1464[0]);
}

// lemma: shape 1 4
__global__ void stream_t1466(float* out, const float* stream_t1460, const float* stream_t1465) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1460[i] / stream_t1465[0]);
}

// lemma: shape 1 6
__global__ void stream_t1467(float* out, const float* layer_up_weight, const float* stream_t1466) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t1466[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t1468(float* out, const float* stream_t1467) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t1467[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t1469(float* out, const float* layer_down_weight, const float* stream_t1468) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t1468[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret14(float* out, const float* stream_t1460, const float* stream_t1469) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1460[i] + stream_t1469[i]);
}

// lemma: shape 1 4
__global__ void stream_t1470(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = x[((15 * 4) + i)];
}

// lemma: shape 1 4
__global__ void stream_t1471(float* out, const float* stream_t1470) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1470[i] * stream_t1470[i]);
}

// lemma: shape 1 1
__global__ void stream_t1472(float* out, const float* stream_t1471) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1471[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1473(float* out, const float* stream_t1472) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1472[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1474(float* out, const float* stream_t1473) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1473[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1475(float* out, const float* stream_t1474) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1474[0]);
}

// lemma: shape 1 4
__global__ void stream_t1476(float* out, const float* stream_t1470, const float* stream_t1475) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1470[i] / stream_t1475[0]);
}

// lemma: shape 1 3
__global__ void ret47(float* out, const float* layer_v_weight, const float* stream_t1476) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t1476[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1477(float* out, const float* layer_q_weight, const float* stream_t1476) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_q_weight[((i * 4) + k0)] * stream_t1476[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1478(float* out, const float* stream_t1477, const float* ret16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret16[i]);
}

// lemma: shape 1 1
__global__ void stream_t1479(float* out, const float* stream_t1478) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1478[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1480(float* out, const float* stream_t1479) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1479[0] * 0.577350259f);
}

// lemma: shape 1 3
__global__ void stream_t1481(float* out, const float* stream_t1477, const float* ret17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret17[i]);
}

// lemma: shape 1 1
__global__ void stream_t1482(float* out, const float* stream_t1481) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1481[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1483(float* out, const float* stream_t1482) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1482[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1484(float* out, const float* stream_t1483, const float* stream_t1480) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1480[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1483[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1485(float* out, const float* stream_t1477, const float* ret18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret18[i]);
}

// lemma: shape 1 1
__global__ void stream_t1486(float* out, const float* stream_t1485) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1485[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1487(float* out, const float* stream_t1486) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1486[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1488(float* out, const float* stream_t1487, const float* stream_t1484) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1484[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1487[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1489(float* out, const float* stream_t1477, const float* ret19) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret19[i]);
}

// lemma: shape 1 1
__global__ void stream_t1490(float* out, const float* stream_t1489) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1489[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1491(float* out, const float* stream_t1490) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1490[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1492(float* out, const float* stream_t1491, const float* stream_t1488) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1488[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1491[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1493(float* out, const float* stream_t1477, const float* ret20) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret20[i]);
}

// lemma: shape 1 1
__global__ void stream_t1494(float* out, const float* stream_t1493) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1493[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1495(float* out, const float* stream_t1494) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1494[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1496(float* out, const float* stream_t1495, const float* stream_t1492) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1492[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1495[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1497(float* out, const float* stream_t1477, const float* ret21) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret21[i]);
}

// lemma: shape 1 1
__global__ void stream_t1498(float* out, const float* stream_t1497) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1497[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1499(float* out, const float* stream_t1498) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1498[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1500(float* out, const float* stream_t1499, const float* stream_t1496) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1496[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1499[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1501(float* out, const float* stream_t1477, const float* ret22) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret22[i]);
}

// lemma: shape 1 1
__global__ void stream_t1502(float* out, const float* stream_t1501) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1501[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1503(float* out, const float* stream_t1502) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1502[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1504(float* out, const float* stream_t1503, const float* stream_t1500) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1500[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1503[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1505(float* out, const float* stream_t1477, const float* ret23) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret23[i]);
}

// lemma: shape 1 1
__global__ void stream_t1506(float* out, const float* stream_t1505) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1505[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1507(float* out, const float* stream_t1506) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1506[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1508(float* out, const float* stream_t1507, const float* stream_t1504) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1504[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1507[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1509(float* out, const float* stream_t1477, const float* ret24) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret24[i]);
}

// lemma: shape 1 1
__global__ void stream_t1510(float* out, const float* stream_t1509) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1509[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1511(float* out, const float* stream_t1510) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1510[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1512(float* out, const float* stream_t1511, const float* stream_t1508) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1508[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1511[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1513(float* out, const float* stream_t1477, const float* ret25) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret25[i]);
}

// lemma: shape 1 1
__global__ void stream_t1514(float* out, const float* stream_t1513) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1513[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1515(float* out, const float* stream_t1514) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1514[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1516(float* out, const float* stream_t1515, const float* stream_t1512) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1512[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1515[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1517(float* out, const float* stream_t1477, const float* ret26) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret26[i]);
}

// lemma: shape 1 1
__global__ void stream_t1518(float* out, const float* stream_t1517) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1517[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1519(float* out, const float* stream_t1518) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1518[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1520(float* out, const float* stream_t1519, const float* stream_t1516) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1516[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1519[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1521(float* out, const float* stream_t1477, const float* ret27) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret27[i]);
}

// lemma: shape 1 1
__global__ void stream_t1522(float* out, const float* stream_t1521) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1521[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1523(float* out, const float* stream_t1522) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1522[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1524(float* out, const float* stream_t1523, const float* stream_t1520) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1520[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1523[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1525(float* out, const float* stream_t1477, const float* ret28) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret28[i]);
}

// lemma: shape 1 1
__global__ void stream_t1526(float* out, const float* stream_t1525) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1525[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1527(float* out, const float* stream_t1526) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1526[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1528(float* out, const float* stream_t1527, const float* stream_t1524) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1524[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1527[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1529(float* out, const float* stream_t1477, const float* ret29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret29[i]);
}

// lemma: shape 1 1
__global__ void stream_t1530(float* out, const float* stream_t1529) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1529[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1531(float* out, const float* stream_t1530) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1530[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1532(float* out, const float* stream_t1531, const float* stream_t1528) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1528[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1531[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1533(float* out, const float* stream_t1477, const float* ret30) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret30[i]);
}

// lemma: shape 1 1
__global__ void stream_t1534(float* out, const float* stream_t1533) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1533[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1535(float* out, const float* stream_t1534) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1534[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1536(float* out, const float* stream_t1535, const float* stream_t1532) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1532[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1535[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret31(float* out, const float* layer_k_weight, const float* stream_t1476) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_k_weight[((i * 4) + k0)] * stream_t1476[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void stream_t1537(float* out, const float* stream_t1477, const float* ret31) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1477[i] * ret31[i]);
}

// lemma: shape 1 1
__global__ void stream_t1538(float* out, const float* stream_t1537) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += stream_t1537[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1539(float* out, const float* stream_t1538) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1538[0] * 0.577350259f);
}

// lemma: shape 1 1
__global__ void stream_t1540(float* out, const float* stream_t1539, const float* stream_t1536) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = stream_t1536[0];
    for (int k0 = 0; k0 < 1; k0++) {
        s0 = fmaxf(s0, stream_t1539[0]);
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1541(float* out, const float* stream_t1539, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1539[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1542(float* out, const float* stream_t1541) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1541[0]);
}

// lemma: shape 1 1
__global__ void stream_t1543(float* out, const float* stream_t1535, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1535[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1544(float* out, const float* stream_t1543) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1543[0]);
}

// lemma: shape 1 1
__global__ void stream_t1545(float* out, const float* stream_t1531, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1531[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1546(float* out, const float* stream_t1545) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1545[0]);
}

// lemma: shape 1 1
__global__ void stream_t1547(float* out, const float* stream_t1527, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1527[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1548(float* out, const float* stream_t1547) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1547[0]);
}

// lemma: shape 1 1
__global__ void stream_t1549(float* out, const float* stream_t1523, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1523[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1550(float* out, const float* stream_t1549) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1549[0]);
}

// lemma: shape 1 1
__global__ void stream_t1551(float* out, const float* stream_t1519, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1519[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1552(float* out, const float* stream_t1551) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1551[0]);
}

// lemma: shape 1 1
__global__ void stream_t1553(float* out, const float* stream_t1515, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1515[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1554(float* out, const float* stream_t1553) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1553[0]);
}

// lemma: shape 1 1
__global__ void stream_t1555(float* out, const float* stream_t1511, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1511[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1556(float* out, const float* stream_t1555) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1555[0]);
}

// lemma: shape 1 1
__global__ void stream_t1557(float* out, const float* stream_t1507, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1507[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1558(float* out, const float* stream_t1557) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1557[0]);
}

// lemma: shape 1 1
__global__ void stream_t1559(float* out, const float* stream_t1503, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1503[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1560(float* out, const float* stream_t1559) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1559[0]);
}

// lemma: shape 1 1
__global__ void stream_t1561(float* out, const float* stream_t1499, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1499[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1562(float* out, const float* stream_t1561) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1561[0]);
}

// lemma: shape 1 1
__global__ void stream_t1563(float* out, const float* stream_t1495, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1495[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1564(float* out, const float* stream_t1563) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1563[0]);
}

// lemma: shape 1 1
__global__ void stream_t1565(float* out, const float* stream_t1491, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1491[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1566(float* out, const float* stream_t1565) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1565[0]);
}

// lemma: shape 1 1
__global__ void stream_t1567(float* out, const float* stream_t1487, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1487[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1568(float* out, const float* stream_t1567) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1567[0]);
}

// lemma: shape 1 1
__global__ void stream_t1569(float* out, const float* stream_t1483, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1483[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1570(float* out, const float* stream_t1569) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1569[0]);
}

// lemma: shape 1 1
__global__ void stream_t1571(float* out, const float* stream_t1480, const float* stream_t1540) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1480[0] - stream_t1540[0]);
}

// lemma: shape 1 1
__global__ void stream_t1572(float* out, const float* stream_t1571) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = expf(stream_t1571[0]);
}

// lemma: shape 1 1
__global__ void stream_t1573(float* out, const float* stream_t1572) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = stream_t1572[0];
}

// lemma: shape 1 1
__global__ void stream_t1574(float* out, const float* stream_t1573, const float* stream_t1570) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1573[0] + stream_t1570[0]);
}

// lemma: shape 1 1
__global__ void stream_t1575(float* out, const float* stream_t1574, const float* stream_t1568) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1574[0] + stream_t1568[0]);
}

// lemma: shape 1 1
__global__ void stream_t1576(float* out, const float* stream_t1575, const float* stream_t1566) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1575[0] + stream_t1566[0]);
}

// lemma: shape 1 1
__global__ void stream_t1577(float* out, const float* stream_t1576, const float* stream_t1564) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1576[0] + stream_t1564[0]);
}

// lemma: shape 1 1
__global__ void stream_t1578(float* out, const float* stream_t1577, const float* stream_t1562) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1577[0] + stream_t1562[0]);
}

// lemma: shape 1 1
__global__ void stream_t1579(float* out, const float* stream_t1578, const float* stream_t1560) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1578[0] + stream_t1560[0]);
}

// lemma: shape 1 1
__global__ void stream_t1580(float* out, const float* stream_t1579, const float* stream_t1558) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1579[0] + stream_t1558[0]);
}

// lemma: shape 1 1
__global__ void stream_t1581(float* out, const float* stream_t1580, const float* stream_t1556) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1580[0] + stream_t1556[0]);
}

// lemma: shape 1 1
__global__ void stream_t1582(float* out, const float* stream_t1581, const float* stream_t1554) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1581[0] + stream_t1554[0]);
}

// lemma: shape 1 1
__global__ void stream_t1583(float* out, const float* stream_t1582, const float* stream_t1552) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1582[0] + stream_t1552[0]);
}

// lemma: shape 1 1
__global__ void stream_t1584(float* out, const float* stream_t1583, const float* stream_t1550) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1583[0] + stream_t1550[0]);
}

// lemma: shape 1 1
__global__ void stream_t1585(float* out, const float* stream_t1584, const float* stream_t1548) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1584[0] + stream_t1548[0]);
}

// lemma: shape 1 1
__global__ void stream_t1586(float* out, const float* stream_t1585, const float* stream_t1546) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1585[0] + stream_t1546[0]);
}

// lemma: shape 1 1
__global__ void stream_t1587(float* out, const float* stream_t1586, const float* stream_t1544) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1586[0] + stream_t1544[0]);
}

// lemma: shape 1 1
__global__ void stream_t1588(float* out, const float* stream_t1587, const float* stream_t1542) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1587[0] + stream_t1542[0]);
}

// lemma: shape 1 1
__global__ void stream_t1589(float* out, const float* stream_t1542, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1542[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1590(float* out, const float* stream_t1589, const float* ret47) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1589[0] * ret47[i]);
}

// lemma: shape 1 1
__global__ void stream_t1591(float* out, const float* stream_t1544, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1544[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1592(float* out, const float* stream_t1591, const float* ret46) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1591[0] * ret46[i]);
}

// lemma: shape 1 1
__global__ void stream_t1593(float* out, const float* stream_t1546, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1546[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1594(float* out, const float* stream_t1593, const float* ret45) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1593[0] * ret45[i]);
}

// lemma: shape 1 1
__global__ void stream_t1595(float* out, const float* stream_t1548, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1548[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1596(float* out, const float* stream_t1595, const float* ret44) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1595[0] * ret44[i]);
}

// lemma: shape 1 1
__global__ void stream_t1597(float* out, const float* stream_t1550, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1550[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1598(float* out, const float* stream_t1597, const float* ret43) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1597[0] * ret43[i]);
}

// lemma: shape 1 1
__global__ void stream_t1599(float* out, const float* stream_t1552, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1552[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1600(float* out, const float* stream_t1599, const float* ret42) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1599[0] * ret42[i]);
}

// lemma: shape 1 1
__global__ void stream_t1601(float* out, const float* stream_t1554, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1554[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1602(float* out, const float* stream_t1601, const float* ret41) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1601[0] * ret41[i]);
}

// lemma: shape 1 1
__global__ void stream_t1603(float* out, const float* stream_t1556, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1556[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1604(float* out, const float* stream_t1603, const float* ret40) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1603[0] * ret40[i]);
}

// lemma: shape 1 1
__global__ void stream_t1605(float* out, const float* stream_t1558, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1558[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1606(float* out, const float* stream_t1605, const float* ret39) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1605[0] * ret39[i]);
}

// lemma: shape 1 1
__global__ void stream_t1607(float* out, const float* stream_t1560, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1560[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1608(float* out, const float* stream_t1607, const float* ret38) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1607[0] * ret38[i]);
}

// lemma: shape 1 1
__global__ void stream_t1609(float* out, const float* stream_t1562, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1562[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1610(float* out, const float* stream_t1609, const float* ret37) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1609[0] * ret37[i]);
}

// lemma: shape 1 1
__global__ void stream_t1611(float* out, const float* stream_t1564, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1564[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1612(float* out, const float* stream_t1611, const float* ret36) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1611[0] * ret36[i]);
}

// lemma: shape 1 1
__global__ void stream_t1613(float* out, const float* stream_t1566, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1566[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1614(float* out, const float* stream_t1613, const float* ret35) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1613[0] * ret35[i]);
}

// lemma: shape 1 1
__global__ void stream_t1615(float* out, const float* stream_t1568, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1568[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1616(float* out, const float* stream_t1615, const float* ret34) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1615[0] * ret34[i]);
}

// lemma: shape 1 1
__global__ void stream_t1617(float* out, const float* stream_t1570, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1570[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1618(float* out, const float* stream_t1617, const float* ret33) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1617[0] * ret33[i]);
}

// lemma: shape 1 1
__global__ void stream_t1619(float* out, const float* stream_t1572, const float* stream_t1588) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1572[0] / stream_t1588[0]);
}

// lemma: shape 1 3
__global__ void stream_t1620(float* out, const float* stream_t1619, const float* ret32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1619[0] * ret32[i]);
}

// lemma: shape 1 3
__global__ void stream_t1621(float* out, const float* stream_t1620) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = stream_t1620[i];
}

// lemma: shape 1 3
__global__ void stream_t1622(float* out, const float* stream_t1621, const float* stream_t1618) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1621[i] + stream_t1618[i]);
}

// lemma: shape 1 3
__global__ void stream_t1623(float* out, const float* stream_t1622, const float* stream_t1616) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1622[i] + stream_t1616[i]);
}

// lemma: shape 1 3
__global__ void stream_t1624(float* out, const float* stream_t1623, const float* stream_t1614) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1623[i] + stream_t1614[i]);
}

// lemma: shape 1 3
__global__ void stream_t1625(float* out, const float* stream_t1624, const float* stream_t1612) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1624[i] + stream_t1612[i]);
}

// lemma: shape 1 3
__global__ void stream_t1626(float* out, const float* stream_t1625, const float* stream_t1610) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1625[i] + stream_t1610[i]);
}

// lemma: shape 1 3
__global__ void stream_t1627(float* out, const float* stream_t1626, const float* stream_t1608) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1626[i] + stream_t1608[i]);
}

// lemma: shape 1 3
__global__ void stream_t1628(float* out, const float* stream_t1627, const float* stream_t1606) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1627[i] + stream_t1606[i]);
}

// lemma: shape 1 3
__global__ void stream_t1629(float* out, const float* stream_t1628, const float* stream_t1604) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1628[i] + stream_t1604[i]);
}

// lemma: shape 1 3
__global__ void stream_t1630(float* out, const float* stream_t1629, const float* stream_t1602) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1629[i] + stream_t1602[i]);
}

// lemma: shape 1 3
__global__ void stream_t1631(float* out, const float* stream_t1630, const float* stream_t1600) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1630[i] + stream_t1600[i]);
}

// lemma: shape 1 3
__global__ void stream_t1632(float* out, const float* stream_t1631, const float* stream_t1598) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1631[i] + stream_t1598[i]);
}

// lemma: shape 1 3
__global__ void stream_t1633(float* out, const float* stream_t1632, const float* stream_t1596) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1632[i] + stream_t1596[i]);
}

// lemma: shape 1 3
__global__ void stream_t1634(float* out, const float* stream_t1633, const float* stream_t1594) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1633[i] + stream_t1594[i]);
}

// lemma: shape 1 3
__global__ void stream_t1635(float* out, const float* stream_t1634, const float* stream_t1592) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1634[i] + stream_t1592[i]);
}

// lemma: shape 1 3
__global__ void stream_t1636(float* out, const float* stream_t1635, const float* stream_t1590) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t1635[i] + stream_t1590[i]);
}

// lemma: shape 1 4
__global__ void stream_t1637(float* out, const float* layer_out_weight, const float* stream_t1636) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (layer_out_weight[((i * 3) + k0)] * stream_t1636[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void stream_t1638(float* out, const float* stream_t1470, const float* stream_t1637) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1470[i] + stream_t1637[i]);
}

// lemma: shape 1 4
__global__ void stream_t1639(float* out, const float* stream_t1638) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1638[i] * stream_t1638[i]);
}

// lemma: shape 1 1
__global__ void stream_t1640(float* out, const float* stream_t1639) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += stream_t1639[k0];
    }
    out[i] = s0;
}

// lemma: shape 1 1
__global__ void stream_t1641(float* out, const float* stream_t1640) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1640[0] * 0.25f);
}

// lemma: shape 1 1
__global__ void stream_t1642(float* out, const float* stream_t1641) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = (stream_t1641[0] + 9.99999975e-06f);
}

// lemma: shape 1 1
__global__ void stream_t1643(float* out, const float* stream_t1642) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1) return;
    out[i] = sqrtf(stream_t1642[0]);
}

// lemma: shape 1 4
__global__ void stream_t1644(float* out, const float* stream_t1638, const float* stream_t1643) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1638[i] / stream_t1643[0]);
}

// lemma: shape 1 6
__global__ void stream_t1645(float* out, const float* layer_up_weight, const float* stream_t1644) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_up_weight[((i * 4) + k0)] * stream_t1644[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 6
__global__ void stream_t1646(float* out, const float* stream_t1645) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    out[i] = fmaxf(stream_t1645[i], 0.0f);
}

// lemma: shape 1 4
__global__ void stream_t1647(float* out, const float* layer_down_weight, const float* stream_t1646) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (layer_down_weight[((i * 6) + k0)] * stream_t1646[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 4
__global__ void ret15(float* out, const float* stream_t1638, const float* stream_t1647) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = (stream_t1638[i] + stream_t1647[i]);
}
