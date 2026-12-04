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
__global__ void ret2(float* out, const float* layer_v_weight, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (layer_v_weight[((i * 4) + k0)] * stream_t6[k0]);
    }
    out[i] = s0;
}

// lemma: shape 1 3
__global__ void ret1(float* out, const float* layer_k_weight, const float* stream_t6) {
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
__global__ void stream_t8(float* out, const float* stream_t7, const float* ret1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t7[i] * ret1[i]);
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
__global__ void stream_t15(float* out, const float* stream_t14, const float* ret2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = (stream_t14[0] * ret2[i]);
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
