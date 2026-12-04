// lemma: shape 2
__global__ void stream_t0(float* out, const float* decay, const float* initial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * initial[i]);
}

// lemma: shape 2
__global__ void stream_t1(float* out, const float* tokens_0, const float* stream_t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_0[i] + stream_t0[i]);
}

// lemma: shape 2
__global__ void ret0(float* out, const float* gain, const float* stream_t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t1[i]);
}

// lemma: shape 2
__global__ void stream_t2(float* out, const float* decay, const float* stream_t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t1[i]);
}

// lemma: shape 2
__global__ void stream_t3(float* out, const float* tokens_1, const float* stream_t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_1[i] + stream_t2[i]);
}

// lemma: shape 2
__global__ void ret1(float* out, const float* gain, const float* stream_t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t3[i]);
}

// lemma: shape 2
__global__ void stream_t4(float* out, const float* decay, const float* stream_t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t3[i]);
}

// lemma: shape 2
__global__ void stream_t5(float* out, const float* tokens_2, const float* stream_t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_2[i] + stream_t4[i]);
}

// lemma: shape 2
__global__ void ret2(float* out, const float* gain, const float* stream_t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t5[i]);
}

// lemma: shape 2
__global__ void stream_t6(float* out, const float* decay, const float* stream_t5) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t5[i]);
}

// lemma: shape 2
__global__ void stream_t7(float* out, const float* tokens_3, const float* stream_t6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_3[i] + stream_t6[i]);
}

// lemma: shape 2
__global__ void ret3(float* out, const float* gain, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t7[i]);
}

// lemma: shape 2
__global__ void stream_t8(float* out, const float* decay, const float* stream_t7) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t7[i]);
}

// lemma: shape 2
__global__ void stream_t9(float* out, const float* tokens_4, const float* stream_t8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_4[i] + stream_t8[i]);
}

// lemma: shape 2
__global__ void ret4(float* out, const float* gain, const float* stream_t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t9[i]);
}

// lemma: shape 2
__global__ void stream_t10(float* out, const float* decay, const float* stream_t9) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t9[i]);
}

// lemma: shape 2
__global__ void stream_t11(float* out, const float* tokens_5, const float* stream_t10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_5[i] + stream_t10[i]);
}

// lemma: shape 2
__global__ void ret5(float* out, const float* gain, const float* stream_t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t11[i]);
}

// lemma: shape 2
__global__ void stream_t12(float* out, const float* decay, const float* stream_t11) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t11[i]);
}

// lemma: shape 2
__global__ void stream_t13(float* out, const float* tokens_6, const float* stream_t12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_6[i] + stream_t12[i]);
}

// lemma: shape 2
__global__ void ret6(float* out, const float* gain, const float* stream_t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t13[i]);
}

// lemma: shape 2
__global__ void stream_t14(float* out, const float* decay, const float* stream_t13) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t13[i]);
}

// lemma: shape 2
__global__ void stream_t15(float* out, const float* tokens_7, const float* stream_t14) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_7[i] + stream_t14[i]);
}

// lemma: shape 2
__global__ void ret7(float* out, const float* gain, const float* stream_t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t15[i]);
}

// lemma: shape 2
__global__ void stream_t16(float* out, const float* decay, const float* stream_t15) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t15[i]);
}

// lemma: shape 2
__global__ void stream_t17(float* out, const float* tokens_8, const float* stream_t16) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_8[i] + stream_t16[i]);
}

// lemma: shape 2
__global__ void ret8(float* out, const float* gain, const float* stream_t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * stream_t17[i]);
}

// lemma: shape 2
__global__ void stream_t18(float* out, const float* decay, const float* stream_t17) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * stream_t17[i]);
}

// lemma: shape 2
__global__ void ret10(float* out, const float* tokens_9, const float* stream_t18) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_9[i] + stream_t18[i]);
}

// lemma: shape 2
__global__ void ret9(float* out, const float* gain, const float* ret10) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * ret10[i]);
}
