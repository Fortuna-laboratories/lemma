__global__ void t85(float* out, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        float v = x[((i * 4) + k0)];
        s0 += (v * v);
    }
    out[i] = sqrtf((s0 * 0.25f) + 9.99999975e-06f);
}

__global__ void t86(float* out, const float* x, const float* t85) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (x[((a1 * 4) + a0)] / t85[a1]);
}

__global__ void t87(float* out, const float* weights_v, const float* t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (weights_v[((a0 * 4) + k0)] * t86[((k0 * 3) + a1)]);
    }
    out[i] = s0;
}

__global__ void t89(float* out, const float* weights_k, const float* t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 9) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (weights_k[((a0 * 4) + k0)] * t86[((k0 * 3) + a1)]);
    }
    out[i] = s0;
}

// lemma: shape 3 2
__global__ void queries(float* out, const float* weights_q, const float* t86) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 2);
    int a1 = ((i % 2) + 1);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (weights_q[((a0 * 4) + k0)] * t86[((k0 * 3) + a1)]);
    }
    out[i] = s0;
}

// lemma: shape 2
__global__ void scores1(float* out, const float* queries, const float* t89) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (queries[(k0 * 2)] * t89[((k0 * 3) + i)]);
    }
    out[i] = (s0 * 0.577350259f);
}

// lemma: shape 3
__global__ void scores2(float* out, const float* queries, const float* t89) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        s0 += (queries[((k0 * 2) + 1)] * t89[((k0 * 3) + i)]);
    }
    out[i] = (s0 * 0.577350259f);
}

__global__ void t67(float* out, const float* scores1, const float* t87) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float a = scores1[0];
    float b = scores1[1];
    float m = a;
    for (int k0 = 0; k0 < 1; k0++) {
        m = fmaxf(m, b);
    }
    float p = expf(a - m);
    float q = expf(b - m);
    float d = (p + q);
    out[i] = ((p / d) * t87[(i * 3)]) + ((q / d) * t87[((i * 3) + 1)]);
}

__global__ void t125(float* out, const float* scores2, const float* t87) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float a = scores2[0];
    float b = scores2[1];
    float c = scores2[2];
    float m = a;
    for (int k0 = 0; k0 < 1; k0++) {
        m = fmaxf(m, b);
    }
    for (int k1 = 0; k1 < 1; k1++) {
        m = fmaxf(m, c);
    }
    float p = expf(a - m);
    float q = expf(b - m);
    float r = expf(c - m);
    float d = ((p + q) + r);
    out[i] = (((p / d) * t87[(i * 3)]) + ((q / d) * t87[((i * 3) + 1)])) + ((r / d) * t87[((i * 3) + 2)]);
}

// lemma: shape 4 3
__global__ void residual(float* out, const float* x, const float* weights_out, const float* t87, const float* t67, const float* t125) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 3; k0++) {
        float v = (a1 == 0 ? t87[(k0 * 3)] : (a1 == 1 ? t67[k0] : t125[k0]));
        s0 += (weights_out[((a0 * 3) + k0)] * v);
    }
    out[i] = (x[((a1 * 4) + a0)] + s0);
}

// lemma: shape 3
__global__ void residual_norm(float* out, const float* residual) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        float v = residual[((k0 * 3) + i)];
        s0 += (v * v);
    }
    out[i] = sqrtf((s0 * 0.25f) + 9.99999975e-06f);
}

// lemma: shape 4 3
__global__ void normalized(float* out, const float* residual, const float* residual_norm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (residual[((a0 * 3) + a1)] / residual_norm[a1]);
}

// lemma: shape 6 3
__global__ void hidden(float* out, const float* weights_up, const float* normalized) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 18) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (weights_up[((a0 * 4) + k0)] * normalized[((k0 * 3) + a1)]);
    }
    out[i] = fmaxf(s0, 0.0f);
}

__global__ void ret0(float* out, const float* residual, const float* weights_down, const float* hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (weights_down[((i * 6) + k0)] * hidden[(k0 * 3)]);
    }
    out[i] = (residual[(i * 3)] + s0);
}

__global__ void ret1(float* out, const float* residual, const float* weights_down, const float* hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (weights_down[((i * 6) + k0)] * hidden[((k0 * 3) + 1)]);
    }
    out[i] = (residual[((i * 3) + 1)] + s0);
}

__global__ void ret2(float* out, const float* residual, const float* weights_down, const float* hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 6; k0++) {
        s0 += (weights_down[((i * 6) + k0)] * hidden[((k0 * 3) + 2)]);
    }
    out[i] = (residual[((i * 3) + 2)] + s0);
}