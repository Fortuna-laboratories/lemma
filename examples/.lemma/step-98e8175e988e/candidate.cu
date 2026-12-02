// lemma: shape partial 4 128 28
// lemma: shape t2 4 128
// lemma: shape t3 4 128
// lemma: shape t5 4 10
// lemma: shape t6 4 1
// lemma: shape t7 4 10
// lemma: shape t8 4 10
// lemma: shape t9 4 1
// lemma: shape t11 4 10
// lemma: shape t19 4 10
// lemma: shape t21 4 1
// lemma: shape t27 4 10
// lemma: shape t29 4 128
// lemma: launch hidden_partials grid 112 block 128
// lemma: launch network_step grid 1 block 512
// lemma: launch update_moments grid 784 block 128
// lemma: launch update_parameters grid 784 block 128

__global__ void hidden_partials(float* partial, const float* x,
                                const float* model_l1_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int sample = i / (128 * 28);
    int hidden = (i / 28) % 128;
    int c = i % 28;
    float sum = 0.00000000f;
    for (int r = 0; r < 28; r++) {
        int k = c * 28 + r;
        sum += x[(sample * 28 + c) * 28 + r] * model_l1_weight[hidden * 784 + k];
    }
    partial[(sample * 128 + hidden) * 28 + c] = sum;
}

__global__ void network_step(
    float* t3, float* t27, float* t29, float* ret,
    float* opt_b1t_new, float* opt_b2t_new,
    const float* partial, const float* model_l1_bias,
    const float* model_l2_weight, const float* model_l2_bias,
    const int* y, const float* opt_b1t, const float* opt_b2t) {
    __shared__ float t2[512];
    __shared__ float t5[40];
    __shared__ float t6[4];
    __shared__ float t7[40];
    __shared__ float t8[40];
    __shared__ float t9[4];
    __shared__ float t11[40];
    __shared__ float t19[40];
    __shared__ float t21[4];

    int i = threadIdx.x;
    int sample = i / 128;
    int hidden = i % 128;
    float sum = 0.00000000f;
    for (int c = 0; c < 28; c++) {
        sum += partial[(sample * 128 + hidden) * 28 + c];
    }
    float activation = sum + model_l1_bias[hidden];
    t2[i] = activation;
    t3[i] = fmaxf(activation, 0.00000000f);
    __syncthreads();

    if (i < 40) {
        int s = i / 10;
        int label = i % 10;
        float score = 0.00000000f;
        for (int h = 0; h < 128; h++) {
            score += t3[s * 128 + h] * model_l2_weight[label * 128 + h];
        }
        t5[i] = score + model_l2_bias[label];
        t19[i] = y[s] == label ? (-1.00000000f * 0.250000000f) : 0.00000000f;
    }
    __syncthreads();

    if (i < 4) {
        float peak = t5[i * 10];
        for (int j = 0; j < 10; j++) {
            peak = fmaxf(peak, t5[i * 10 + j]);
        }
        t6[i] = peak;
    }
    __syncthreads();

    if (i < 40) {
        float shifted = t5[i] - t6[i / 10];
        t7[i] = shifted;
        t8[i] = expf(shifted);
    }
    __syncthreads();

    if (i < 4) {
        float total = 0.00000000f;
        for (int j = 0; j < 10; j++) {
            total += t8[i * 10 + j];
        }
        float upstream = 0.00000000f;
        for (int j = 0; j < 10; j++) {
            upstream += t19[i * 10 + j] * (-1.00000000f);
        }
        t9[i] = total;
        t21[i] = upstream / total;
    }
    __syncthreads();

    if (i < 40) {
        t11[i] = t7[i] - logf(t9[i / 10]);
        t27[i] = t19[i] + t21[i / 10] * expf(t7[i]);
    }
    __syncthreads();

    float grad = 0.00000000f;
    for (int j = 0; j < 10; j++) {
        grad += t27[sample * 10 + j] * model_l2_weight[j * 128 + hidden];
    }
    t29[i] = grad * (t2[i] > 0.00000000f ? 1.00000000f : 0.00000000f);

    if (i < 1) {
        float log_likelihood = 0.00000000f;
        for (int s = 0; s < 4; s++) {
            log_likelihood += t11[s * 10 + y[s]];
        }
        ret[0] = -(log_likelihood * 0.250000000f);
        opt_b1t_new[0] = opt_b1t[0] * 0.899999976f;
        opt_b2t_new[0] = opt_b2t[0] * 0.999000013f;
    }
}

__global__ void update_moments(
    float* opt_m_0_new, float* opt_m_1_new, float* opt_m_2_new, float* opt_m_3_new,
    float* opt_v_0_new, float* opt_v_1_new, float* opt_v_2_new, float* opt_v_3_new,
    const float* opt_m_0, const float* opt_m_1, const float* opt_m_2, const float* opt_m_3,
    const float* opt_v_0, const float* opt_v_1, const float* opt_v_2, const float* opt_v_3,
    const float* x, const float* t3, const float* t27, const float* t29) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int hidden = i / 784;
    int pixel = i % 784;

    float g0 = 0.00000000f;
    for (int s = 0; s < 4; s++) {
        g0 += t29[s * 128 + hidden] * x[(s * 28 + pixel / 28) * 28 + pixel % 28];
    }
    opt_m_0_new[i] = opt_m_0[i] * 0.899999976f + g0 * 0.100000001f;
    opt_v_0_new[i] = opt_v_0[i] * 0.999000013f + (g0 * g0) * 0.00100000005f;

    if (i < 128) {
        float g1 = 0.00000000f;
        for (int s = 0; s < 4; s++) {
            g1 += t29[s * 128 + i];
        }
        opt_m_1_new[i] = opt_m_1[i] * 0.899999976f + g1 * 0.100000001f;
        opt_v_1_new[i] = opt_v_1[i] * 0.999000013f + (g1 * g1) * 0.00100000005f;
    }

    if (i < 1280) {
        int label = i / 128;
        int h = i % 128;
        float g2 = 0.00000000f;
        for (int s = 0; s < 4; s++) {
            g2 += t27[s * 10 + label] * t3[s * 128 + h];
        }
        opt_m_2_new[i] = opt_m_2[i] * 0.899999976f + g2 * 0.100000001f;
        opt_v_2_new[i] = opt_v_2[i] * 0.999000013f + (g2 * g2) * 0.00100000005f;
    }

    if (i < 10) {
        float g3 = 0.00000000f;
        for (int s = 0; s < 4; s++) {
            g3 += t27[s * 10 + i];
        }
        opt_m_3_new[i] = opt_m_3[i] * 0.899999976f + g3 * 0.100000001f;
        opt_v_3_new[i] = opt_v_3[i] * 0.999000013f + (g3 * g3) * 0.00100000005f;
    }
}

__device__ float adam_parameter(float old_value, float m, float v,
                                float correction1, float correction2) {
    float denominator = sqrtf(v / correction2) + 9.99999994e-09f;
    float direction = (m / correction1) / denominator;
    return old_value - direction * 0.00100000005f;
}

__global__ void update_parameters(
    float* model_l1_weight_new, float* model_l1_bias_new,
    float* model_l2_weight_new, float* model_l2_bias_new,
    const float* model_l1_weight, const float* model_l1_bias,
    const float* model_l2_weight, const float* model_l2_bias,
    const float* opt_m_0_new, const float* opt_m_1_new,
    const float* opt_m_2_new, const float* opt_m_3_new,
    const float* opt_v_0_new, const float* opt_v_1_new,
    const float* opt_v_2_new, const float* opt_v_3_new,
    const float* opt_b1t_new, const float* opt_b2t_new) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float correction1 = 1.00000000f - opt_b1t_new[0];
    float correction2 = 1.00000000f - opt_b2t_new[0];

    model_l1_weight_new[i] = adam_parameter(model_l1_weight[i], opt_m_0_new[i],
                                             opt_v_0_new[i], correction1, correction2);
    if (i < 128) {
        model_l1_bias_new[i] = adam_parameter(model_l1_bias[i], opt_m_1_new[i],
                                               opt_v_1_new[i], correction1, correction2);
    }
    if (i < 1280) {
        model_l2_weight_new[i] = adam_parameter(model_l2_weight[i], opt_m_2_new[i],
                                                 opt_v_2_new[i], correction1, correction2);
    }
    if (i < 10) {
        model_l2_bias_new[i] = adam_parameter(model_l2_bias[i], opt_m_3_new[i],
                                               opt_v_3_new[i], correction1, correction2);
    }
}