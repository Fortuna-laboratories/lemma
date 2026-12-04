// lemma: shape t5 2 16
// lemma: shape t6 2 8
// lemma: shape t7 2 8
// lemma: shape t8 2 8
// lemma: shape kc 16 2 8
// lemma: shape vc 16 2 8
// lemma: shape t11 16 2 1
// lemma: shape t14 16 2 1
// lemma: shape t16 16 2 1
// lemma: shape t18 2 8
// lemma: shape t20 2 16
// lemma: shape t26 2 16
// lemma: shape t28 2 32
// lemma: shape upw 16 32
// lemma: shape downw 32 16
// lemma: launch decode grid 1 block 256
__global__ void decode(float* ret0, float* ret1, float* ret2, const float* values, const float* token, const float* layer_v_weight, const int* position, const float* keys, const float* layer_k_weight, const float* layer_q_weight, const float* layer_out_weight, const float* layer_up_weight, const float* layer_down_weight) {
    __shared__ float t5[32], t6[16], t7[16], t8[16], kc[256], vc[256], t11[32], t14[32], t16[32], t18[16], t20[32], t26[32], t28[64];
    __shared__ float upw[512], downw[512];
    int i = threadIdx.x;
    int p = position[0];
    float oldk = keys[i];
    float oldv = values[i];
    for (int z = threadIdx.x; z < 512; z += blockDim.x) {
        upw[(z % 16) * 32 + z / 16] = layer_up_weight[z];
        downw[(z % 32) * 16 + z / 32] = layer_down_weight[z];
    }
    if (i < 32) {
        int b = i / 16;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) s += token[b * 16 + j] * token[b * 16 + j];
        t5[i] = token[i] / sqrtf(s * 0.0625000000f + 9.99999975e-06f);
    }
    __syncthreads();
    if (i < 16) {
        int b = i / 8;
        int h = i % 8;
        float q = 0.0f;
        float k = 0.0f;
        float v = 0.0f;
        for (int j = 0; j < 16; j++) {
            float x = t5[b * 16 + j];
            q += layer_q_weight[h * 16 + j] * x;
            k += layer_k_weight[h * 16 + j] * x;
            v += layer_v_weight[h * 16 + j] * x;
        }
        t8[i] = q;
        t7[i] = k;
        t6[i] = v;
    }
    __syncthreads();
    float k = i / 16 == p ? t7[i % 16] : oldk;
    float v = i / 16 == p ? t6[i % 16] : oldv;
    ret1[i] = k;
    ret2[i] = v;
    kc[i] = k;
    vc[i] = v;
    __syncthreads();
    if (i < 32) {
        int row = i / 2;
        int b = i % 2;
        float s = 0.0f;
        for (int h = 0; h < 8; h++) s += t8[b * 8 + h] * kc[(row * 2 + b) * 8 + h];
        t11[i] = s * 0.353553385f;
    }
    __syncthreads();
    if (i < 32) {
        int b = i % 2;
        float m = t11[b];
        for (int j = 0; j < p; j++) m = fmaxf(m, t11[(j + 1) * 2 + b]);
        t14[i] = expf(t11[i] - m);
    }
    __syncthreads();
    if (i < 32) {
        int b = i % 2;
        float d = 0.0f;
        for (int j = 0; j < p + 1; j++) d += t14[j * 2 + b];
        t16[i] = t14[i] / d;
    }
    __syncthreads();
    if (i < 16) {
        int b = i / 8;
        int h = i % 8;
        float s = 0.0f;
        for (int j = 0; j < p + 1; j++) s += t16[j * 2 + b] * vc[(j * 2 + b) * 8 + h];
        t18[i] = s;
    }
    __syncthreads();
    if (i < 32) {
        int b = i / 16;
        int h = i % 16;
        float s = 0.0f;
        for (int j = 0; j < 8; j++) s += layer_out_weight[h * 8 + j] * t18[b * 8 + j];
        t20[i] = token[i] + s;
    }
    __syncthreads();
    if (i < 32) {
        int b = i / 16;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) s += t20[b * 16 + j] * t20[b * 16 + j];
        t26[i] = t20[i] / sqrtf(s * 0.0625000000f + 9.99999975e-06f);
    }
    __syncthreads();
    if (i < 64) {
        int b = i / 32;
        int h = i % 32;
        float a = 0.0f;
        for (int j = 0; j < 16; j++) a += upw[j * 32 + h] * t26[b * 16 + j];
        t28[i] = a > 0.0f ? a : 0.0f;
    }
    __syncthreads();
    if (i < 32) {
        int b = i / 16;
        int h = i % 16;
        float s = 0.0f;
        for (int j = 0; j < 32; j++) s += downw[j * 16 + h] * t28[b * 32 + j];
        ret0[i] = t20[i] + s;
    }
}