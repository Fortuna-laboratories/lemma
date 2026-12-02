// lemma: shape t0 6 1
// lemma: shape t3 6 1
// lemma: shape t5 6 1
// lemma: launch attention_pool grid 1 block 6
__global__ void attention_pool(float* ret, const float* x, const float* query) {
    __shared__ float t0[6];
    __shared__ float t3[6];
    __shared__ float t5[6];
    int i = threadIdx.x;

    float score = 0.00000000f;
    for (int k = 0; k < 4; k++) {
        score += x[i * 4 + k] * query[k];
    }
    t0[i] = score;
    __syncthreads();

    float peak = t0[0];
    for (int k = 0; k < 6; k++) {
        peak = fmaxf(peak, t0[k]);
    }
    t3[i] = expf(t0[i] - peak);
    __syncthreads();

    float total = 0.00000000f;
    for (int k = 0; k < 6; k++) {
        total += t3[k];
    }
    t5[i] = t3[i] / total;
    __syncthreads();

    if (i < 4) {
        float pooled = 0.00000000f;
        for (int k = 0; k < 6; k++) {
            pooled += t5[k] * x[k * 4 + i];
        }
        ret[i] = pooled;
    }
}
