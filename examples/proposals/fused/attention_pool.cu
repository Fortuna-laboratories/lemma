// lemma: launch attention_pool grid 1 block 8
__global__ void attention_pool(float* ret, const float* x, const float* query) {
    __shared__ float score[6];
    __shared__ float weight[6];
    int t = threadIdx.x;
    if (t < 6) {
        float s = 0.0f;
        for (int k = 0; k < 4; k++) s += x[t * 4 + k] * query[k];
        score[t] = s;
    }
    __syncthreads();
    if (t < 6) {
        float m = score[0];
        for (int k = 0; k < 6; k++) m = fmaxf(m, score[k]);
        weight[t] = expf(score[t] - m);
    }
    __syncthreads();
    if (t < 4) {
        float total = 0.0f;
        for (int k = 0; k < 6; k++) total += weight[k];
        float s = 0.0f;
        for (int k = 0; k < 6; k++) s += weight[k] / total * x[k * 4 + t];
        ret[t] = s;
    }
}
