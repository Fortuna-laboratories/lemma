// lemma: launch linear_readout grid 1 block 4
__global__ void linear_readout(float* ret, const float* x, const float* weight) {
    int b = threadIdx.x;
    const float* row = x + b * 8;
    float s = 0.0f;
    for (int k = 0; k < 8; k++) s += row[k] * weight[k];
    ret[b] = s;
}
