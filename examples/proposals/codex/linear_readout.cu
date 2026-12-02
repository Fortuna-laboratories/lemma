// lemma: launch linear_readout grid 1 block 4
__global__ void linear_readout(float* ret, const float* x, const float* weight) {
    int row = threadIdx.x;
    float score = 0.00000000f;
    for (int k = 0; k < 8; k++) {
        score += x[row * 8 + k] * weight[k];
    }
    ret[row] = score;
}
