// One query, one head, 10,000 cached tokens, 64 channels.
__device__ float score(const float* query, const float* keys, int row) {
    float dot = 0.0f;
    for (int d = 0; d < 64; d++) {
        dot += query[d] * keys[row * 64 + d];
    }
    return dot * 0.125f;
}

// lemma: launch attend grid 1 block 64
__global__ void attend(float* context, const float* query, const float* keys, const float* values) {
    int channel = threadIdx.x;
    float peak = score(query, keys, 0);
    for (int r = 0; r < 9999; r++) {
        peak = fmaxf(peak, score(query, keys, r + 1));
    }
    float total = 0.0f;
    float weighted = 0.0f;
    for (int r = 0; r < 10000; r++) {
        float weight = expf(score(query, keys, r) - peak);
        total += weight;
        weighted += weight * values[r * 64 + channel];
    }
    context[channel] = weighted / total;
}
