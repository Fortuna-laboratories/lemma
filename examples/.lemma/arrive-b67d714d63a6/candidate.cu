// The arriving token and its position, looked up in one launch.
// lemma: launch lookup grid 1 block 1024
__global__ void lookup(float* ret0, float* ret1, float* ret2, float* ret3, float* ret4,
                       const float* head_embedding, const int* token,
                       const float* positions_cos, const float* positions_sin,
                       const float* positions_causal, const float* positions_slots, const int* position) {
    int i = threadIdx.x;
    ret0[i] = head_embedding[token[0] * 1024 + i] * 12.0f;
    if (i < 32) {
        ret1[i] = positions_cos[position[0] * 32 + i];
        ret2[i] = positions_sin[position[0] * 32 + i];
    }
    if (i < 128) {
        ret3[i] = positions_causal[position[0] * 128 + i];
        ret4[i] = positions_slots[position[0] * 128 + i];
    }
}
