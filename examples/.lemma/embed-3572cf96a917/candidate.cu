// The 24 prompt tokens, looked up in the embedding table.
// lemma: launch embed grid 84 block 256
__global__ void embed(float* ret, const float* head_embedding, const int* tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = head_embedding[tokens[i / 896] * 896 + i % 896];
}
