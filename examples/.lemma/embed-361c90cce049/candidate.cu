// The 24 prompt tokens, looked up in the embedding table and scaled.
// lemma: launch embed grid 96 block 256
__global__ void embed(float* ret, const float* head_embedding, const int* tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = head_embedding[tokens[i / 1024] * 1024 + i % 1024] * 12.0f;
}
