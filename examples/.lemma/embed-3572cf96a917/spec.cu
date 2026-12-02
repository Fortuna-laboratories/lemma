__global__ void ret(float* out, const int* tokens, const float* head_embedding) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 21504) return;
    int a0 = (i / 896);
    int a1 = (i % 896);
    out[i] = head_embedding[((tokens[a0] * 896) + a1)];
}
