__global__ void t0(float* out, const int* tokens, const float* head_embedding) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = head_embedding[((tokens[a0] * 1024) + a1)];
}

__global__ void ret(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24576) return;
    int a0 = (i / 1024);
    int a1 = (i % 1024);
    out[i] = (t0[((a0 * 1024) + a1)] * 12.0f);
}
