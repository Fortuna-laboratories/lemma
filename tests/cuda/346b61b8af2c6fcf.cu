__global__ void ret(float* out, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 60) return;
    int a0 = (i / 20);
    int a1 = ((i / 4) % 5);
    int a2 = (i % 4);
    out[i] = (a[((a0 * 4) + a2)] + b[a1]);
}
