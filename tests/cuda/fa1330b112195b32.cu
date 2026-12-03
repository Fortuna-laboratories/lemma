__global__ void ret(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = a[(((((a0 % 2) * 3) + a1) * 4) + (a0 / 2))];
}
