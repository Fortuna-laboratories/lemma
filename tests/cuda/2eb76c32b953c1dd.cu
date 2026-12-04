__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 120) return;
    int a0 = (i / 24);
    int a1 = ((i / 3) % 8);
    int a2 = (i % 3);
    out[i] = a[(((((((a1 % 2) * 3) + a2) * 4) + (a1 / 2)) * 5) + a0)];
}

__global__ void ret(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 120) return;
    int a0 = (i / 24);
    int a1 = ((i / 3) % 8);
    int a2 = (i % 3);
    out[i] = (t0[((((a0 * 8) + a1) * 3) + a2)] + 1.0f);
}
