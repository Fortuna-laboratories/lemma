__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    int a0 = (i / 12);
    int a1 = (i % 12);
    out[i] = a[((((a0 * 3) + (a1 / 4)) * 4) + (a1 % 4))];
}

__global__ void ret(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 24) return;
    int a0 = (i / 12);
    int a1 = (i % 12);
    out[i] = (t0[((a0 * 12) + a1)] * 2.0f);
}
