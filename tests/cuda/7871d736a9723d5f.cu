__global__ void t0(float* out, const float* b, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (b[a1] / a[((a0 * 4) + a1)]);
}

__global__ void t1(float* out, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (a[((a0 * 4) + a1)] + b[a1]);
}

__global__ void t2(float* out, const float* t1, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (t1[((a0 * 4) + a1)] * a[((a0 * 4) + a1)]);
}

__global__ void ret(float* out, const float* t2, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 12) return;
    int a0 = (i / 4);
    int a1 = (i % 4);
    out[i] = (t2[((a0 * 4) + a1)] - t0[((a0 * 4) + a1)]);
}
