__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (a[((a0 * 3) + a1)] * (-2.0f));
}

__global__ void t1(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (t0[((a0 * 3) + a1)] + 9.99999994e-09f);
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (t1[((a0 * 3) + a1)] * (1.0f / 3.0f));
}

__global__ void ret(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (t2[((a0 * 3) + a1)] + (-0.100000001f));
}
