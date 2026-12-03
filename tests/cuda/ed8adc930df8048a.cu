__global__ void t0(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = sqrtf(a[((a0 * 3) + a1)]);
}

__global__ void t1(float* out, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = expf(a[((a0 * 3) + a1)]);
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = logf(t1[((a0 * 3) + a1)]);
}

__global__ void t3(float* out, const float* t2, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (t2[((a0 * 3) + a1)] + t0[((a0 * 3) + a1)]);
}

__global__ void t4(float* out, const float* t3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = fmaxf(t3[((a0 * 3) + a1)], 0.0f);
}

__global__ void ret(float* out, const float* t4, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    out[i] = (t4[((a0 * 3) + a1)] / a[((a0 * 3) + a1)]);
}
