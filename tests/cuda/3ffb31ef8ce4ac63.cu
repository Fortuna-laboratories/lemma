__global__ void ret(float* out, const int* y, const float* a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    out[i] = a[((i * 5) + y[i])];
}
