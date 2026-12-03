__global__ void ret(float* out, const float* threadIdx_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 6) return;
    int a0 = (i / 3);
    int a1 = (i % 3);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += threadIdx_[((((a0 * 3) + a1) * 4) + k0)];
    }
    out[i] = s0;
}
