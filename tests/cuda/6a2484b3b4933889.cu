__global__ void ret(float* out, const float* q, const float* k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 30) return;
    int a0 = (i / 15);
    int a1 = ((i / 5) % 3);
    int a2 = (i % 5);
    float s0 = 0.0f;
    for (int k0 = 0; k0 < 4; k0++) {
        s0 += (q[((((a0 * 3) + a1) * 4) + k0)] * k[((((a0 * 5) + a2) * 4) + k0)]);
    }
    out[i] = s0;
}
