__global__ void o(float* out, const float* a, const float* m, const float* b, const float* sc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4) return;
    float s0 = (sc[0] > 0.0f ? 1.0f : 0.0f);
    for (int k0 = 0; k0 < 128; k0++) {
        float s1 = b[k0];
        for (int k1 = 0; k1 < 5; k1++) {
            s1 += m[((2 * 5) + k1)];
        }
        s0 += (a[((i * 128) + k0)] * s1);
    }
    out[i] = (s0 + (i == 2 ? (-0.25f) : (1.0f / b[i])));
}
