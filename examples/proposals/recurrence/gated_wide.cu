// A gated linear recurrence, one thread per channel: the state stays in a register through
// the loop over the steps and is stored at every step. With __restrict__ and the loop
// unrolled, the loads of the next steps are issued ahead of the stores.
// lemma: size n x 0
// lemma: launch gated grid 1024 block 64
__global__ void gated(float* __restrict__ ret, const float* __restrict__ a, const float* __restrict__ x, const float* __restrict__ h, int n) {
    int c = blockIdx.x * 64 + threadIdx.x;
    float s = h[c];
    #pragma unroll 16
    for (int t = 0; t < n; t++) {
        s = a[t * 65536 + c] * s + x[t * 65536 + c];
        ret[t * 65536 + c] = s;
    }
}
