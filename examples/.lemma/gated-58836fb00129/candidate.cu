// A gated linear recurrence, one thread per channel: the state stays in a register through
// the loop over the steps and is stored at every step.
// lemma: size n x 0
// lemma: launch gated grid 256 block 256
__global__ void gated(float* ret, const float* a, const float* x, const float* h, int n) {
    int c = blockIdx.x * 256 + threadIdx.x;
    float s = h[c];
    for (int t = 0; t < n; t++) {
        s = a[t * 65536 + c] * s + x[t * 65536 + c];
        ret[t * 65536 + c] = s;
    }
}
