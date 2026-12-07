// Leaky integrate-and-fire neurons, one thread per neuron: the potential stays in a
// register through the loop over the steps and is stored at every step. With __restrict__
// and the loop unrolled, the loads of the next steps are issued ahead of the stores.
// lemma: size n current 0
// lemma: launch lif grid 1024 block 64
__global__ void lif(float* __restrict__ ret, const float* __restrict__ current, const float* __restrict__ v, int n) {
    int c = blockIdx.x * 64 + threadIdx.x;
    float s = v[c];
    #pragma unroll 16
    for (int t = 0; t < n; t++) {
        float fired = (s - 1.0f > 0.0f) ? 1.0f : 0.0f;
        s = 0.9f * s + current[t * 65536 + c] - fired;
        ret[t * 65536 + c] = s;
    }
}
