// Leaky integrate-and-fire neurons, one thread per neuron: the potential stays in a
// register through the loop over the steps and is stored at every step.
// lemma: size n current 0
// lemma: launch lif grid 256 block 256
__global__ void lif(float* ret, const float* current, const float* v, int n) {
    int c = blockIdx.x * 256 + threadIdx.x;
    float s = v[c];
    for (int t = 0; t < n; t++) {
        float fired = (s - 1.0f > 0.0f) ? 1.0f : 0.0f;
        s = 0.9f * s + current[t * 65536 + c] - fired;
        ret[t * 65536 + c] = s;
    }
}
