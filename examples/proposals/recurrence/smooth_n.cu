// A running filter over the rows of x, one thread for each channel: the thread carries
// the state through the loop over the rows and stores it at every row.
// lemma: size n x 0
// lemma: launch smooth grid 1 block 3
__global__ void smooth(float* ret, const float* x, const float* state, int n) {
    int c = threadIdx.x;
    float s = state[c];
    for (int t = 0; t < n; t++) {
        s = 0.5f * s + x[t * 3 + c];
        ret[t * 3 + c] = s;
    }
}
