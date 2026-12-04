// Running totals of the rows of x, one thread for each channel. The thread carries its
// total through the loop over the rows and stores it at every row: n additions for a
// channel, where a sum for each row would take n * (n + 1) / 2.
// lemma: size n x 0
// lemma: launch cumsum grid 1 block 3
__global__ void cumsum(float* ret, const float* x, int n) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < n; t++) {
        s += x[t * 3 + c];
        ret[t * 3 + c] = s;
    }
}
