// lemma: launch temporal_conv grid 1 block 40
__global__ void temporal_conv(float* ret, const float* x, const float* taps) {
    int i = threadIdx.x;              // ret[b, t, c], shape 2 x 5 x 4
    int b = i / 20;
    int t = (i / 4) % 5;
    int c = i % 4;
    const float* row = x + (b * 7 + t) * 4 + c;
    ret[i] = row[0] * taps[c] + row[4] * taps[4 + c] + row[8] * taps[8 + c];
}
