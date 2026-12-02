// lemma: launch temporal_conv grid 1 block 40
__global__ void temporal_conv(float* ret, const float* taps, const float* x) {
    int i = threadIdx.x;
    int batch = i / 20;
    int pos = (i / 4) % 5;
    int ch = i % 4;

    float first = x[(batch * 7 + pos) * 4 + ch] * taps[ch];
    float second = x[(batch * 7 + (pos + 1)) * 4 + ch] * taps[4 + ch];
    float third = x[(batch * 7 + (pos + 2)) * 4 + ch] * taps[8 + ch];
    ret[i] = (first + second) + third;
}
