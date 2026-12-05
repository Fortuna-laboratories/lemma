extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; ; t++) { if (t >= 40) break; s += x[t*4+c]; ret[t*4+c] = s; }
}
