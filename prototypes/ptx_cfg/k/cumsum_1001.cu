extern "C" __global__ void cumsum(float* ret, const float* x, int unused) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < 1001; t++) { s += x[t * 256 + c]; ret[t * 256 + c] = s; }
}
