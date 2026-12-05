extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f; int t = 0;
    while (t < 40) { s += x[t*4+c]; ret[t*4+c] = s; t++; }
}
