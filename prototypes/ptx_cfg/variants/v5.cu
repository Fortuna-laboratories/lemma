extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < 40; t += 2) { s += x[t*4+c]; ret[t*4+c] = s; s += x[t*4+4+c]; ret[t*4+4+c] = s; }
}
