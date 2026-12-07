extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; ; t++) { if (t >= 1000) break; s += x[t*256+c]; ret[t*256+c] = s; }
}
