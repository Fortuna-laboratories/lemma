extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f; int t = 0;
    while (t < 1000) { s += x[t*256+c]; ret[t*256+c] = s; t++; }
}
