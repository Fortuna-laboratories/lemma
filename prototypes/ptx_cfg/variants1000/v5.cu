extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < 1000; t += 2) { s += x[t*256+c]; ret[t*256+c] = s; s += x[t*256+256+c]; ret[t*256+256+c] = s; }
}
