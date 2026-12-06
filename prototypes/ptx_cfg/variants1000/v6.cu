extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < 1000; t++) { float v = x[t*256+c]; if (t >= 0) s += v; ret[t*256+c] = s; }
}
