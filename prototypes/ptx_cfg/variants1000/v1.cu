extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f; int i = c;
    for (int t = 0; t < 1000; t++) { s += x[i]; ret[i] = s; i += 256; }
}
