extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f; const float* p = x + c; float* q = ret + c;
    for (int t = 0; t < 1000; t++) { s += *p; *q = s; p += 256; q += 256; }
}
