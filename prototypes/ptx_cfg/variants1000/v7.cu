extern "C" __global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    float s = 0.0f;
    for (int b = 0; b < 125; b++) for (int r = 0; r < 8; r++) { s += x[(b*8+r)*256+c]; ret[(b*8+r)*256+c] = s; }
}
