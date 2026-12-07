extern "C" __global__ void rowsum(float* ret, const float* x) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    const float* row = x + b * 784;
    float s = 0.0f;
    for (int k = 0; k < 784; k++) s += row[k];
    ret[b] = s;
}
