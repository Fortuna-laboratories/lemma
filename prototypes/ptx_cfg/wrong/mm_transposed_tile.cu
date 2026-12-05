extern "C" __global__ void mm(float* C, const float* A, const float* B) {
    __shared__ float a[256];
    __shared__ float b[256];
    int I = blockIdx.y, J = blockIdx.x;
    int row = threadIdx.x / 16, col = threadIdx.x % 16;
    float acc = 0.0f;
    for (int tile = 0; tile < 16; tile++) {
        a[threadIdx.x] = A[(I * 16 + row) * 256 + tile * 16 + row];
        b[threadIdx.x] = B[(tile * 16 + row) * 256 + J * 16 + col];
        __syncthreads();
        for (int q = 0; q < 16; q++) acc += a[row * 16 + q] * b[q * 16 + col];
        __syncthreads();
    }
    C[(I * 16 + row) * 256 + J * 16 + col] = acc;
}
