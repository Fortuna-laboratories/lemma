__global__ void t0(float* out, const int* token, const float* head_embedding) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = head_embedding[((token[0] * 1024) + i)];
}

__global__ void ret0(float* out, const float* t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    out[i] = (t0[i] * 12.0f);
}

__global__ void ret1(float* out, const int* position, const float* positions_cos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    out[i] = positions_cos[((position[0] * 32) + i)];
}

__global__ void ret2(float* out, const int* position, const float* positions_sin) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 32) return;
    out[i] = positions_sin[((position[0] * 32) + i)];
}

__global__ void ret3(float* out, const int* position, const float* positions_causal) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = positions_causal[((position[0] * 128) + i)];
}

__global__ void t1(float* out, const int* position, const float* positions_slots) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = positions_slots[((position[0] * 128) + i)];
}

__global__ void t2(float* out, const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = t1[i];
}

__global__ void ret4(float* out, const float* t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 128) return;
    out[i] = t2[i];
}
