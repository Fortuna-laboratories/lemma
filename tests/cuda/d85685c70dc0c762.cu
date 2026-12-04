// lemma: shape 2
__global__ void stream_t0(float* out, const float* taps_2, const float* older) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (taps_2[i] * older[i]);
}

// lemma: shape 2
__global__ void stream_t1(float* out, const float* taps_1, const float* previous) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (taps_1[i] * previous[i]);
}

// lemma: shape 2
__global__ void stream_t2(float* out, const float* stream_t1, const float* stream_t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (stream_t1[i] + stream_t0[i]);
}

// lemma: shape 2
__global__ void stream_t3(float* out, const float* taps_0, const float* token) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (taps_0[i] * token[i]);
}

// lemma: shape 2
__global__ void ret0(float* out, const float* stream_t3, const float* stream_t2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (stream_t3[i] + stream_t2[i]);
}

// lemma: shape 2
__global__ void stream_t4(float* out, const float* taps_2, const float* previous) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (taps_2[i] * previous[i]);
}

// lemma: shape 2
__global__ void stream_t5(float* out, const float* taps_1, const float* token) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (taps_1[i] * token[i]);
}

// lemma: shape 2
__global__ void ret1(float* out, const float* stream_t5, const float* stream_t4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (stream_t5[i] + stream_t4[i]);
}

// lemma: shape 2
__global__ void ret2(float* out, const float* taps_2, const float* token) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (taps_2[i] * token[i]);
}
