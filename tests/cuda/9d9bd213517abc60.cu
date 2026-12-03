// lemma: shape 2
__global__ void stream_t0(float* out, const float* decay, const float* state) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * state[i]);
}

// lemma: shape 2
__global__ void ret1(float* out, const float* token, const float* stream_t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (token[i] + stream_t0[i]);
}

// lemma: shape 2
__global__ void ret0(float* out, const float* gain, const float* ret1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * ret1[i]);
}
