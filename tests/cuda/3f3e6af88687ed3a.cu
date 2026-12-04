// lemma: shape 2
__global__ void stream_t0(float* out, const float* decay, const float* initial) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (decay[i] * initial[i]);
}

// lemma: shape 2
__global__ void ret1(float* out, const float* tokens_0, const float* stream_t0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (tokens_0[i] + stream_t0[i]);
}

// lemma: shape 2
__global__ void ret0(float* out, const float* gain, const float* ret1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = (gain[i] * ret1[i]);
}
