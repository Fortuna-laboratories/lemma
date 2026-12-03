// The mixture of experts of one Granite block for one token, in 3 launches. `chosen` holds
// the numbers of the 8 experts the router picked.

// lemma: shape pg 8 512 32
// lemma: shape pu 8 512 32
// lemma: shape t7 1 8 512

// The hidden layer of the 8 chosen experts. One block per (expert, hidden unit): its gate
// row and its up row are 512 rows apart in the matrix of that expert. Lane r takes every 32nd
// term of both, so the 32 lanes read 32 neighbouring weights at each step.
// lemma: launch hidden grid 4096 block 32
__global__ void hidden(float* t7, const float* z, const float* layer_gate_up, const int* chosen) {
    __shared__ float pg[32];
    __shared__ float pu[32];
    int j = blockIdx.x / 512;
    int h = blockIdx.x % 512;
    int r = threadIdx.x;
    float sg = 0.0f;
    float su = 0.0f;
    for (int c = 0; c < 32; c++) {
        sg += layer_gate_up[(chosen[j] * 1024 + h) * 1024 + c * 32 + r] * z[c * 32 + r];
        su += layer_gate_up[(chosen[j] * 1024 + h + 512) * 1024 + c * 32 + r] * z[c * 32 + r];
    }
    pg[r] = sg;
    pu[r] = su;
    __syncthreads();
    if (r < 1) {
        float g = 0.0f;
        float u = 0.0f;
        for (int p = 0; p < 32; p++) {
            g += pg[p];
            u += pu[p];
        }
        t7[blockIdx.x] = g / (1.0f + expf(-g)) * u;
    }
}

// lemma: shape t9 1 8
// lemma: shape t10 1 1
// lemma: shape t12 1 8
// lemma: shape t13 1 1
// lemma: shape t14 1 8

// The weights of the mixture: the softmax of the 8 chosen scores.
// lemma: launch weigh grid 1 block 8
__global__ void weigh(float* t14, const float* scores, const int* chosen) {
    __shared__ float t9[8];
    __shared__ float t10[1];
    __shared__ float t12[8];
    __shared__ float t13[1];
    int j = threadIdx.x;
    t9[j] = scores[chosen[j]];
    __syncthreads();
    if (j < 1) {
        float m = t9[0];
        for (int p = 0; p < 8; p++) m = fmaxf(m, t9[p]);
        t10[0] = m;
    }
    __syncthreads();
    t12[j] = expf(t9[j] - t10[0]);
    __syncthreads();
    if (j < 1) {
        float total = 0.0f;
        for (int p = 0; p < 8; p++) total += t12[p];
        t13[0] = total;
    }
    __syncthreads();
    t14[j] = t12[j] / t13[0];
}

// lemma: shape pd 1024 8 32
// lemma: shape pe 1024 8

// Back to the model width. One block per output: lane (j, r) takes every 32nd term of
// the row of expert j, then 8 lanes add the partial sums of one expert, and lane 0 mixes the 8.
// lemma: launch mixture grid 1024 block 256
__global__ void mixture(float* ret, const float* t7, const float* t14, const float* layer_down, const int* chosen,
                        const float* x) {
    __shared__ float pd[256];
    __shared__ float pe[8];
    int n = blockIdx.x;
    int j = threadIdx.x / 32;
    int r = threadIdx.x % 32;
    float s = 0.0f;
    for (int c = 0; c < 16; c++) s += layer_down[(chosen[j] * 1024 + n) * 512 + c * 32 + r] * t7[j * 512 + c * 32 + r];
    pd[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x < 8) {
        float e = 0.0f;
        for (int p = 0; p < 32; p++) e += pd[threadIdx.x * 32 + p];
        pe[threadIdx.x] = e;
    }
    __syncthreads();
    if (threadIdx.x < 1) {
        float total = 0.0f;
        for (int q = 0; q < 8; q++) total += t14[q] * pe[q];
        ret[n] = x[n] + total * 0.219999999f;
    }
}
