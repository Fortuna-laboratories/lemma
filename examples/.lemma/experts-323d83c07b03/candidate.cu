// The mixture of experts of one Granite block over a 24-token prompt, in 4 launches.
// `chosen` holds, for every token, the numbers of the 8 experts the router picked.
//
// A token and an expert it chose read that expert alone, so 192 such pairs would read 192
// matrices. Instead every expert is applied to every token, which reads each of the 32
// matrices once, and the mixture then reads the results at the chosen experts only.

// lemma: shape pg 32 512 24 128
// lemma: shape pu 32 512 24 128
// lemma: shape hd 24 32 512

// The hidden layer of every expert for every token. One block per (expert, hidden unit),
// whose gate row and up row are read from memory once: lane r takes every 128th term of
// both for each of the 24 tokens, then 24 lanes each add the partial sums of one token.
// lemma: launch hidden grid 16384 block 128
__global__ void hidden(float* hd, const float* z, const float* layer_gate_up) {
    __shared__ float pg[3072];
    __shared__ float pu[3072];
    int e = blockIdx.x / 512;
    int h = blockIdx.x % 512;
    int r = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float sg = 0.0f;
        float su = 0.0f;
        for (int c = 0; c < 8; c++) {
            sg += layer_gate_up[(e * 1024 + h) * 1024 + c * 128 + r] * z[t * 1024 + c * 128 + r];
            su += layer_gate_up[(e * 1024 + h + 512) * 1024 + c * 128 + r] * z[t * 1024 + c * 128 + r];
        }
        pg[t * 128 + r] = sg;
        pu[t * 128 + r] = su;
    }
    __syncthreads();
    if (r < 24) {
        float g = 0.0f;
        float u = 0.0f;
        for (int p = 0; p < 128; p++) {
            g += pg[r * 128 + p];
            u += pu[r * 128 + p];
        }
        hd[(r * 32 + e) * 512 + h] = g / (1.0f + expf(-g)) * u;
    }
}

// lemma: shape t9 24 8
// lemma: shape t10 24 1
// lemma: shape t12 24 8
// lemma: shape t13 24 1
// lemma: shape t14 24 8

// The weights of the mixture, one block per token: the softmax of its 8 chosen scores.
// lemma: launch weigh grid 24 block 8
__global__ void weigh(float* t14, const float* scores, const int* chosen) {
    __shared__ float t9[8];
    __shared__ float t10[1];
    __shared__ float t12[8];
    __shared__ float t13[1];
    int t = blockIdx.x;
    int j = threadIdx.x;
    t9[j] = scores[t * 32 + chosen[t * 8 + j]];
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
    t14[t * 8 + j] = t12[j] / t13[0];
}

// lemma: shape pd 32 1024 24 128
// lemma: shape ed 24 32 1024

// Back to the model width, for every expert and every token. One block per (expert,
// output), read the same way: 4 terms to a lane for each token.
// lemma: launch widen grid 32768 block 128
__global__ void widen(float* ed, const float* hd, const float* layer_down) {
    __shared__ float pd[3072];
    int e = blockIdx.x / 1024;
    int n = blockIdx.x % 1024;
    int r = threadIdx.x;
    for (int t = 0; t < 24; t++) {
        float s = 0.0f;
        for (int c = 0; c < 4; c++) s += layer_down[(e * 1024 + n) * 512 + c * 128 + r] * hd[(t * 32 + e) * 512 + c * 128 + r];
        pd[t * 128 + r] = s;
    }
    __syncthreads();
    if (r < 24) {
        float total = 0.0f;
        for (int p = 0; p < 128; p++) total += pd[r * 128 + p];
        ed[(r * 32 + e) * 1024 + n] = total;
    }
}

// The mixture: every output adds the results of the 8 experts chosen for its token.
// lemma: launch mixture grid 96 block 256
__global__ void mixture(float* ret, const float* ed, const float* t14, const int* chosen, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 1024;
    int n = i % 1024;
    float total = 0.0f;
    for (int j = 0; j < 8; j++) total += t14[t * 8 + j] * ed[(t * 32 + chosen[t * 8 + j]) * 1024 + n];
    ret[i] = x[i] + total * 0.219999999f;
}
