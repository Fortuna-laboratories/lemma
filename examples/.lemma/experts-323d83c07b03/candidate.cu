// The mixture of experts of one Granite block over a 24-token prompt, in 5 launches.
// `chosen` holds, for every token, the numbers of the 8 experts the router picked.
//
// A token and an expert it chose read that expert alone, so 192 such pairs would read 192
// matrices. Instead every expert is applied to every token, which reads each of the 32
// matrices once, and the mixture then reads the results at the chosen experts only.
//
// Both products are tiled: a block holds a tile of each operand in shared memory, and every
// thread keeps a tile of 24 outputs of its own. A row of a tile is 32 terms and one
// float more, a second copy of the first. With rows 33 floats apart, a warp loads 32
// neighbours from memory into 32 different banks of shared memory, and later reads a
// column of the tile from 32 different banks as well.

// lemma: shape zg 2 32 16 16 24 33
// lemma: shape wg 2 32 16 16 64 33
// lemma: shape pg 2 24 32 1024

// Both halves of the hidden layer of every expert for every token: a block sums one part of the 1,024 terms
// for a tile of 24 x 64 outputs of one expert.
// lemma: launch hidden_parts grid 1024 block 64
__global__ void hidden_parts(float* pg, const float* z, const float* layer_gate_up) {
    __shared__ float zg[792];
    __shared__ float wg[2112];
    int P = blockIdx.x / 512;
    int X = blockIdx.x / 16 % 32;
    int J = blockIdx.x % 16;
    int ti = threadIdx.x / 16;
    int tj = threadIdx.x % 16;
    float c[24];
    for (int r = 0; r < 24; r++) c[r] = 0.0f;
    for (int tile = 0; tile < 16; tile++) {
        for (int e = threadIdx.x; e < 792; e += 64) zg[e] = z[(e / 33) * 1024 + P * 512 + tile * 32 + e % 33 % 32];
        for (int e = threadIdx.x; e < 2112; e += 64) wg[e] = layer_gate_up[(X * 1024 + J * 64 + e / 33) * 1024 + P * 512 + tile * 32 + e % 33 % 32];
        __syncthreads();
        for (int q = 0; q < 32; q++) {
            float x[6];
            float y[4];
            for (int a = 0; a < 6; a++) x[a] = zg[(a * 4 + ti) * 33 + q];
            for (int b = 0; b < 4; b++) y[b] = wg[(b * 16 + tj) * 33 + q];
            for (int a = 0; a < 6; a++)
                for (int b = 0; b < 4; b++) c[a * 4 + b] += y[b] * x[a];
        }
        __syncthreads();
    }
    for (int a = 0; a < 6; a++)
        for (int b = 0; b < 4; b++)
            pg[((P * 24 + a * 4 + ti) * 32 + X) * 1024 + J * 64 + b * 16 + tj] = c[a * 4 + b];
}

// lemma: shape hd 24 32 512

// Add the parts, then SiLU of the gate half times the up half, which is 512 rows further on.
// lemma: launch hidden grid 1536 block 256
__global__ void hidden(float* hd, const float* pg) {
    int o = blockIdx.x * 256 + threadIdx.x;
    int t = o / 16384;
    int e = o / 512 % 32;
    int h = o % 512;
    float g = 0.0f;
    float u = 0.0f;
    for (int p = 0; p < 2; p++) {
        g += pg[p * 786432 + (t * 32 + e) * 1024 + h];
        u += pg[p * 786432 + (t * 32 + e) * 1024 + h + 512];
    }
    hd[o] = g / (1.0f + expf(-g)) * u;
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

// lemma: shape zd 2 32 16 8 24 33
// lemma: shape wd 2 32 16 8 64 33
// lemma: shape pd 2 24 32 1024

// Back to the model width, for every expert and every token, the same way: parts of the 512 terms.
// lemma: launch widen_parts grid 1024 block 64
__global__ void widen_parts(float* pd, const float* hd, const float* layer_down) {
    __shared__ float zd[792];
    __shared__ float wd[2112];
    int P = blockIdx.x / 512;
    int X = blockIdx.x / 16 % 32;
    int J = blockIdx.x % 16;
    int ti = threadIdx.x / 16;
    int tj = threadIdx.x % 16;
    float c[24];
    for (int r = 0; r < 24; r++) c[r] = 0.0f;
    for (int tile = 0; tile < 8; tile++) {
        for (int e = threadIdx.x; e < 792; e += 64) zd[e] = hd[((e / 33) * 32 + X) * 512 + P * 256 + tile * 32 + e % 33 % 32];
        for (int e = threadIdx.x; e < 2112; e += 64) wd[e] = layer_down[(X * 1024 + J * 64 + e / 33) * 512 + P * 256 + tile * 32 + e % 33 % 32];
        __syncthreads();
        for (int q = 0; q < 32; q++) {
            float x[6];
            float y[4];
            for (int a = 0; a < 6; a++) x[a] = zd[(a * 4 + ti) * 33 + q];
            for (int b = 0; b < 4; b++) y[b] = wd[(b * 16 + tj) * 33 + q];
            for (int a = 0; a < 6; a++)
                for (int b = 0; b < 4; b++) c[a * 4 + b] += y[b] * x[a];
        }
        __syncthreads();
    }
    for (int a = 0; a < 6; a++)
        for (int b = 0; b < 4; b++)
            pd[((P * 24 + a * 4 + ti) * 32 + X) * 1024 + J * 64 + b * 16 + tj] = c[a * 4 + b];
}

// The mixture: every output adds the results of the 8 experts chosen for its token, each the
// sum of its 2 parts.
// lemma: launch mixture grid 96 block 256
__global__ void mixture(float* ret, const float* pd, const float* t14, const int* chosen, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 1024;
    int n = i % 1024;
    float total = 0.0f;
    for (int j = 0; j < 8; j++) {
        float s = 0.0f;
        for (int p = 0; p < 2; p++) s += pd[p * 786432 + (t * 32 + chosen[t * 8 + j]) * 1024 + n];
        total += t14[t * 8 + j] * s;
    }
    ret[i] = x[i] + total * 0.219999999f;
}
