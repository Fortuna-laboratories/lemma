// Hand-written, not the reply of an LLM: prefill for examples/transformer.py::replay at any
// number of tokens. n is the length of the sequence in the call at hand; the launcher passes it
// to the kernels that take it. Queries, keys and values are projected once per token, and row
// t attends to the first t + 1 of them. The tests read and prove this one text at several
// lengths on the CPU; it has not run on a GPU.
// lemma: size n x 1
// lemma: shape queries 2 n 8
// lemma: shape keys 2 n 8
// lemma: shape values 2 n 8
// lemma: shape mixed 2 n 8
// lemma: shape res 2 n 16
// lemma: shape hid 2 n 32

// lemma: launch project grid n block 16
__global__ void project(float* queries, float* keys, float* values, const float* x,
                        const float* layer_q_weight, const float* layer_k_weight,
                        const float* layer_v_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / 8;
    int h = i % 8;
    float ss = 0.0f;
    for (int d = 0; d < 16; d++) ss += x[row * 16 + d] * x[row * 16 + d];
    float r = sqrtf(ss * 0.0625f + 1e-5f);
    float q = 0.0f, k = 0.0f, v = 0.0f;
    for (int d = 0; d < 16; d++) {
        float z = x[row * 16 + d] / r;
        q += layer_q_weight[h * 16 + d] * z;
        k += layer_k_weight[h * 16 + d] * z;
        v += layer_v_weight[h * 16 + d] * z;
    }
    queries[i] = q;
    keys[i] = k;
    values[i] = v;
}

__device__ float score(const float* queries, const float* keys, int n, int b, int t, int j) {
    float d = 0.0f;
    for (int h = 0; h < 8; h++) d += queries[(b * n + t) * 8 + h] * keys[(b * n + j) * 8 + h];
    return d * 0.35355338f;
}

// Row t of the attention reads keys and values 0..t only.
// lemma: launch attend grid n block 16
__global__ void attend(float* mixed, const float* queries, const float* keys, const float* values, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = i / (n * 8);
    int t = (i / 8) % n;
    int h = i % 8;
    float peak = score(queries, keys, n, b, t, 0);
    for (int j = 1; j <= t; j++) peak = fmaxf(peak, score(queries, keys, n, b, t, j));
    float total = 0.0f;
    float s = 0.0f;
    for (int j = 0; j <= t; j++) {
        float e = expf(score(queries, keys, n, b, t, j) - peak);
        total += e;
        s += e * values[(b * n + j) * 8 + h];
    }
    mixed[i] = s / total;
}

// lemma: launch residual grid n block 32
__global__ void residual(float* res, const float* x, const float* mixed, const float* layer_out_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / 16;
    int d = i % 16;
    float s = 0.0f;
    for (int h = 0; h < 8; h++) s += layer_out_weight[d * 8 + h] * mixed[row * 8 + h];
    res[i] = x[i] + s;
}

// lemma: launch expand grid n block 64
__global__ void expand(float* hid, const float* res, const float* layer_up_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / 32;
    int j = i % 32;
    float ss = 0.0f;
    for (int d = 0; d < 16; d++) ss += res[row * 16 + d] * res[row * 16 + d];
    float r = sqrtf(ss * 0.0625f + 1e-5f);
    float s = 0.0f;
    for (int d = 0; d < 16; d++) s += layer_up_weight[j * 16 + d] * (res[row * 16 + d] / r);
    hid[i] = fmaxf(s, 0.0f);
}

// The rows come out token first: ret[t, b, d].
// lemma: launch output grid n block 32
__global__ void output(float* ret, const float* res, const float* hid, const float* layer_down_weight, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = i / 32;
    int b = (i / 16) % 2;
    int d = i % 16;
    float s = 0.0f;
    for (int j = 0; j < 32; j++) s += layer_down_weight[d * 32 + j] * hid[(b * n + t) * 32 + j];
    ret[i] = res[(b * n + t) * 16 + d] + s;
}
