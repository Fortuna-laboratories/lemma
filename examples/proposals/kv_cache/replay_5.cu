// Hand-written, not the reply of an LLM: prefill for examples/transformer.py::replay at x[2, 5, 16].
// The same kernels as replay_8.cu with the sizes of five tokens. Queries, keys and values
// are projected once per token, and row t attends to the first t + 1 of them. The tests
// read and prove it on the CPU; it has not run on a GPU.
// lemma: shape queries 2 5 8
// lemma: shape keys 2 5 8
// lemma: shape values 2 5 8
// lemma: shape mixed 2 5 8
// lemma: shape res 2 5 16
// lemma: shape hid 2 5 32

// lemma: launch project grid 1 block 80
__global__ void project(float* queries, float* keys, float* values, const float* x,
                        const float* layer_q_weight, const float* layer_k_weight,
                        const float* layer_v_weight) {
    int i = threadIdx.x;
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

__device__ float score(const float* queries, const float* keys, int b, int t, int j) {
    float d = 0.0f;
    for (int h = 0; h < 8; h++) d += queries[(b * 5 + t) * 8 + h] * keys[(b * 5 + j) * 8 + h];
    return d * 0.35355338f;
}

// Row t of the attention reads keys and values 0..t only.
// lemma: launch attend grid 1 block 80
__global__ void attend(float* mixed, const float* queries, const float* keys, const float* values) {
    int i = threadIdx.x;
    int b = i / 40;
    int t = (i / 8) % 5;
    int h = i % 8;
    float peak = score(queries, keys, b, t, 0);
    for (int j = 0; j < t; j++) peak = fmaxf(peak, score(queries, keys, b, t, j + 1));
    float total = 0.0f;
    for (int j = 0; j < t + 1; j++) total += expf(score(queries, keys, b, t, j) - peak);
    float s = 0.0f;
    for (int j = 0; j < t + 1; j++)
        s += expf(score(queries, keys, b, t, j) - peak) / total * values[(b * 5 + j) * 8 + h];
    mixed[i] = s;
}

// lemma: launch residual grid 1 block 160
__global__ void residual(float* res, const float* x, const float* mixed, const float* layer_out_weight) {
    int i = threadIdx.x;
    int row = i / 16;
    int d = i % 16;
    float s = 0.0f;
    for (int h = 0; h < 8; h++) s += layer_out_weight[d * 8 + h] * mixed[row * 8 + h];
    res[i] = x[i] + s;
}

// lemma: launch expand grid 2 block 160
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
// lemma: launch output grid 1 block 160
__global__ void output(float* ret, const float* res, const float* hid, const float* layer_down_weight) {
    int i = threadIdx.x;
    int t = i / 32;
    int b = (i / 16) % 2;
    int d = i % 16;
    float s = 0.0f;
    for (int j = 0; j < 32; j++) s += layer_down_weight[d * 32 + j] * hid[(b * 5 + t) * 32 + j];
    ret[i] = res[(b * 5 + t) * 16 + d] + s;
}
