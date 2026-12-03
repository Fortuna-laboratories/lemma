// Hand-written, not the reply of an LLM: one decode step, examples/transformer.py::decode_at,
// for 2 sequences and a cache of 8 rows. The key and the value of the arriving token are
// stored into the cache row at `position`, in place, and the token attends to the rows up
// to its own. The tests read and prove it on the CPU.
// lemma: update ret1 keys
// lemma: update ret2 values
// lemma: shape query 2 8
// lemma: shape mixed 2 8
// lemma: shape res 2 16
// lemma: shape hid 2 32

// lemma: launch append grid 1 block 16
__global__ void append(float* keys, float* values, float* query, const float* token, const int* position,
                       const float* layer_q_weight, const float* layer_k_weight,
                       const float* layer_v_weight) {
    int i = threadIdx.x;
    int b = i / 8;
    int h = i % 8;
    int p = position[0];
    float ss = 0.0f;
    for (int d = 0; d < 16; d++) ss += token[b * 16 + d] * token[b * 16 + d];
    float r = sqrtf(ss * 0.0625f + 1e-5f);
    float q = 0.0f, k = 0.0f, v = 0.0f;
    for (int d = 0; d < 16; d++) {
        float z = token[b * 16 + d] / r;
        q += layer_q_weight[h * 16 + d] * z;
        k += layer_k_weight[h * 16 + d] * z;
        v += layer_v_weight[h * 16 + d] * z;
    }
    query[i] = q;
    keys[(p * 2 + b) * 8 + h] = k;
    values[(p * 2 + b) * 8 + h] = v;
}

__device__ float score(const float* query, const float* keys, int b, int j) {
    float d = 0.0f;
    for (int h = 0; h < 8; h++) d += query[b * 8 + h] * keys[(j * 2 + b) * 8 + h];
    return d * 0.35355338f;
}

// The token attends to the rows up to its own, the one just stored among them.
// lemma: launch attend grid 1 block 16
__global__ void attend(float* mixed, const float* query, const float* keys, const float* values,
                       const int* position) {
    int i = threadIdx.x;
    int b = i / 8;
    int h = i % 8;
    int p = position[0];
    float peak = score(query, keys, b, 0);
    for (int j = 1; j <= p; j++) peak = fmaxf(peak, score(query, keys, b, j));
    float total = 0.0f;
    float s = 0.0f;
    for (int j = 0; j <= p; j++) {
        float e = expf(score(query, keys, b, j) - peak);
        total += e;
        s += e * values[(j * 2 + b) * 8 + h];
    }
    mixed[i] = s / total;
}

// lemma: launch residual grid 1 block 32
__global__ void residual(float* res, const float* token, const float* mixed, const float* layer_out_weight) {
    int i = threadIdx.x;
    int b = i / 16;
    int d = i % 16;
    float s = 0.0f;
    for (int h = 0; h < 8; h++) s += layer_out_weight[d * 8 + h] * mixed[b * 8 + h];
    res[i] = token[i] + s;
}

// lemma: launch expand grid 1 block 64
__global__ void expand(float* hid, const float* res, const float* layer_up_weight) {
    int i = threadIdx.x;
    int b = i / 32;
    int j = i % 32;
    float ss = 0.0f;
    for (int d = 0; d < 16; d++) ss += res[b * 16 + d] * res[b * 16 + d];
    float r = sqrtf(ss * 0.0625f + 1e-5f);
    float s = 0.0f;
    for (int d = 0; d < 16; d++) s += layer_up_weight[j * 16 + d] * (res[b * 16 + d] / r);
    hid[i] = fmaxf(s, 0.0f);
}

// lemma: launch output grid 1 block 32
__global__ void output(float* ret0, const float* res, const float* hid, const float* layer_down_weight) {
    int i = threadIdx.x;
    int b = i / 16;
    int d = i % 16;
    float s = 0.0f;
    for (int j = 0; j < 32; j++) s += layer_down_weight[d * 32 + j] * hid[b * 32 + j];
    ret0[i] = res[i] + s;
}
