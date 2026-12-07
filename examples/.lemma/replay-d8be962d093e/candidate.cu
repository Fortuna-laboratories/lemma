// lemma: size n x 1
// lemma: shape xn n 2 (2-(n+7)/16) (8*(1+(n+7)/16)) 16
// lemma: shape keys n 2 (2-(n+7)/16) (8*(1+(n+7)/16)) 8
// lemma: shape vals n 2 (2-(n+7)/16) (8*(1+(n+7)/16)) 8
// lemma: shape query n 2 8
// lemma: shape scores n 2 (2-(n+7)/16) (8*(1+(n+7)/16))
// lemma: shape exps n 2 (2-(n+7)/16) (8*(1+(n+7)/16))
// lemma: shape ctx n 2 8
// lemma: shape residual n 2 16
// lemma: shape hidden n 2 32
// lemma: shape wk n 2 16 8
// lemma: shape wv n 2 16 8
// lemma: shape wq n 2 16 8
// lemma: shape wo n 2 8 16
// lemma: shape wu n 2 2 16 16
// lemma: shape wd n 2 2 32 8
// lemma: launch replay grid (n*2) block 256
__global__ void replay(float* ret, const float* x, const float* layer_v_weight, const float* layer_k_weight, const float* layer_q_weight, const float* layer_out_weight, const float* layer_up_weight, const float* layer_down_weight, int n) {
    __shared__ float xn[256];
    __shared__ float keys[128];
    __shared__ float vals[128];
    __shared__ float query[8];
    __shared__ float scores[16];
    __shared__ float exps[16];
    __shared__ float ctx[8];
    __shared__ float residual[16];
    __shared__ float hidden[32];
    __shared__ float wk[128];
    __shared__ float wv[128];
    __shared__ float wq[128];
    __shared__ float wo[128];
    __shared__ float wu[512];
    __shared__ float wd[512];
    int t = threadIdx.x;
    int end = blockIdx.x / 2;
    int batch = blockIdx.x % 2;

    // Stage weights in shared memory with adjacent output channels.
    if (t < 128) {
        wk[(t % 16) * 8 + t / 16] = layer_k_weight[t];
        wv[(t % 16) * 8 + t / 16] = layer_v_weight[t];
        wq[(t % 16) * 8 + t / 16] = layer_q_weight[t];
        wo[(t % 8) * 16 + t / 8] = layer_out_weight[t];
    }
    for (int g = 0; g < 2; g++) {
        wu[g * 256 + (t % 16) * 16 + t / 16] = layer_up_weight[g * 256 + t];
    }
    for (int g = 0; g < 2; g++) {
        wd[g * 256 + (t % 32) * 8 + t / 32] = layer_down_weight[g * 256 + t];
    }
    // Pad the 16-row tile with in-bounds rows; attention only reads its prefix.
    int row = (t / 16) % n;
    float ss = 0.00000000f;
    for (int j = 0; j < 16; j++) {
        float z = x[(batch * n + row) * 16 + j];
        ss += z * z;
    }
    xn[t] = x[(batch * n + row) * 16 + t % 16] / sqrtf(ss * 0.0625000000f + 9.99999975e-06f);
    __syncthreads();
    if (t < 128) {
        int row = t / 8;
        int h = t % 8;
        float k = 0.00000000f;
        float v = 0.00000000f;
        for (int j = 0; j < 16; j++) {
            float a = xn[row * 16 + j];
            k += wk[j * 8 + h] * a;
            v += wv[j * 8 + h] * a;
        }
        keys[t] = k;
        vals[t] = v;
    }
    if (t < 8) {
        float q = 0.00000000f;
        for (int j = 0; j < 16; j++) q += wq[j * 8 + t] * xn[end * 16 + j];
        query[t] = q;
    }
    __syncthreads();
    if (t < 16) {
        float s = 0.00000000f;
        for (int j = 0; j < 8; j++) s += query[j] * keys[t * 8 + j];
        scores[t] = s * 0.353553385f;
    }
    __syncthreads();
    if (t < 16) {
        float mx = scores[0];
        for (int i = 1; i < end + 1; i++) mx = fmaxf(mx, scores[i]);
        exps[t] = expf(scores[t] - mx);
    }
    __syncthreads();
    if (t < 8) {
        float den = 0.00000000f;
        for (int i = 0; i < end + 1; i++) den += exps[i];
        float s = 0.00000000f;
        for (int i = 0; i < end + 1; i++) s += exps[i] * vals[i * 8 + t];
        ctx[t] = s / den;
    }
    __syncthreads();
    if (t < 16) {
        float s = 0.00000000f;
        for (int j = 0; j < 8; j++) s += wo[j * 16 + t] * ctx[j];
        residual[t] = x[(batch * n + end) * 16 + t] + s;
    }
    __syncthreads();
    if (t < 32) {
        float ss = 0.00000000f;
        float s = 0.00000000f;
        for (int j = 0; j < 16; j++) {
            float r = residual[j];
            ss += r * r;
            s += wu[(t / 16) * 256 + j * 16 + t % 16] * r;
        }
        hidden[t] = fmaxf(s / sqrtf(ss * 0.0625000000f + 9.99999975e-06f), 0.00000000f);
    }
    __syncthreads();
    if (t < 16) {
        float s = 0.00000000f;
        for (int j = 0; j < 32; j++) s += wd[(t / 8) * 256 + j * 8 + t % 8] * hidden[j];
        ret[(end * 2 + batch) * 16 + t] = residual[t] + s;
    }
}
