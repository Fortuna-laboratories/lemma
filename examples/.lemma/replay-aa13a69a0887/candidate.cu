// lemma: shape keys 8 2 8 8
// lemma: shape vals 8 2 8 8
// lemma: shape query 8 2 8
// lemma: shape score 8 2 8
// lemma: shape numer 8 2 8
// lemma: shape ctx 8 2 8
// lemma: shape resid 8 2 16
// lemma: shape hidden 8 2 32
// lemma: shape wu 8 2 16 4 8
// lemma: shape wd 8 2 32 4 4
// lemma: shape wo 8 2 8 16
// lemma: launch replay_cuda grid 16 block 128
__global__ void replay_cuda(float* ret, const float* x, const float* layer_v_weight, const float* layer_k_weight, const float* layer_q_weight, const float* layer_out_weight, const float* layer_up_weight, const float* layer_down_weight) {
  __shared__ float keys[64];
  __shared__ float vals[64];
  __shared__ float query[8];
  __shared__ float score[8];
  __shared__ float numer[8];
  __shared__ float ctx[8];
  __shared__ float resid[16];
  __shared__ float hidden[32];
  __shared__ float wu[512];
  __shared__ float wd[512];
  __shared__ float wo[128];
  int t = threadIdx.x;
  int e = blockIdx.x / 2;
  int b = blockIdx.x % 2;
  for (int p = 0; p < 4; p++) {
    wu[(t % 16 * 4 + p) * 8 + t / 16] = layer_up_weight[(p * 8 + t / 16) * 16 + t % 16];
    wd[(t % 32 * 4 + p) * 4 + t / 32] = layer_down_weight[(p * 4 + t / 32) * 32 + t % 32];
  }
  if (t < 64) {
    int row = t / 8;
    int h = t % 8;
    float sq = 0.0f;
    float sk = 0.0f;
    for (int k = 0; k < 16; k++) {
      float a = x[(b * 8 + row) * 16 + k];
      sq += a * a;
      sk += layer_k_weight[h * 16 + k] * a;
    }
    float norm = sqrtf(sq * 0.0625000000f + 9.99999975e-06f);
    keys[h * 8 + row] = sk / norm;
  } else {
    int row = t % 64 / 8;
    int h = t % 8;
    float sq = 0.0f;
    float sv = 0.0f;
    for (int k = 0; k < 16; k++) {
      float a = x[(b * 8 + row) * 16 + k];
      sq += a * a;
      sv += layer_v_weight[h * 16 + k] * a;
    }
    float norm = sqrtf(sq * 0.0625000000f + 9.99999975e-06f);
    vals[row * 8 + h] = sv / norm;
  }
  if (t < 8) {
    float sq = 0.0f;
    float s = 0.0f;
    for (int k = 0; k < 16; k++) {
      float a = x[(b * 8 + e) * 16 + k];
      sq += a * a;
      s += layer_q_weight[t * 16 + k] * a;
    }
    query[t] = s / sqrtf(sq * 0.0625000000f + 9.99999975e-06f);
  }
  for (int p = 0; p < 1; p++) wo[(t % 8) * 16 + t / 8] = layer_out_weight[t];
  __syncthreads();
  if (t < 8) {
    float s = 0.0f;
    for (int h = 0; h < 8; h++) s += query[h] * keys[h * 8 + t];
    score[t] = s * 0.353553385f;
  }
  __syncthreads();
  if (t < 8) {
    float m = score[0];
    for (int k = 0; k < e; k++) m = fmaxf(m, score[k + 1]);
    numer[t] = expf(score[t] - m);
  }
  __syncthreads();
  if (t < 8) {
    float s = 0.0f;
    float z = 0.0f;
    for (int k = 0; k < e + 1; k++) {
      z += numer[k];
      s += numer[k] * vals[k * 8 + t];
    }
    ctx[t] = s / z;
  }
  __syncthreads();
  if (t < 16) {
    float s = x[(b * 8 + e) * 16 + t];
    for (int k = 0; k < 8; k++) s += wo[k * 16 + t] * ctx[k];
    resid[t] = s;
  }
  __syncthreads();
  if (t < 32) {
    float ss = 0.0f;
    float s = 0.0f;
    for (int k = 0; k < 16; k++) {
      float a = resid[k];
      ss += a * a;
      s += wu[(k * 4 + t / 8) * 8 + t % 8] * a;
    }
    float norm = sqrtf(ss * 0.0625000000f + 9.99999975e-06f);
    hidden[t] = fmaxf(s / norm, 0.0f);
  }
  __syncthreads();
  if (t < 16) {
    float s = resid[t];
    for (int k = 0; k < 32; k++) s += wd[(k * 4 + t / 4) * 4 + t % 4] * hidden[k];
    ret[(e * 2 + b) * 16 + t] = s;
  }
}
