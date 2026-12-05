// lemma: shape t1 1 8 14 14
// lemma: shape t5 1 8 12 12
// lemma: shape t8 1 8 10 10
// lemma: shape t12 1 8 8 8
// lemma: shape t15 1 8 6 6
// lemma: shape t17 1 8 6
// lemma: shape t19 1 8
// lemma: launch stem_relu grid 49 block 32
// lemma: launch first_conv grid 36 block 32
// lemma: launch first_skip grid 25 block 32
// lemma: launch second_conv grid 16 block 32
// lemma: launch finish grid 1 block 288

__device__ float conv8(const float* input, const float* weight,
                       int width, int oc, int y, int x) {
    float sum = 0.0f;
    for (int ic = 0; ic < 8; ic++) {
        float plane = 0.0f;
        for (int dy = 0; dy < 3; dy++) {
            float row = 0.0f;
            for (int dx = 0; dx < 3; dx++) {
                row += input[(ic * width + (y + dy)) * width + (x + dx)]
                     * weight[((oc * 8 + ic) * 3 + dy) * 3 + dx];
            }
            plane += row;
        }
        sum += plane;
    }
    return sum;
}

__global__ void stem_relu(float* t1, const float* x, const float* stem) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = i / 196;
    int y = (i / 14) % 14;
    int col = i % 14;
    float sum = 0.0f;
    for (int ic = 0; ic < 3; ic++) {
        float plane = 0.0f;
        for (int dy = 0; dy < 3; dy++) {
            float row = 0.0f;
            for (int dx = 0; dx < 3; dx++) {
                row += x[(ic * 16 + (y + dy)) * 16 + (col + dx)]
                     * stem[((oc * 3 + ic) * 3 + dy) * 3 + dx];
            }
            plane += row;
        }
        sum += plane;
    }
    t1[i] = fmaxf(sum, 0.0f);
}

__global__ void first_conv(float* t5, const float* t1, const float* a1_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = conv8(t1, a1_, 14, i / 144, (i / 12) % 12, i % 12);
    t5[i] = fmaxf(sum, 0.0f);
}

__global__ void first_skip(float* t8, const float* t5, const float* a2_,
                           const float* t1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = i / 100;
    int y = (i / 10) % 10;
    int x = i % 10;
    float sum = conv8(t5, a2_, 12, oc, y, x);
    t8[i] = fmaxf(sum + t1[(oc * 14 + (y + 2)) * 14 + (x + 2)], 0.0f);
}

__global__ void second_conv(float* t12, const float* t8, const float* b1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = conv8(t8, b1, 10, i / 64, (i / 8) % 8, i % 8);
    t12[i] = fmaxf(sum, 0.0f);
}

__global__ void finish(float* ret, const float* t12, const float* b2,
                       const float* t8, const float* head, const float* bias) {
    __shared__ float t15[288];
    __shared__ float t17[48];
    __shared__ float t19[8];
    int i = threadIdx.x;
    int oc = i / 36;
    int y = (i / 6) % 6;
    int x = i % 6;
    float sum = conv8(t12, b2, 8, oc, y, x);
    t15[i] = fmaxf(sum + t8[(oc * 10 + (y + 2)) * 10 + (x + 2)], 0.0f);
    __syncthreads();

    if (i < 48) {
        float row = 0.0f;
        for (int col = 0; col < 6; col++) {
            row += t15[i * 6 + col];
        }
        t17[i] = row * (1.0f / 6.0f);
    }
    __syncthreads();

    if (i < 8) {
        float plane = 0.0f;
        for (int r = 0; r < 6; r++) {
            plane += t17[i * 6 + r];
        }
        t19[i] = plane * (1.0f / 6.0f);
    }
    __syncthreads();

    if (i < 10) {
        float score = 0.0f;
        for (int c = 0; c < 8; c++) {
            score += t19[c] * head[c * 10 + i];
        }
        ret[i] = score + bias[i];
    }
}
