// Float comparisons and data-dependent choices, the patterns of Scacchi's backup kernel
// (backup_lane.cuh), one thread per element. nvcc 13.3 -O3 -arch=compute_120a.
#include <cfloat>

// x > y ? a : b  -> setp.gt.f32 + selp
extern "C" __global__ void select_gt(float* ret, const float* x, const float* y, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = x[i] > y[i] ? a[i] : b[i];
}

// the spike of a leaky integrate-and-fire neuron: (s - 1 > 0) ? 1 : 0
extern "C" __global__ void fire(float* ret, const float* s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = (s[i] - 1.0f > 0.0f) ? 1.0f : 0.0f;
}

// stage 2 of the backup: good ? w / max(tot, tiny) : uniform, with tot one number for all
// threads and the division done only where it is used (a branch, as in backup_lane.cuh)
extern "C" __global__ void normalise(float* ret, const float* w, const float* tot, const float* uniform) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float t = tot[0];
    const bool good = t > 0.0f;
    const float denom = fmaxf(t, FLT_MIN);
    float x = uniform[0];
    if (good) x = sqrtf(w[i]) / denom;
    ret[i] = x;
}

// the other relations, each choosing between two loaded values
extern "C" __global__ void select_lt(float* ret, const float* x, const float* y, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = x[i] < y[i] ? a[i] : b[i];
}
extern "C" __global__ void select_ge(float* ret, const float* x, const float* y, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = x[i] >= y[i] ? a[i] : b[i];
}
extern "C" __global__ void select_eq(float* ret, const float* x, const float* y, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = x[i] == y[i] ? a[i] : b[i];
}
extern "C" __global__ void select_ne(float* ret, const float* x, const float* y, const float* a, const float* b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ret[i] = x[i] != y[i] ? a[i] : b[i];
}
