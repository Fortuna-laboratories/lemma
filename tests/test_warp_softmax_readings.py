"""The readings that PyTorch's softmax_warp_forward needed, as classes of kernels (test_production_torch_softmax holds
the kernel itself).

Each class is a construct the reader gives a meaning to, with kernels of its own that are not that kernel:
  * a warp whose lanes keep several elements of several rows (shapes, rows a block, 1 to 8 elements a lane), with
    the shuffles through a `__device__` function with default arguments, the maximum and the sum as functors,
    `std::numeric_limits<float>::infinity()`, `std::exp`, `warpSize` and a `dim3` block;
  * butterflies that count with `/= 2`, `-= 1`, `!=` and `>=`;
  * `break` in a loop that runs one iteration at a time;
  * 2-D arrays of a thread, with every index held to its own axis; constexpr locals;
  * a float branch on a positive number against 0, and the NaN of the arm that is not taken;
  * integer conditional expressions; a `const bool*` that starts as nullptr and is moved.
Each is proved as written and with variants that compute the same; every mutant (one token or one line away) is
refused where and why asserted, or not proved. All sources compile under NVRTC.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"

SOFTMAX_SPEC = """import lemma as lm
import lemma.nn.functional as F


@lm.compile
def softmax(src):
    return F.softmax(src, -1)


softmax(lm.rand({rows}, {cols}))
"""
ROWSUM_SPEC = """import lemma as lm


@lm.compile
def rowsum(x):
    return x.sum(-1)


rowsum(lm.rand({rows}, {cols}))
"""

# --- a warp for each WARP_BATCH rows, a lane holding COLS / 32 elements of each
WARP_SOFTMAX = """// lemma: shape src ROWS COLS
// lemma: shape ret ROWS COLS
// lemma: launch softmax_warp_forward grid GRID block dim3(32, BY, 1)
#include <cuda/std/limits>
namespace std { using namespace ::cuda::std; using ::exp; }

__device__ __forceinline__ float WARP_SHFL_XOR(float value, int laneMask, int width = warpSize, unsigned int mask = 0xffffffff)
{
    return __shfl_xor_sync(mask, value, laneMask, width);
}
struct Add_float {
  __device__ __forceinline__ float operator()(float a, float b) const { return a + b; }
};
struct Max_float {
  __device__ __forceinline__ float operator()(float a, float b) const { return a < b ? b : a; }
};
__device__ __forceinline__ void warp_reduce_Max(float* sum) {
    Max_float r;
    #pragma unroll
    for (int offset = 32 / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0;  i < BATCH;  ++i) {
            float b = WARP_SHFL_XOR(sum[i], offset, 32);
            sum[i] = r(sum[i], b);
        }
    }
}
__device__ __forceinline__ void warp_reduce_Add(float* sum) {
    Add_float r;
    #pragma unroll
    for (int offset = 32 / 2; offset > 0; offset /= 2) {
        #pragma unroll
        for (int i = 0;  i < BATCH;  ++i) {
            float b = WARP_SHFL_XOR(sum[i], offset, 32);
            sum[i] = r(sum[i], b);
        }
    }
}
__global__ void softmax_warp_forward(float *ret, const float *src)
{
    const int batch_size = ROWS;
    const int stride = COLS;
    const int element_count = COLS;
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_ITERATIONS = COLS / WARP_SIZE;
    constexpr int WARP_BATCH = BATCH;

    int first_batch = (blockDim.y * blockIdx.x + threadIdx.y) * WARP_BATCH;
    int local_batches = batch_size - first_batch;
    if (local_batches > WARP_BATCH)
        local_batches = WARP_BATCH;
    int local_idx = threadIdx.x;
    int idx_offset = first_batch * stride + local_idx;
    src += idx_offset;
    ret += idx_offset;

    float elements[WARP_BATCH][WARP_ITERATIONS];
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        int batch_element_count = (i >= local_batches) ? 0 : element_count;
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            int element_index = local_idx + it * WARP_SIZE;
            if (element_index < batch_element_count) {
                elements[i][it] = src[i*element_count+it*WARP_SIZE];
            } else {
                elements[i][it] = -std::numeric_limits<float>::infinity();
            }
        }
    }
    float max_value[WARP_BATCH];
    #pragma unroll
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        max_value[i] = elements[i][0];
        #pragma unroll
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            max_value[i] = max_value[i] > elements[i][it] ? max_value[i] : elements[i][it];
        }
    }
    warp_reduce_Max(max_value);

    float sum[WARP_BATCH] { 0.0f };
    #pragma unroll
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        #pragma unroll
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            elements[i][it] = std::exp(elements[i][it] - max_value[i]);
            sum[i] += elements[i][it];
        }
    }
    warp_reduce_Add(sum);

    #pragma unroll
    for (int i = 0;  i < WARP_BATCH;  ++i) {
        if (i >= local_batches)
            break;
        #pragma unroll
        for (int it = 0;  it < WARP_ITERATIONS;  ++it) {
            int element_index = local_idx + it * WARP_SIZE;
            if (element_index < element_count) {
                if (sum[i] == 0) {
                    ret[i*element_count+it*WARP_SIZE] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    ret[i*element_count+it*WARP_SIZE] = elements[i][it] / sum[i];
                }
            } else {
                break;
            }
        }
    }
}
"""


def warp_softmax(rows, cols, by, batch):
    """The kernel for `rows` rows of `cols` (a multiple of 32) a warp for `batch` rows, `by` warps a block."""
    grid = (rows + by * batch - 1) // (by * batch)
    assert grid * by * batch == rows
    text = WARP_SOFTMAX
    for k, v in (("GRID", grid), ("BY", by), ("BATCH", batch), ("ROWS", rows), ("COLS", cols)):
        text = text.replace(k, str(v))
    return text


# --- a butterfly of one warp for each row of 32, written as a loop with the step of each class
ROWSUM = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
  if (lane == 0) ret[w] = v;
}
"""
BUTTERFLY = "for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);"
SHUFFLE = "v += __shfl_xor_sync(0xffffffff, v, m);"


def butterfly(loop, shuffle=SHUFFLE):
    return ("rowsum6", BUTTERFLY, loop + " " + shuffle)


# --- a loop that stops at its break, over a row of 5 held in a row of 8 iterations
PREFIX = """// lemma: launch pre grid 1 block 8
__global__ void pre(float* ret, const float* x) {
  int t = threadIdx.x;
  float s = 0.0f;
  for (int j = 0; j < 8; j++) {
    if (j >= 5) break;
    s += x[t * 5 + j];
  }
  ret[t] = s;
}
"""
BREAK = "if (j >= 5) break;"

# --- a tile of 2 x 4 in registers
TILE = """// lemma: launch tile grid 1 block 4
__global__ void tile(float* ret, const float* x) {
  int t = threadIdx.x;
  constexpr int R = 2;
  constexpr int C = 4;
  float a[R][C];
  #pragma unroll
  for (int i = 0; i < R; i++)
    #pragma unroll
    for (int j = 0; j < C; j++)
      a[i][j] = x[t * R * C + i * C + j];
  float s[R] { 0.0f };
  #pragma unroll
  for (int i = 0; i < R; i++)
    #pragma unroll
    for (int j = 0; j < C; j++)
      s[i] += a[i][j];
  ret[t] = s[0] + s[1];
}
"""
READ = "      a[i][j] = x[t * R * C + i * C + j];"
SUMS = "  #pragma unroll\n  for (int i = 0; i < R; i++)\n    #pragma unroll\n    for (int j = 0; j < C; j++)\n      s[i] += a[i][j];"

# --- a softmax of one thread for each row, the quotient guarded by its sum
GUARDED = """// lemma: launch sm grid 1 block 6
#include <cuda/std/limits>
namespace std { using namespace ::cuda::std; using ::exp; }
__global__ void sm(float* ret, const float* src) {
  int r = threadIdx.x;
  float m = -std::numeric_limits<float>::infinity();
  for (int c = 0; c < 8; c++) m = max(m, src[r * 8 + c]);
  float s = 0.0f;
  for (int c = 0; c < 8; c++) s += std::exp(src[r * 8 + c] - m);
  for (int c = 0; c < 8; c++) {
    float e = std::exp(src[r * 8 + c] - m);
    if (s == 0) {
      ret[r * 8 + c] = std::numeric_limits<float>::quiet_NaN();
    } else {
      ret[r * 8 + c] = e / s;
    }
  }
}
"""
GUARD = "    if (s == 0) {\n      ret[r * 8 + c] = std::numeric_limits<float>::quiet_NaN();\n    } else {\n      ret[r * 8 + c] = e / s;\n    }"
STORE = "ret[r * 8 + c] = e / s;"
GUARD_NE = "    if (s != 0) {\n      ret[r * 8 + c] = e / s;\n    } else {\n      ret[r * 8 + c] = std::numeric_limits<float>::quiet_NaN();\n    }"
NAN = "ret[r * 8 + c] = std::numeric_limits<float>::quiet_NaN();"
START = "float m = -std::numeric_limits<float>::infinity();"

# --- a copy through a pointer that starts as null and is moved (a mask that is never read), integers by `?:`
POINTER = """// lemma: launch cp grid 1 block 16
__global__ void cp(float* ret, const float* x) {
  int t = threadIdx.x;
  const bool* mask = nullptr;
  mask += t;
  constexpr int N = 4;
  int k = N > 2 ? 3 : 5;
  ret[t] = x[t] * k;
}
"""
COPY_SPEC = """import lemma as lm


@lm.compile
def cp(x):
    return x * 3.0


cp(lm.rand(16))
"""


# --- a default argument, function objects, a pointer parameter moved on
X4_SPEC = ROWSUM_SPEC.replace("def rowsum(x):\n    return x.sum(-1)", "def sc(x):\n    return x * 4.0").replace(
    "rowsum(lm.rand({rows}, {cols}))", "sc(lm.rand(16))")
DEFAULTS = """// lemma: launch sc grid 1 block 16
__device__ float scale(float x, int n = 4) { return x * n; }
__global__ void sc(float* ret, const float* x) {
  int t = threadIdx.x;
  ret[t] = scale(x[t]);
}
"""
FMA_SPEC = ROWSUM_SPEC.replace("def rowsum(x):\n    return x.sum(-1)", "def fm(x):\n    return x * x + 1.0").replace(
    "rowsum(lm.rand({rows}, {cols}))", "fm(lm.rand(16))")
FUNCTORS = """// lemma: launch fm grid 1 block 16
struct Mul { __device__ float operator()(float a, float b) const { return a * b; } };
struct Add { __device__ float operator()(float a, float b) const { return a + b; } };
__device__ float fma2(float a, float b, float c) {
  Mul m;
  Add s;
  return s(m(a, b), c);
}
__global__ void fm(float* ret, const float* x) {
  int t = threadIdx.x;
  ret[t] = fma2(x[t], x[t], 1.0f);
}
"""
BUMP_SPEC = ROWSUM_SPEC.replace("def rowsum(x):\n    return x.sum(-1)", "def sh(x):\n    return x[4:]").replace(
    "rowsum(lm.rand({rows}, {cols}))", "sh(lm.rand(20))")
BUMPED_SPEC = ROWSUM_SPEC.replace(
    "def rowsum(x):\n    return x.sum(-1)", "def sh(x):\n    return x[:16] * 0.0 + (x[1] + x[2] + x[3] + x[4])").replace(
    "rowsum(lm.rand({rows}, {cols}))", "sh(lm.rand(20))")
BUMPED_WRONG_SPEC = BUMPED_SPEC.replace("(x[1] + x[2] + x[3] + x[4])", "(x[1] + x[1] + x[1] + x[1])")


def bump(body):
    return f"// lemma: launch sh grid 1 block 16\n__global__ void sh(float* ret, const float* x) {{\n  int t = threadIdx.x;\n{body}\n}}\n"


BUMP = bump("  x += 4;\n  ret[t] = x[t];")
BUMP_IN_SUM = bump("  float s = 0.0f;\n  for (int j = 0; j < 4; j++) { x += 1; s += x[0]; }\n  ret[t] = s;")

# the kernel -> (its spec, its name, its text)
KERNELS = {
    "warp 24 x 128": (SOFTMAX_SPEC.format(rows=24, cols=128), "softmax", warp_softmax(24, 128, 4, 2)),
    "warp 8 x 256, a row a warp": (SOFTMAX_SPEC.format(rows=8, cols=256), "softmax", warp_softmax(8, 256, 4, 1)),
    "warp 16 x 32, an element a lane": (SOFTMAX_SPEC.format(rows=16, cols=32), "softmax", warp_softmax(16, 32, 4, 2)),
    "warp 16 x 128, 8 warps a block": (SOFTMAX_SPEC.format(rows=16, cols=128), "softmax", warp_softmax(16, 128, 8, 2)),
    "warp 16 x 64": (SOFTMAX_SPEC.format(rows=16, cols=64), "softmax", warp_softmax(16, 64, 4, 2)),
    "rowsum6": (ROWSUM_SPEC.format(rows=6, cols=32), "rowsum", ROWSUM),
    "prefix": (ROWSUM_SPEC.format(rows=8, cols=5), "rowsum", PREFIX),
    "tile": (ROWSUM_SPEC.format(rows=4, cols=8), "rowsum", TILE),
    "guarded": (SOFTMAX_SPEC.format(rows=6, cols=8), "softmax", GUARDED),
    "pointer": (COPY_SPEC, "cp", POINTER),
    "defaults": (X4_SPEC.format(), "sc", DEFAULTS),
    "functors": (FMA_SPEC.format(), "fm", FUNCTORS),
    "bump": (BUMP_SPEC.format(), "sh", BUMP),
    "bump in a sum": (BUMPED_SPEC.format(), "sh", BUMP_IN_SUM),
    "bump in a sum, a wrong spec": (BUMPED_WRONG_SPEC.format(), "sh", BUMP_IN_SUM),
}


# every variant that computes the same: name -> (kernel, text, text in its place)
EQUIVALENTS = {
    # the butterfly counts down by halving, by one, by `!=`, with `>=`; its masks are 16..1 in any order, or the
    # independent 17, 8, 4, 2, 1 (every lane still meets every lane once)
    "butterfly: m = 16; m > 0; m /= 2": butterfly("for (int m = 16; m > 0; m /= 2)"),
    "butterfly: m = 16; m >= 1; m /= 2": butterfly("for (int m = 16; m >= 1; m /= 2)"),
    "butterfly: m != 32; m *= 2": butterfly("for (int m = 1; m != 32; m *= 2)"),
    "butterfly: m <= 16; m *= 2": butterfly("for (int m = 1; m <= 16; m *= 2)"),
    "butterfly: k = 5; k > 0; k -= 1": butterfly("for (int k = 5; k > 0; k -= 1)",
                                                "v += __shfl_xor_sync(0xffffffff, v, 1 << (k - 1));"),
    "butterfly: the masks 17, 8, 4, 2, 1": butterfly("for (int m = 16; m > 0; m /= 2)",
                                                    "v += __shfl_xor_sync(0xffffffff, v, m == 16 ? 17 : m);"),
    # a break that is decided: the condition spelled in other ways and put in other places
    "break: j == 5": ("prefix", BREAK, "if (j == 5) break;"),
    "break: 5 <= j": ("prefix", BREAK, "if (5 <= j) break;"),
    "break: j > 4": ("prefix", BREAK, "if (j > 4) break;"),
    "break: in a block": ("prefix", BREAK, "if (j >= 5) { break; }"),
    "break: in an else": ("prefix", BREAK + "\n    s += x[t * 5 + j];",
                          "if (j < 5) { s += x[t * 5 + j]; } else { break; }"),
    "break: after the sum": ("prefix", BREAK + "\n    s += x[t * 5 + j];", "s += x[t * 5 + j];\n    if (j == 4) break;"),
    "break: in the loop of an inner row": ("prefix", "  for (int j = 0; j < 8; j++) {\n    if (j >= 5) break;\n    s += x[t * 5 + j];\n  }",
                                           "  for (int j = 0; j < 8; j++) {\n    for (int u = 0; u < 3; u++) { if (u >= 1) break; s += 0.0f; }\n"
                                           "    if (j >= 5) break;\n    s += x[t * 5 + j];\n  }"),
    "break: not reached": ("prefix", "j < 8;", "j < 5;"),
    "break: one more, not reached": ("prefix", BREAK, BREAK + "\n    if (j >= 7) break;"),
    # arrays of two dimensions: constexpr sizes written as numbers, the list in full, the other order of the sums
    "tile: the sizes are numbers": ("tile", "float a[R][C];", "float a[2][4];"),
    "layout: sizeof(float) as the bound": ("tile", "constexpr int C = 4;", "constexpr int C = 16 / sizeof(float);"),
    "layout: sizeof(int) and alignof(float)": ("tile", "constexpr int C = 4;", "constexpr int C = 16 / sizeof(int) + alignof(float) - 4;"),
    "layout: a float literal with the suffix f": ("tile", "float s[R] { 0.0f };", "float s[R] { 0.0f }; float u = 1.0e0f;"),
    "tile: the list is in full": ("tile", "float s[R] { 0.0f };", "float s[R] { 0.0f, 0.0f };"),
    "tile: a column at a time": ("tile", SUMS, "  #pragma unroll\n  for (int j = 0; j < C; j++)\n    #pragma unroll\n"
                                              "    for (int i = 0; i < R; i++)\n      s[i] += a[i][j];"),
    "tile: the sums are written out": ("tile", SUMS, "  s[0] += a[0][0] + a[0][1] + a[0][2] + a[0][3];\n"
                                                    "  s[1] += a[1][0] + a[1][1] + a[1][2] + a[1][3];"),
    # the guard: the arm that the reals do not take is not read, whatever it stores
    "guard: s <= 0": ("guarded", "if (s == 0) {", "if (s <= 0) {"),
    "guard: s < 0": ("guarded", "if (s == 0) {", "if (s < 0) {"),
    "guard: 0 >= s": ("guarded", "if (s == 0) {", "if (0 >= s) {"),
    "guard: the arm that is not taken stores infinity": ("guarded", "quiet_NaN", "infinity"),
    "guard: s != 0 and the arms the other way": ("guarded", GUARD, GUARD_NE),
    "guard: 0 < s": ("guarded", GUARD, GUARD_NE.replace("s != 0", "0 < s")),
    "std::exp is expf": ("guarded", "std::exp(src[r * 8 + c] - m);\n    if", "expf(src[r * 8 + c] - m);\n    if"),
    "the maximum starts at the first element": ("guarded", START + "\n  for (int c = 0;", "float m = src[r * 8];\n  for (int c = 1;"),
    # an integer that is decided by its condition; a null pointer moved by anything
    "pointer: moved by 5": ("pointer", "mask += t;", "mask += 5;"),
    "pointer: not moved": ("pointer", "  mask += t;\n", ""),
    "integer conditional: the other way": ("pointer", "N > 2 ? 3 : 5", "N < 2 ? 5 : 3"),
    "integer conditional: nested": ("pointer", "N > 2 ? 3 : 5", "N > 2 ? (N > 3 ? 3 : 4) : 5"),
    "warp: the functor has another name": ("warp 16 x 64", "Max_float", "MaxOf"),
    "warp: the default mask is the literal 0xffffffffU": ("warp 16 x 64", "unsigned int mask = 0xffffffff",
                                                          "unsigned int mask = 0xffffffffU"),
    "warp: a mask of 4294967295u is passed": ("warp 16 x 64", "WARP_SHFL_XOR(sum[i], offset, 32);",
                                              "WARP_SHFL_XOR(sum[i], offset, 32, 4294967295u);"),
    "defaults: the argument is given": ("defaults", "scale(x[t]);", "scale(x[t], 4);"),
    "defaults: the default is hex": ("defaults", "int n = 4)", "int n = 0x4)"),
    "defaults: the default is a macro": ("defaults", ["__device__ float scale", "int n = 4)"],
                                         ["#define FOUR 4\n__device__ float scale", "int n = FOUR)"]),
    "defaults: two defaults": ("defaults", "int n = 4) { return x * n; }", "int n = 2, int m = 2) { return x * n * m; }"),
    "defaults: an unsigned default": ("defaults", "int n = 4) { return x * n; }", "unsigned int n = 4u) { return x * n; }"),
    "functors: the other order": ("functors", "return s(m(a, b), c);", "return s(c, m(b, a));"),
    "functors: one used twice": ("functors", "return s(m(a, b), c);", "return s(s(m(a, b), c), 0.0f);"),
    "functors: an operator that is not const": ("functors", "float b) const { return a * b; }", "float b) { return a * b; }"),
    "functors: an operator with more in it": ("functors", "return a + b; }", "return a + b + 0.0f; }"),
    "bump: twice": ("bump", "  x += 4;\n", "  x += 1;\n  x += 3;\n"),
    "bump: by an unsigned": ("bump", "x += 4;", "x += 4u;"),
    "bump: under a condition that holds": ("bump", "  x += 4;\n", "  if (4 > 2) x += 4;\n"),
    "bump: of a copy": ("bump", "  x += 4;\n  ret[t] = x[t];", "  const float* y = x;\n  y += 4;\n  ret[t] = y[t];"),
    "bump: in a sum, by an unsigned 1": ("bump in a sum", "x += 1;", "x += 1u;"),
    "warp: a call leaves the width to its default, warpSize": ("warp 16 x 64", "WARP_SHFL_XOR(sum[i], offset, 32);",
                                                              "WARP_SHFL_XOR(sum[i], offset);"),
    "guard: the arm that is not taken stores 7": ("guarded", NAN, "ret[r * 8 + c] = 7.0f;"),
    "pointer: not const": ("pointer", "const bool* mask = nullptr;", "bool* mask = nullptr;"),
}


# mutants: name -> (kernel, text, text in its place, stage, what it says); a list of texts is a list of replacements
# made together
W = "warp 16 x 64"
OUT = "past the end of a buffer of 1024"
NOT_PROVEN = "not proven"
MUTANTS = {
    # a functor holds operator() and nothing else; the width a call leaves out is the default's
    "warp: the functor has a field": (W, "struct Add_float {\n  __device__", "struct Add_float {\n  float k;\n  __device__",
                                      "front-end", "a function object holds `operator()` and nothing else"),
    "warp: the functor has two operators": (
        W, "struct Add_float {", "struct Add_float {\n  __device__ float operator()(float a) const { return a; }",
        "front-end", "a function object has exactly one operator()"),
    "warp: the default width is 16 and a call leaves it out": (
        W, ["int width = warpSize,", "WARP_SHFL_XOR(sum[i], offset, 32);"], ["int width = 16,", "WARP_SHFL_XOR(sum[i], offset);"],
        "front-end", "read with the width 32, the whole warp"),
    "warp: the maximum is a minimum": (W, "return a < b ? b : a;", "return a < b ? a : b;", "front-end",
                                       "a conditional expression on values from other lanes is a maximum"),
    "warp: a warp of 16 lanes, 8 warps a block": (W, "block dim3(32, 4, 1)", "block dim3(16, 8, 1)", "front-end",
                                                  "local_batches is changed"),
    "warp: the sum of the second row is not reduced": (
        W, "for (int i = 0;  i < 2;  ++i) {\n            float b = WARP_SHFL_XOR(sum[i], offset, 32);\n            sum[i] = r(sum[i], b);\n"
           "        }\n    }\n}\n__global__", "for (int i = 0;  i < 1;  ++i) {\n            float b = WARP_SHFL_XOR(sum[i], offset, 32);\n"
                                                 "            sum[i] = r(sum[i], b);\n        }\n    }\n}\n__global__",
        "front-end", "a branch on a float is read only for a number that is positive"),
    "warp: a lane reads the next element": (W, "src[i*element_count+it*WARP_SIZE];", "src[i*element_count+it*WARP_SIZE+1];",
                                            "front-end", OUT),
    # a butterfly counts to the 5 masks below 32, each lane once
    "butterfly: m != 24 is never reached": butterfly("for (int m = 1; m != 24; m *= 2)") + ("front-end", "may overflow int"),
    "butterfly: m starts at 0": butterfly("for (int m = 0; m < 32; m *= 2)") + ("front-end", "or does not end"),
    "butterfly: k counts to 0 and shifts by k - 1": butterfly(
        "for (int k = 5; k >= 0; k -= 1)", "v += __shfl_xor_sync(0xffffffff, v, 1 << (k - 1));") + (
        "front-end", "may go below zero"),
    "butterfly: m = 16; m > 1": butterfly("for (int m = 16; m > 1; m /= 2)") + ("prove", NOT_PROVEN),
    "butterfly: m /= 3": butterfly("for (int m = 16; m > 0; m /= 3)") + ("prove", NOT_PROVEN),
    "butterfly: m starts at 2": butterfly("for (int m = 2; m < 32; m *= 2)") + ("prove", NOT_PROVEN),
    "butterfly: m reaches 32": butterfly("for (int m = 1; m <= 32; m *= 2)") + ("front-end", "constant below 32"),
    "butterfly: m starts at 32": butterfly("for (int m = 32; m > 0; m /= 2)") + ("front-end", "constant below 32"),
    "butterfly: 1 << k with k = 5": butterfly("for (int k = 5; k > 0; k -= 1)",
                                              "v += __shfl_xor_sync(0xffffffff, v, 1 << k);") + ("front-end", "constant below 32"),
    "butterfly: m += 1 adds 31 times": butterfly("for (int m = 1; m < 32; m += 1)") + (
        "front-end", "would add up more than 32768 terms"),
    # a break ends the loop where the reals say it does
    "break: at 6 reads past the row": ("prefix", BREAK, "if (j >= 6) break;", "front-end", "past the end of a buffer of 40"),
    "break: at 4 sums four": ("prefix", BREAK, "if (j >= 4) break;", "prove", NOT_PROVEN),
    "break: removed": ("prefix", BREAK, "", "front-end", "past the end of a buffer of 40"),
    "break: on the thread": ("prefix", BREAK, "if (t >= 5) break;", "front-end",
                             "under conditions that are the same for every thread"),
    "break: continue instead": ("prefix", BREAK, "if (j >= 5) continue;", "front-end", "unsupported statement ContinueStmt"),
    # an array of two dimensions: every index inside its own axis
    "layout: the bound is a sizeof of long double": ("tile", "constexpr int C = 4;", "constexpr int C = 32 / sizeof(long double);",
                                                     "front-end", "sizeof and alignof are read for the type float"),
    "layout: sizeof a type of a typedef": ("tile", "constexpr int C = 4;", "constexpr int C = 16 / sizeof(long);",
                                           "front-end", "sizeof and alignof are read for the type float, int or unsigned"),
    "layout: sizeof an expression": ("tile", "constexpr int C = 4;", "constexpr int C = 16 / sizeof(ret[0]);", "front-end",
                                     "sizeof and alignof are read for the type float, int or unsigned"),
    "layout: the bound is a sizeof of an array": ("tile", "constexpr int C = 4;", "constexpr int C = sizeof(float[4]) / 4;",
                                                  "front-end", "sizeof and alignof are read for the type float, int or unsigned"),
    "layout: alignas of long double": ("tile", "float a[R][C];", "alignas(long double) float a[R][C];", "front-end",
                                       "alignas and __align__ take a number"),
    "layout: __align__ of alignof": ("tile", "float a[R][C];", "__align__(alignof(long)) float a[R][C];", "front-end",
                                     "sizeof and alignof"),
    "layout: alignas of a constant": ("tile", "float a[R][C];", "alignas(C * 4) float a[R][C];", "front-end",
                                      "alignas and __align__ take a number"),
    "layout: a long double local": ("tile", "float s[R] { 0.0f };", "float s[R] { 0.0f }; long double u = 0;", "front-end",
                                    "long double"),
    "layout: a literal with the suffix L": ("tile", "float s[R] { 0.0f };", "float s[R] { 0.0f }; float u = 1.0L;", "front-end",
                                            "float literal with the suffix L"),
    "tile: the column is j + 1": ("tile", "a[i][j]", "a[i][j + 1]", "front-end", "an index of a row of 4 elements may reach 4"),
    "tile: the row is i + 1": ("tile", "s[i] += a[i][j];", "s[i] += a[i + 1][j];", "front-end",
                               "an index of a row of 2 elements may reach 2"),
    "tile: the axes are swapped": ("tile", "s[i] += a[i][j];", "s[i] += a[j][i];", "front-end",
                                   "an index of a row of 2 elements may reach 3"),
    "tile: a row alone": ("tile", "  float s[R] { 0.0f };", "  float* row = a[0];\n  float s[R] { 0.0f };", "front-end",
                          "a row of a two-dimensional array is subscripted again"),
    "tile: in shared memory": ("tile", "float a[R][C];", "__shared__ float a[R][C];", "front-end",
                               "__shared__ declares a float array of one dimension"),
    "tile: the first sum starts at 1": ("tile", "float s[R] { 0.0f };", "float s[R] { 1.0f };", "prove", NOT_PROVEN),
    # the float guard: a positive sum against 0, the arm it takes
    "guard: on the maximum": ("guarded", "if (s == 0) {", "if (m == 0) {", "front-end", "a branch on a float is read only"),
    "guard: s == 1": ("guarded", "if (s == 0) {", "if (s == 1) {", "front-end", "a branch on a float is read only"),
    "guard: s > 0 takes the NaN arm": ("guarded", "if (s == 0) {", "if (s > 0) {", "front-end", "NaN is no real number"),
    "guard: a sum of the inputs": ("guarded", "s += std::exp(src[r * 8 + c] - m);", "s += src[r * 8 + c];", "front-end",
                                   "a branch on a float is read only"),
    "guard: a sum of exponentials less 1": ("guarded", "s += std::exp(src[r * 8 + c] - m);",
                                            "s += std::exp(src[r * 8 + c] - m) - 1.0f;", "front-end",
                                            "a branch on a float is read only"),
    "guard: a difference of exponentials": ("guarded", "s += std::exp(src[r * 8 + c] - m);",
                                            "s -= std::exp(src[r * 8 + c] - m);", "front-end",
                                            "a branch on a float is read only"),
    # infinity starts a maximum, a NaN is not read, only float has limits
    "limits: the maximum starts at +infinity": ("guarded", START, "float m = std::numeric_limits<float>::infinity();",
                                                "front-end", "infinity is read as -INF"),
    "limits: the maximum starts at a NaN": ("guarded", START, "float m = std::numeric_limits<float>::quiet_NaN();",
                                            "front-end", "NaN is no real number"),
    "limits: the sum starts at -infinity": ("guarded", "float s = 0.0f;", "float s = -std::numeric_limits<float>::infinity();",
                                            "front-end", "is used in a sum"),
    "limits: a NaN is added": ("guarded", STORE, "ret[r * 8 + c] = e / s + std::numeric_limits<float>::quiet_NaN();",
                               "front-end", "NaN is no real number"),
    "limits: of double": ("guarded", "-std::numeric_limits<float>::infinity()", "-std::numeric_limits<double>::infinity()",
                          "front-end", "implicit instantiation of undefined template"),
    "limits: max": ("guarded", "-std::numeric_limits<float>::infinity()", "-std::numeric_limits<float>::max()", "front-end",
                    "no member named 'max'"),
    # a null pointer moved is read, compared and passed by no one; integers by `?:` of a decided condition
    "pointer: read": ("pointer", "ret[t] = x[t] * k;", "ret[t] = x[t] * k + (mask[0] ? 1 : 0);", "front-end",
                      "unsupported condition"),
    "pointer: compared": ("pointer", "ret[t] = x[t] * k;", "ret[t] = x[t] * (mask == nullptr ? 3 : 5);", "front-end",
                          "a null pointer that was moved: it is not read, compared or passed"),
    "pointer: moved by a sum": ("pointer", "mask += t;", "mask = mask + t;", "front-end", "pointer arithmetic is pointer + offset"),
    "pointer: written through": ("pointer", "mask += t;", "mask += t; *(bool*)mask = true;", "front-end",
                                 "takes a const away"),
    "integer conditional: on the thread": ("pointer", "N > 2 ? 3 : 5", "t > 2 ? 3 : 5", "front-end",
                                           "a conditional expression that chooses an integer is decided for every thread alike"),
    "pointer: written through while null": ("pointer", "const bool* mask = nullptr;", "bool* mask = nullptr; mask[0] = true;",
                                            "front-end", "a null pointer is not stored through"),
    "pointer: dereferenced and written while null": ("pointer", "const bool* mask = nullptr;",
                                                     "bool* mask = nullptr; *mask = true;", "front-end",
                                                     "a null pointer is not stored through"),
    "pointer: a parameter": ("pointer", "const float* x) {", "const float* x, const bool* m) {", "front-end",
                             "unsupported type `const bool *`"),
    "warp: the default mask is 0xfffffffe": (W, "unsigned int mask = 0xffffffff", "unsigned int mask = 0xfffffffe",
                                             "front-end", "past INT_MAX"),
    "warp: a mask of 0xfffffffeU is passed": (W, "WARP_SHFL_XOR(sum[i], offset, 32);",
                                              "WARP_SHFL_XOR(sum[i], offset, 32, 0xfffffffeU);", "front-end",
                                              "past INT_MAX"),
    "warp: the mask is copied to a local": (W, "return __shfl_xor_sync(mask, value, laneMask, width);",
                                            "unsigned int m2 = mask; return __shfl_xor_sync(m2, value, laneMask, width);",
                                            "front-end", "which only a shuffle reads"),
    "warp: the mask is added to": (W, "return __shfl_xor_sync(mask, value, laneMask, width);",
                                   "return __shfl_xor_sync(mask + 0, value, laneMask, width);", "front-end",
                                   "read with the mask 0xffffffff, every lane of the warp"),
    "defaults: the default is 3": ("defaults", "int n = 4)", "int n = 3)", "prove", NOT_PROVEN),
    "defaults: the argument is 3": ("defaults", "scale(x[t]);", "scale(x[t], 3);", "prove", NOT_PROVEN),
    "defaults: the default is a sum": ("defaults", "int n = 4)", "int n = 2 + 2)", "front-end",
                                      "a default argument is a number written as one"),
    "defaults: the default is negative": ("defaults", "int n = 4)", "int n = -4)", "front-end",
                                          "a default argument is a number written as one"),
    "defaults: a default of a float": ("defaults", "int n = 4) { return x * n; }", "float n = 4.0f) { return x * n; }",
                                      "front-end", "a default argument is an int or unsigned constant"),
    "defaults: a default of a long": ("defaults", "int n = 4) { return x * n; }", "long n = 4) { return x * n; }",
                                     "front-end", "a default argument is an int or unsigned constant"),
    "defaults: a default of the data": ("defaults", "float x, int n = 4)", "float x = 1.0f, int n = 4)", "front-end",
                                        "a default argument is an int or unsigned constant"),
    "functors: the operators are swapped": ("functors", "return s(m(a, b), c);", "return m(s(a, b), c);", "prove", NOT_PROVEN),
    "functors: a temporary": ("functors", "return s(m(a, b), c);", "return Add()(Mul()(a, b), c);", "front-end",
                              "a call of operator() is `r(x, y)` for a local function object r"),
    "functors: a field": ("functors", "struct Mul {", "struct Mul { float k;", "front-end",
                          "a function object holds `operator()` and nothing else"),
    "functors: a copy": ("functors", "  Mul m;\n", "  Mul m;\n  Mul m2 = m;\n", "front-end",
                         "a function object is declared `Mul r;`"),
    "functors: passed to a function": ("functors", "__device__ float fma2(float a, float b, float c) {",
                                       "__device__ float app(Add f, float a) { return f(a, a); }\n"
                                       "__device__ float fma2(float a, float b, float c) {", "front-end",
                                       "unsupported type `Add`"),
    "functors: a call as a statement": ("functors", "return s(m(a, b), c);", "m(a, b);\n  return s(m(a, b), c);", "front-end",
                                        "unsupported statement CXXOperatorCallExpr"),
    "bump: by the thread, for a shift that is the same for all": ("bump", "x += 4;\n  ret[t] = x[t];", "x += t;\n  ret[t] = x[0];",
                                                                  "prove", NOT_PROVEN),
    "bump: under a condition on the thread": ("bump", "  x += 4;\n", "  if (t >= 8) x += 8;\n", "front-end",
                                              "the pointer x is changed inside a loop or a branch"),
    "bump: in a loop around stores": ("bump", "  x += 4;\n  ret[t] = x[t];", "  for (int j = 0; j < 1; j++) { x += 4; ret[t] = x[t]; }",
                                      "front-end", "the pointer x is changed inside a loop or a branch"),
    "bump: backwards": ("bump", "x += 4;", "x += 8;\n  x += -4;", "front-end", "pointer arithmetic is pointer + offset"),
    "bump: in a sum, the spec of one bump": ("bump in a sum, a wrong spec", "x += 1;", "x += 1;", "prove", NOT_PROVEN),
    "integer conditional: the arms are the other way": ("pointer", "N > 2 ? 3 : 5", "N > 2 ? 5 : 3", "prove", NOT_PROVEN),
}


def build(kernel, old=None, new=None):
    text = KERNELS[kernel][2]
    if old is None:
        return text
    for o, n in zip(old if isinstance(old, list) else [old], new if isinstance(new, list) else [new]):
        assert text.count(o) >= 1, o
        text = text.replace(o, n)
    return text


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    prover_overlay.reset_prover()
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()
    assert verify.CLI_HOOK is None


def run(work, kernel, text):
    spec, name, _ = KERNELS[kernel]
    (work / "spec.py").write_text(spec)
    (work / "kernel.cu").write_text(text)
    return cli.main(["verify", "spec.py", "kernel.cu", "--kernel", name])


# a kernel that is the one above it, with a spec that says something else (a mutant of the spec)
SPEC_THAT_DISAGREES = {"bump in a sum, a wrong spec"}


@pytest.mark.parametrize("kernel", [k for k in KERNELS if k not in SPEC_THAT_DISAGREES])
def test_the_kernel_is_proved(kernel, work, capsys):
    assert run(work, kernel, build(kernel)) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


def test_a_warp_of_many_elements_a_lane_is_read_as_the_row_reductions_it_is(work, capsys):
    assert run(work, "warp 8 x 256, a row a warp", build("warp 8 x 256, a row a warp")) == cli.PROVED
    (kernel,) = work.glob(".lemma/softmax-*")
    candidate = (kernel / "candidate.lm").read_text()
    assert candidate.count("max[") == 2 and candidate.count("sum[") == 1 and "[v3:256]" in candidate, candidate


@pytest.mark.parametrize("name", EQUIVALENTS)
def test_a_variant_that_computes_the_same_is_proved(name, work, capsys):
    kernel, old, new = EQUIVALENTS[name]
    assert run(work, kernel, build(kernel, old, new)) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    kernel, old, new, stage, why = MUTANTS[name]
    assert run(work, kernel, build(kernel, old, new)) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


def test_the_kernels_and_their_variants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    sources = [(k, build(k)) for k in KERNELS]
    sources += [(n, build(*EQUIVALENTS[n])) for n in EQUIVALENTS]
    sources += [(n, build(MUTANTS[n][0], MUTANTS[n][1], MUTANTS[n][2])) for n in MUTANTS]
    for name, src in sources:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)


def _ops(node, found=None):
    found = set() if found is None else found
    if hasattr(node, "op"):
        found.add(node.op)
    for k in getattr(node, "kids", ()):
        _ops(k, found)
    return found


def test_the_front_end_gives_the_new_shapes_their_nodes():
    # (the same trees come out of the clang program: tests/test_libclang.py, where that program is installed)
    unit = clang.parse(
        "#include <cuda/std/limits>\nnamespace std { using namespace ::cuda::std; using ::exp; }\n"
        "struct Add { __device__ float operator()(float a, float b) const { return a + b; } };\n"
        "__device__ float f(float x, int w = warpSize) { Add r; return r(x, w * 1.0f); }\n"
        "__global__ void k(float* o) {\n  const bool* m = nullptr; m += 1;\n  float a[2][2]; a[1][0] = f(1.0f);\n"
        "  float s[2] { 0.0f };\n  for (int i = 0; i < 4; i++) { if (i > 2) break; o[i] = -std::numeric_limits<float>::infinity()"
        " + std::exp(a[1][0]) + s[0]; }\n}\n")
    ops = set()
    for f in unit.functions.values():
        _ops(f, ops)
    assert {"inf", "break", "call", "index", "decl"} <= ops, ops
