"""libclang (the wheel from PyPI) reads CUDA exactly as the clang program does.

Lemma reads CUDA only through `lemma.libclang_tree`, which rebuilds the clang program's
JSON syntax tree from the library. It is part of the trusted reader, so it is checked
here against the program itself, when one is installed: every CUDA file in the
repository and a list of edge cases must give the same tree, or both be refused.
"""
import glob
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from lemma import clang, libclang_tree

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = shutil.which("clang")
pytestmark = pytest.mark.skipif(PROGRAM is None or not libclang_tree.available(),
                                reason="needs both the clang program and the libclang wheel")

PRELUDE = "#define N 4\n#define SCALE 0.125f\n__global__ void k(float* o, const float* a, int* n) {\n  "
BODIES = [
    'float x = 1.0f; float* p = &x; o[0] = *p;',
    'if (threadIdx.x > 1 && blockIdx.x < 2 || threadIdx.y == 0) o[0] = 1.0f;',
    'float acc[2] = {1.0f, 2.0f}; o[0] = acc[1];',
    'float acc[2] = {}; o[0] = acc[1];',
    'float acc[N] = {1.0f}; o[0] = acc[0];',
    'unsigned u = 4294967295u; o[u] = 1.0f;',
    'o[threadIdx.x & 1u] = 1.0f;',
    'o[blockIdx.x * blockDim.x + threadIdx.x] = gridDim.x;',
    'bool b = true; o[0] = b;',
    'bool b = true; int k = b; o[k] = false;',
    'o[0] = expf(2);',
    'o[0] = fmaxf(expf(a[0]), sqrtf(fabsf(a[1]))) + fmaf(a[0], a[1], 1.0f);',
    'float x(1.0f); o[0] = x;',
    'int k(3); o[k] = 1.0f;',
    'float a = 0.0f; float b = 0.0f; a = b = 1.0f; o[0] = a;',
    'if (a[0] < a[1]) o[0] = a[0] == a[1];',
    'int i = 0; o[(i = 1, i)] = 1.0f;',
    'int i = 4; i *= 2; i /= 2; i -= 1; o[i] += 1.0f; o[i] *= 2.0f; o[i] -= 1.0f; o[i] /= 2.0f;',
    'constexpr int n = 4; o[n] = 1.0f;',
    'a[0] = 1.0f;',
    'o[0] = 1.5;',
    'float x = 1.5; o[0] = x;',
    'int i = 0, j = 1; o[i + j] = 1.0f;',
    'o[0] = a[0] / 3.0f;',
    ';',
    'float f = o[0]; o[(int)f] = 1.0f;',
    'float f = o[0]; if (f) o[1] = 1.0f;',
    'int i = o[0];',
    'o[0] = 1e-3f + 2.5E+2f + 0x1p-3f;',
    'for (int i = 0; int j = 4 - i; i++) o[j] = 0.0f;',
    'for (int i = 0; ; i++) o[i] = 0.0f;',
    'for (int i = 0; i < 4;) o[i] = 0.0f;',
    'int i = 0; for (; i < 4; i++) o[i] = 0.0f;',
    'float f = 1.0f; int k = 2; f += k; o[0] = f;',
    'int k = 2; o[0] = float(k);',
    'o[0x1] = 1.0f;',
    'int k = threadIdx.x; if (k) o[1] = 1.0f;',
    'int i = 3; unsigned u = i; o[u] = 1.0f;',
    'if (int k = threadIdx.x) o[k] = 1.0f;',
    'int i = 0; i++; ++i; i--; --i; o[i] = 1.0f;',
    'float x = a[0] * SCALE + (float)N; o[0] = x;',
    'o[0] = threadIdx.x;',
    'int k = threadIdx.x; o[k / 2 + k % 2] = 1.0f;',
    'o[0] = n[0];',
    'n[0] = 1;',
    'float x = {1.0f}; o[0] = x;',
    'float x{1.0f}; o[0] = x;',
    'float acc[4]; for (int b = 0; b < 4; b++) acc[b] = 0.0f; o[0] = acc[2];',
    'o[1L] = 1.0f;',
    'float t[N]; t[0] = SCALE; o[0] = t[0];',
    'int i = 4; i %= 3; o[i] = 1.0f;',
    'int k = -3; o[0] = -a[0] + +a[1]; o[1] = k;',
    '{ { o[0] = 1.0f; } }',
    'bool b = threadIdx.x > 1; if (!b) o[0] = 1.0f;',
    'o[((threadIdx.x))] = ((1.0f));',
    'int i = 0; o[++i] = 1.0f;',
    '*(o + 1) = 1.0f;',
    'return;',
    'return 1;',
    '__shared__ float s[32]; s[threadIdx.x] = a[0]; __syncthreads(); o[0] = s[1];',
    '__shared__ float s[2] = {1.0f, 2.0f}; o[0] = s[0];',
    '__shared__ float s; s = 1.0f; o[0] = s;',
    'o[threadIdx.x << 1u] = 1.0f;',
    'o[0] = sizeof(float);',
    'static float s = 0.0f; o[0] = s;',
    'int k = 2; o[0] = static_cast<float>(k);',
    'o[0] = threadIdx.x > 1 ? 1.0f : 2;',
    'o[0] = threadIdx.x > 1 ? 1 : 2;',
    'threadIdx.x = 1;',
    'typedef float real; real x = 1.0f; o[0] = x;',
    'unsigned u = threadIdx.x; int i = u; o[i] = 1.0f;',
    'float x; x = 1.0f; o[0] = x;',
    'o[1u] = 1.0f; o[0] = -1u;',
    'int i = 0; while (i < 4) { o[i] = 0.0f; i++; }',
]
FILES = [
    "__device__ float sq(float x) { return x * x; }\n__global__ void k(float* o) { o[0] = sq(2.0f); }\n",
    "__device__ float sq(float x) { return x * x; }\n__global__ void k(float* o) { o[0] = sq(2); }\n",
    "__device__ int twice(int x) { return 2 * x; }\n__global__ void k(float* o) { o[twice(1)] = 1.0f; }\n",
    "__device__ float sq(float x);\n__device__ float sq(float x) { return x * x; }\n__global__ void k(float* o) { o[0] = sq(2.0f); }\n",
    "float g = 1.0f;\n__global__ void k(float* o) { o[0] = g; }\n",
    "__global__ void k(float* o) { o[0] = 1.0f; }\n__global__ void k2(float* o) { o[1] = 2.0f; }\n"
    "// lemma: launch k grid 1 block 32\n// lemma: launch k2 grid 2 block 64\n// lemma: shape t7 16 4\n",
    "struct P { float x; };\n__global__ void k(float* o) { o[0] = 1.0f; }\n",
    "__global__ int k(float* o) { return 1; }\n",
    "float f(float x) { return x; }\n__global__ void k(float* o) { o[0] = f(1.0f); }\n",
    "__device__ __forceinline__ float sq(float x) { return x * x; }\n__global__ void k(float* o) { o[0] = sq(2.0f); }\n",
    "static __device__ float sq(float x) { return x * x; }\n__global__ void k(float* o) { o[0] = sq(2.0f); }\n",
    "__global__ void k(float* o, float) { o[0] = 1.0f; }\n",
    "__device__ int f(int x) { return x > 0 ? f(x - 1) : 0; }\n__global__ void k(float* o) { o[f(2)] = 1.0f; }\n",
    "__global__ void k(float* const o, const float* const a) { o[0] = a[0]; }\n",
    "__global__ void k(float* o, unsigned int n, int m, float s) { o[n + m] = s; }\n",
    # the shapes softmax_warp_forward needs: a default argument, a function object, std limits and exp, warpSize,
    # a null bool pointer moved, break, a 2-D array and a list of one, constexpr
    "__device__ float f(float x, int w = 32, unsigned int m = 0xffffffff) { return x + w + m; }\n"
    "__global__ void k(float* o) { o[0] = f(1.0f); o[1] = f(1.0f, 16); }\n",
    "struct Add { __device__ float operator()(float a, float b) const { return a + b; } };\n"
    "__global__ void k(float* o) { Add r; o[0] = r(1.0f, 2.0f); }\n",
    "struct Add { __device__ float operator()(float a, float b) const { return a + b; } };\n"
    "struct Mul { __device__ float operator()(float a, float b) const { return a * b; } };\n"
    "__device__ float twice(float v) { Add r; Mul q; return q(r(v, v), 1.0f); }\n"
    "__global__ void k(float* o) { o[0] = twice(2.0f); }\n",
    "#include <cuda/std/limits>\nnamespace std { using namespace ::cuda::std; using ::exp; }\n"
    "__global__ void k(float* o) { o[0] = -std::numeric_limits<float>::infinity(); "
    "o[1] = std::numeric_limits<float>::quiet_NaN(); o[2] = std::exp(o[3]); }\n",
    "__global__ void k(float* o) { o[0] = warpSize; }\n",
    "__global__ void k(float* o) { const bool* m = nullptr; m += 1; o[0] = 1.0f; }\n",
    "__global__ void k(float* o) { for (int i = 0; i < 4; i++) { if (i > 2) break; o[i] = 1.0f; } }\n",
    "__global__ void k(float* o) { float a[2][2]; a[0][1] = 1.0f; o[0] = a[0][1]; float s[2] { 0.0f }; o[1] = s[1]; }\n",
    "__global__ void k(float* o) { constexpr int n = 4; constexpr float f = 0.5f; o[n - 4] = f; }\n",
]


def _program_tree(src):
    """The syntax tree as the clang program dumps it: what libclang_tree imitates."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "prelude.h").write_text(clang.PRELUDE)
        Path(tmp, "candidate.cu").write_text(src)
        r = subprocess.run([PROGRAM, *clang._ARGS, "-fsyntax-only", "-include", "prelude.h",
                            "-Xclang", "-ast-dump=json", "candidate.cu"],
                           cwd=tmp, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise clang.Reject("clang: " + next((line for line in r.stderr.splitlines() if "error" in line), r.stderr))
    return json.loads(r.stdout)


def _read(src, program, monkeypatch):
    clang._tree.cache_clear()
    if program:
        monkeypatch.setattr(clang, "_tree", _program_tree)
    try:
        return "read", clang.parse(src)
    except clang.Reject as e:
        return "refused", str(e)
    finally:
        monkeypatch.undo()


def _same(src, monkeypatch):
    by_program, by_library = _read(src, True, monkeypatch), _read(src, False, monkeypatch)
    assert by_program[0] == by_library[0], (by_program, by_library)
    if by_program[0] == "read":
        assert by_program[1] == by_library[1]


@pytest.mark.parametrize("body", BODIES)
def test_edge_cases(body, monkeypatch):
    _same(PRELUDE + body + "\n}\n", monkeypatch)


@pytest.mark.parametrize("src", FILES)
def test_whole_files(src, monkeypatch):
    _same(src, monkeypatch)


@pytest.mark.parametrize("path", sorted(glob.glob(str(ROOT / "examples" / "**" / "*.cu"), recursive=True)),
                         ids=lambda p: os.path.relpath(p, ROOT))
def test_every_cuda_file_in_the_repository(path, monkeypatch):
    _same(Path(path).read_text(), monkeypatch)


def test_float_literals_print_as_clang_prints_them():
    # LLVM's toString keeps nine digits in two steps: truncation, then rounding half up.
    assert float(libclang_tree._nine_digits(0.9990000128746033)) == 0.999000012
    assert float(libclang_tree._nine_digits(0.1666666716337204)) == 0.166666672
    assert float(libclang_tree._nine_digits(0.0010000000474974513)) == 0.00100000005
    assert float(libclang_tree._nine_digits(0.125)) == 0.125
    assert libclang_tree._nine_digits(0.0) == "0"


def test_the_production_softmax_kernel_is_read_alike(monkeypatch):
    # PyTorch's softmax_warp_forward: default arguments, function objects, std limits, break, 2-D arrays, a null bool*
    _same((ROOT / "benchmarks" / "production" / "torch-softmax" / "kernel.cu").read_text(), monkeypatch)
