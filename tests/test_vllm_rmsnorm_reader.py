"""What the reader learned for vllm-rmsnorm, one construct at a time.

Each is a faithful mini-kernel proved end to end against its spec, three or more variants of it that are not the
benchmark, and mutants, one token away, that compute something else on the GPU: the reader refuses them, or the
prover leaves them unproved, and the test says which and why. Every text compiles under NVRTC
(`test_every_text_compiles_under_nvrtc`, where NVRTC is installed): a kernel NVRTC rejects would show nothing.

  * `cub::BlockReduce<float, N>(storage).Reduce(v, cuda::std::plus<>{}, n)`: the sum of v over the block's lanes, in
    thread 0 (what the library does for those arguments is `kernels._Kernel.reduce`; `test_the_model_...` holds the
    prelude's declarations to the headers);
  * `reinterpret_cast<uintptr_t>(p) & 15`, decided from the 16 bytes that the launcher gives every buffer;
  * a lane loop `for (i = threadIdx.x; i < n; i += s)` that every lane runs the same number of times;
  * a lambda that captures floats by reference or value, passed to a function template, or called;
  * a function that returns inside a branch every thread takes;
  * small readings the kernel needs: `bool` and `constexpr` locals, `const float&`, `rsqrtf`, `min` of ints,
    `__shared__ float s;`, `sizeof`, `__align__`, and a float passed by `float*` to a callee that accumulates in a loop.
"""
import importlib.util
import pathlib
import re

import pytest

from lemma import clang, gpu, kernels, library_macros, prove, verify
from lemma.core import Add, Const, Def, Fn, IBin, IConst, Input, IVar, Mul, Program, Read, Sum

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
V0, V1, V2 = IVar("v0"), IVar("v1"), IVar("v2")


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")      # proved means: Bend derived the claim itself
    yield
    verify._PROVED.clear()


def gate(src, spec):
    return verify.prove_text(spec, None, src, [])


def x_of(rows, cols):
    return Input("x", (rows, cols))


def scaled_by_row_sum(rows, cols, k=1.0):
    """o[r, c] = x[r, c] * sum_j x[r, j] (times k)."""
    total = Sum("v2", cols, Read("x", (V0, V2)))
    body = Mul(Read("x", (V0, V1)), total)
    return Program([x_of(rows, cols)], [Def("o", ("v0", "v1"), (rows, cols), Mul(body, Const(k)) if k != 1.0 else body)], ["o"])


def row_sums(rows, cols):
    """o[r] = sum_j x[r, j] * x[r, j]."""
    sq = Mul(Read("x", (V0, V2)), Read("x", (V0, V2)))
    return Program([x_of(rows, cols)], [Def("o", ("v0",), (rows,), Sum("v2", cols, sq))], ["o"])


def lane_sums(rows, width, per):
    """o[r, c] = the sum of x[r, c + width * k] over k below per: a lane's own strided elements."""
    from lemma.core import IBin as B
    at = B("+", V1, B("*", V2, IConst(width)))
    return Program([x_of(rows, width * per)], [Def("o", ("v0", "v1"), (rows, width),
                                                   Sum("v2", per, Read("x", (V0, at))))], ["o"])


def twice(rows, cols, k=2.0):
    """o[r, c] = k * x[r, c]."""
    return Program([x_of(rows, cols)], [Def("o", ("v0", "v1"), (rows, cols), Mul(Read("x", (V0, V1)), Const(k)))], ["o"])


def shifted_twice(rows, step, width, off, k=2.0):
    """o[r, c] = k * x[r, off + c] where x has `step` elements for each of the rows."""
    at = IBin("+", V1, IConst(off))
    return Program([x_of(rows, step)], [Def("o", ("v0", "v1"), (rows, width), Mul(Read("x", (V0, at)), Const(k)))], ["o"])


def text(body, block=4, cols=None, head="", params="float* o, const float* x", rows=2, out_cols=None):
    cols = cols if cols is not None else block
    out_cols = out_cols if out_cols is not None else cols
    return (f"// lemma: shape x {rows} {cols}\n// lemma: shape o {rows} {out_cols}\n"
            f"// lemma: launch k grid {rows} block {block}\n{head}__global__ void k({params}) {{\n{body}}}\n")


# -- a block reduction ------------------------------------------------------------------------------------

LIBS = "#include <cuda/std/functional>\n#include <cub/block/block_reduce.cuh>\nusing CubAddOp = cuda::std::plus<>;\n"


def reduced(block=4, n_class=32, valid="blockDim.x", op="CubAddOp{}", cls="float", use=None, libs=LIBS, pre="", cols=None):
    use = use or ("    if (threadIdx.x == 0) {\n        total[0] = v;\n    }\n    __syncthreads();\n"
                  f"    o[blockIdx.x * {block} + threadIdx.x] = x[blockIdx.x * {block} + threadIdx.x] * total[0];\n")
    body = (f"    using BlockReduce = cub::BlockReduce<{cls}, {n_class}>;\n"
            "    __shared__ typename BlockReduce::TempStorage store;\n    __shared__ float total[1];\n"
            f"    float v = x[blockIdx.x * {block} + threadIdx.x];\n{pre}"
            f"    v = BlockReduce(store).Reduce(v, {op}, {valid});\n{use}")
    return text(body, block, cols, libs)


SQUARES = ("    float v = x[blockIdx.x * 4 + threadIdx.x];\n    v = v * v;\n")
ONE_ROW = ("    if (threadIdx.x == 0) {\n        o[blockIdx.x] = v;\n    }\n")

FAITHFUL_REDUCE = {
    "a block written as a row of a two-dimensional launch": (reduced().replace("block 4", "block dim3(4, 1)"), scaled_by_row_sum(2, 4)),
    "a block smaller than a warp": (reduced(), scaled_by_row_sum(2, 4)),
    "a class of the reduction written with the size of a float": (reduced(n_class="8 * sizeof(float)"), scaled_by_row_sum(2, 4)),
    "the size of an int as an array bound beside a reduction": (
        reduced(pre="    float w[sizeof(int)];\n    w[3] = 1.0f;\n    v = v * w[3];\n"), scaled_by_row_sum(2, 4)),
    "two full warps, n = N": (reduced(64, 64), scaled_by_row_sum(2, 64)),
    "two warps of a class of 1024": (reduced(64, 1024), scaled_by_row_sum(2, 64)),
    "one full warp": (reduced(32, 32), scaled_by_row_sum(2, 32)),
    "a block of 40 threads: a warp and a part": (reduced(40, 64), scaled_by_row_sum(2, 40)),
    "the operator written out, a float held for the thread": (
        reduced(op="cuda::std::plus<>{}", use=("    float s = v;\n    if (threadIdx.x == 0) {\n        total[0] = s;\n    }\n"
                                               "    __syncthreads();\n    o[blockIdx.x * 4 + threadIdx.x] = x[blockIdx.x * 4 + "
                                               "threadIdx.x] * total[0];\n")),
        scaled_by_row_sum(2, 4)),
    "a sum of squares kept by the first thread": (
        text("    using BlockReduce = cub::BlockReduce<float, 32>;\n    __shared__ typename BlockReduce::TempStorage store;\n"
             "    float v = x[blockIdx.x * 4 + threadIdx.x];\n    v = v * v;\n"
             "    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n" + ONE_ROW, 4, 4, LIBS, out_cols=1),
        row_sums(2, 4)),
    "the result used in an expression by the first thread": (
        text("    using BlockReduce = cub::BlockReduce<float, 32>;\n    __shared__ typename BlockReduce::TempStorage store;\n"
             "    float v = x[blockIdx.x * 4 + threadIdx.x];\n    v = v * v;\n"
             "    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n"
             "    if (threadIdx.x == 0) {\n        o[blockIdx.x] = v * 0.5f + 1.0f;\n    }\n", 4, 4, LIBS, out_cols=1),
        Program([x_of(2, 4)], [Def("o", ("v0",), (2,), Add(Mul(Sum("v2", 4, Mul(Read("x", (V0, V2)), Read("x", (V0, V2)))),
                                                                  Const(0.5)), Const(1.0)))], ["o"])),
}


def partial(body):
    """A reduction of a row's squares, then `body`."""
    return text("    using BlockReduce = cub::BlockReduce<float, 32>;\n    __shared__ typename BlockReduce::TempStorage store;\n"
                "    float v = x[blockIdx.x * 4 + threadIdx.x];\n    v = v * v;\n"
                "    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n" + body, 4, 4, LIBS, out_cols=1)


WRONG_REDUCE = {
    "the reduction is of something else": (reduced(pre="    v = v * 2.0f;\n"), scaled_by_row_sum(2, 4)),
    "another total": (reduced(use="    if (threadIdx.x == 0) {\n        total[0] = v + 1.0f;\n    }\n    __syncthreads();\n"
                              "    o[blockIdx.x * 4 + threadIdx.x] = x[blockIdx.x * 4 + threadIdx.x] * total[0];\n"),
                      scaled_by_row_sum(2, 4)),
    "the sum of the lanes of the block, not of the first warp's": (
        reduced(64, 1024, use=("    if (threadIdx.x == 0) {\n        total[0] = v;\n    }\n    __syncthreads();\n"
                               "    o[blockIdx.x * 64 + threadIdx.x] = x[blockIdx.x * 64 + threadIdx.x] * total[0];\n")),
        scaled_by_row_sum(2, 64, 2.0)),
}

FIRST_ONLY = "the result of a block reduction is read by the first thread of the block only"
def sized_by(what):
    use = (f"    int n = {what};\n    if (threadIdx.x == 0) {{\n        total[0] = v;\n    }}\n    __syncthreads();\n"
           "    o[blockIdx.x * 4 + threadIdx.x] = x[blockIdx.x * 4 + threadIdx.x] * total[0] * (float)n;\n")
    return reduced(use=use)


ONE_DIMENSIONAL = "a block whose block is one-dimensional|one-dimensional"
REFUSED_REDUCE = {
    "the size of the storage": (sized_by("sizeof(store)"), scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "the size of the storage's class": (sized_by("sizeof(typename BlockReduce::TempStorage)"), scaled_by_row_sum(2, 4),
                                        "sizeof and alignof are read for"),
    "the size of the reduction's class": (sized_by("sizeof(BlockReduce)"), scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "the size of the operator": (sized_by("sizeof(CubAddOp)"), scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "the alignment of the reduction's class": (sized_by("alignof(BlockReduce)"), scaled_by_row_sum(2, 4),
                                               "sizeof and alignof are read for"),
    "the size of the storage, as an array bound": (
        reduced(pre="    float w[sizeof(store)];\n    w[0] = 1.0f;\n    v = v * w[0];\n"), scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "the size of the storage's class, as the bound of a shared array": (
        reduced(pre="    __shared__ float w[sizeof(typename BlockReduce::TempStorage)];\n    w[0] = 1.0f;\n    v = v * w[0];\n"),
        scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "the size of the storage's class, in the class of the reduction": (
        reduced(n_class="32 * sizeof(typename cub::BlockReduce<float, 32>::TempStorage)"), scaled_by_row_sum(2, 4),
        "sizeof and alignof are read for"),
    "the size of the storage's class, as a template argument": (
        reduced(libs=LIBS + "template <int N>\nstruct Holder {\n    static constexpr int n = N;\n};\n",
                pre="    float w[Holder<sizeof(typename cub::BlockReduce<float, 32>::TempStorage)>::n];\n    w[0] = 1.0f;\n    v = v * w[0];\n"),
        scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "the alignment of the storage's class, in a struct": (
        reduced(libs=LIBS + "struct K {\n    static constexpr int n = alignof(cub::BlockReduce<float, 32>::TempStorage);\n};\n",
                pre="    v = v * (float)K::n;\n"),
        scaled_by_row_sum(2, 4), "sizeof and alignof are read for"),
    "a block of two dimensions": (reduced().replace("block 4", "block dim3(2, 2)"), scaled_by_row_sum(2, 4), "block is one-dimensional"),
    "a block of two dimensions, counted by both": (reduced(valid="blockDim.x * blockDim.y").replace("block 4", "block dim3(2, 2)"),
                                                   scaled_by_row_sum(2, 4), "block is one-dimensional"),
    "a block of two dimensions that is a row": (reduced().replace("block 4", "block dim3(4, 2)"), scaled_by_row_sum(2, 4),
                                                "block is one-dimensional"),
    # what the library leaves undefined: the result in a thread that is not the first
    "the result read by every thread": (
        reduced(use="    o[blockIdx.x * 4 + threadIdx.x] = v;\n"), scaled_by_row_sum(2, 4), FIRST_ONLY),
    "the result read by the threads after the first": (
        reduced(use="    if (threadIdx.x > 0) {\n        total[0] = v;\n    }\n    __syncthreads();\n"
                    "    o[blockIdx.x * 4 + threadIdx.x] = x[blockIdx.x * 4 + threadIdx.x] * total[0];\n"),
        scaled_by_row_sum(2, 4), FIRST_ONLY),
    "the result read by the second thread": (
        reduced(use="    if (threadIdx.x == 1) {\n        total[0] = v;\n    }\n    __syncthreads();\n"
                    "    o[blockIdx.x * 4 + threadIdx.x] = x[blockIdx.x * 4 + threadIdx.x] * total[0];\n"),
        scaled_by_row_sum(2, 4), "compares one index with a constant"),
    "the result added to a float of every thread": (
        reduced(use="    float w = v + 1.0f;\n    o[blockIdx.x * 4 + threadIdx.x] = w;\n"), scaled_by_row_sum(2, 4), FIRST_ONLY),
    "the result in a maximum": (
        reduced(use="    float w = fmaxf(v, 1.0f);\n    o[blockIdx.x * 4 + threadIdx.x] = w;\n"), scaled_by_row_sum(2, 4), FIRST_ONLY),
    "the result returned by a helper": (
        reduced(use="    o[blockIdx.x * 4 + threadIdx.x] = same(v);\n",
                libs=LIBS + "__device__ float same(float a) {\n    return a;\n}\n"), scaled_by_row_sum(2, 4), FIRST_ONLY),
    "the result in a struct of every thread": (
        reduced(use="    S s;\n    s.a = v;\n    o[blockIdx.x * 4 + threadIdx.x] = s.a;\n",
                libs=LIBS + "struct S {\n    float a;\n};\n"), scaled_by_row_sum(2, 4), FIRST_ONLY),
    "the result read by the threads of a lower half": (
        reduced(use="    if (threadIdx.x < 2) {\n        o[blockIdx.x * 4 + threadIdx.x] = v;\n    }\n"), scaled_by_row_sum(2, 4),
        FIRST_ONLY),
    # n and N
    "fewer valid threads than there are": (reduced(valid="2"), scaled_by_row_sum(2, 4), "given 2 valid threads"),
    "valid threads that depend on the thread": (reduced(valid="threadIdx.x + 1"), scaled_by_row_sum(2, 4), "given a variable number of valid threads"),
    "more valid threads than there are": (reduced(valid="8"), scaled_by_row_sum(2, 4), "given 8 valid threads"),
    "a class that is not a multiple of 32": (reduced(n_class=48), scaled_by_row_sum(2, 4), "multiple of 32 up to 1024"),
    "a class of more than 1024": (reduced(n_class=2048), scaled_by_row_sum(2, 4), "multiple of 32 up to 1024"),
    "a block larger than the class": (reduced(64, 32), scaled_by_row_sum(2, 64), "the block no larger"),
    "a class of ints": (reduced(cls="int"), scaled_by_row_sum(2, 4), "names the type"),
    # the call
    "another operator": (reduced(op="cuda::std::plus<float>{}"), scaled_by_row_sum(2, 4), "a block reduction is"),
    "no count": (reduced().replace("Reduce(v, CubAddOp{}, blockDim.x)", "Reduce(v, CubAddOp{})"), scaled_by_row_sum(2, 4), "clang"),
    "another method": (reduced().replace(".Reduce(v, CubAddOp{}, blockDim.x)", ".Sum(v)"), scaled_by_row_sum(2, 4), "clang"),
    "a reduction in a branch": (
        reduced().replace("    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n",
                          "    if (blockIdx.x == 0) {\n        v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n    }\n"),
        scaled_by_row_sum(2, 4), "outside loops, branches and calls"),
    "a reduction in a loop": (
        reduced().replace("    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n",
                          "    for (int k = 0; k < 2; k++) {\n        v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n    }\n"),
        scaled_by_row_sum(2, 4), "outside loops, branches and calls"),
    "the storage used twice": (
        reduced().replace("    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n",
                          "    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n"
                          "    v = BlockReduce(store).Reduce(v, CubAddOp{}, blockDim.x);\n"),
        scaled_by_row_sum(2, 4), "once"),
    "the storage of another class": (
        reduced().replace("    __shared__ typename BlockReduce::TempStorage store;\n",
                          "    __shared__ typename cub::BlockReduce<float, 64>::TempStorage store;\n"),
        scaled_by_row_sum(2, 4), "clang"),
    # the headers
    "the class without its header": (reduced(libs="#include <cuda/std/functional>\nusing CubAddOp = cuda::std::plus<>;\n"),
                                     scaled_by_row_sum(2, 4), "names cub::BlockReduce|includes"),
    "the operator without its header": (reduced(libs="#include <cub/block/block_reduce.cuh>\nusing CubAddOp = cuda::std::plus<>;\n"),
                                        scaled_by_row_sum(2, 4), "names cuda::std::plus<void>"),
    "a #define beside the library": (reduced(libs=LIBS + "#define FOUR 4\n"), scaled_by_row_sum(2, 4), "has no `#define`"),
    "a name that is a macro of the library": (
        reduced(pre="    float CUB_PTX_ARCH = 1.0f;\n    v = v * CUB_PTX_ARCH;\n"), scaled_by_row_sum(2, 4),
        "a macro of the library headers"),
    "a name the library reserves": (
        reduced(pre="    float _CCCL_x = 1.0f;\n    v = v * _CCCL_x;\n"), scaled_by_row_sum(2, 4), "a macro of the library headers"),
}


# -- the address of a pointer ---------------------------------------------------------------------------------

UINTPTR = "typedef unsigned long long uintptr_t;\n"


def addressed(mask=15, off=0, step=8, test=None, width=2, fast="2.0f", slow="3.0f", pre="", head="", local=""):
    test = test or f"(a & {mask}) == 0"
    helper = (f"{UINTPTR}{head}__device__ void pick(float* o, const float* in) {{\n{local}"
              "    uintptr_t a = reinterpret_cast<uintptr_t>(in);\n"
              f"    bool aligned = {test};\n"
              f"    if (aligned) {{\n        o[threadIdx.x] = in[threadIdx.x] * {fast};\n        return;\n    }}\n"
              f"    o[threadIdx.x] = in[threadIdx.x] * {slow};\n}}\n")
    body = f"{pre}    pick(o + blockIdx.x * {width}, x + blockIdx.x * {step} + {off});\n"
    return text(body, width, step, helper, out_cols=width)


FAITHFUL_ADDRESS = {
    "aligned to 16 bytes": (addressed(), shifted_twice(2, 8, 2, 0)),
    "four elements on": (addressed(off=4), shifted_twice(2, 8, 2, 4)),
    "a mask of 7 and two elements on": (addressed(7, 2), shifted_twice(2, 8, 2, 2)),
    "a mask of 3 and one element on": (addressed(3, 1), shifted_twice(2, 8, 2, 1)),
    "not aligned to 16 bytes: the other path": (addressed(off=2), shifted_twice(2, 8, 2, 2, 3.0)),
    "one element on: the other path": (addressed(off=1), shifted_twice(2, 8, 2, 1, 3.0)),
    "the address masked in the test": (addressed(test="(reinterpret_cast<uintptr_t>(in) & 15) == 0"), shifted_twice(2, 8, 2, 0)),
    "the address and a size": (addressed(test="((a & 15) == 0) && ((blockDim.x & 1) == 0)"), shifted_twice(2, 8, 2, 0)),
    "an address cast to its own type": (addressed(test="((uintptr_t)(a) & 15) == 0"), shifted_twice(2, 8, 2, 0)),
    "an address masked with a 64-bit literal": (addressed(test="(a & 15ull) == 0"), shifted_twice(2, 8, 2, 0)),
    "an address in a 64-bit type by another name": (
        addressed(head="typedef unsigned long long u64;\n").replace("uintptr_t a = reinterpret_cast<uintptr_t>(in);",
                                                                      "u64 a = reinterpret_cast<u64>(in);"),
        shifted_twice(2, 8, 2, 0)),
    "an address mask with a constexpr": (addressed(test="(a & (kWidth - 1)) == 0", local="    constexpr int kWidth = 16;\n"),
                                         shifted_twice(2, 8, 2, 0)),
}
WRONG_ADDRESS = {
    "the test flipped": (addressed(test="(a & 15) != 0"), shifted_twice(2, 8, 2, 0)),
    "one element on, the slow path is read as the fast": (addressed(off=1), shifted_twice(2, 8, 2, 1)),
    "the fast path's constant": (addressed(fast="4.0f"), shifted_twice(2, 8, 2, 0)),
    "a mask that counts bytes as elements": (addressed(off=4, test="(a & 31) == 0"), shifted_twice(2, 8, 2, 4)),
}
REFUSED_ADDRESS = {
    "a mask past what the launcher promises": (addressed(31), shifted_twice(2, 8, 2, 0), "masked with at most 15"),
    "a mask that is not a power of two less one": (addressed(12), shifted_twice(2, 8, 2, 0), "a power of two less one"),
    "an address that depends on the thread": (
        addressed(pre="", test="(a & 15) == 0").replace("pick(o + blockIdx.x * 2, x + blockIdx.x * 8 + 0)",
                                                         "pick(o + blockIdx.x * 2, x + threadIdx.x)"),
        shifted_twice(2, 8, 2, 0), "compares one index with a constant|a condition on the lane or the block"),
    "an address that depends on the block": (
        addressed(step=2), shifted_twice(2, 2, 2, 0), "compares one index with a constant|a condition on the lane or the block"),
    "an address added to": (addressed(test="(a + 1) == 0"), shifted_twice(2, 8, 2, 0), "an address \\(uintptr_t\\)"),
    "an address passed on": (addressed(test="id(a) == 0", head="__device__ int id(uintptr_t v) {\n    return 0;\n}\n"),
                             shifted_twice(2, 8, 2, 0), "an address \\(uintptr_t\\)"),
    "an address kept as an int": (addressed(test="((int)(a) & 15) == 0"), shifted_twice(2, 8, 2, 0),
                                     "unsupported conversion IntegralCast from addr"),
    "an address of the thread's own memory": (
        addressed().replace("pick(o + blockIdx.x * 2, x + blockIdx.x * 8 + 0)",
                            "float w[2];\n    w[0] = x[0];\n    w[1] = x[1];\n    pick(o + blockIdx.x * 2, w)"),
        shifted_twice(2, 8, 2, 0), "the address of a pointer is read for a pointer into a float or int buffer"),
    "an address that is a 32-bit number": (addressed().replace("typedef unsigned long long uintptr_t;",
                                                              "typedef unsigned int uintptr_t;"), shifted_twice(2, 8, 2, 0),
                                           "clang"),
}


# -- a lane loop -------------------------------------------------------------------------------------------------

def laned(block=2, n=8, step="blockDim.x", start="threadIdx.x", cols=None, bound="<"):
    body = ("    float acc = 0.0f;\n"
            f"    for (int i = {start}; i {bound} {n}; i += {step}) {{\n        acc += x[blockIdx.x * {cols or n} + i];\n    }}\n"
            f"    o[blockIdx.x * {block} + threadIdx.x] = acc;\n")
    return text(body, block, cols or n, out_cols=block)


FAITHFUL_LANE = {
    "a block written dim3(2, 1)": (laned(2, 8).replace("block 2", "block dim3(2, 1)"), lane_sums(2, 2, 4)),
    "four elements a lane": (laned(2, 8), lane_sums(2, 2, 4)),
    "two elements a lane": (laned(4, 8), lane_sums(2, 4, 2)),
    "one element a lane": (laned(4, 4), twice(2, 4, 1.0)),
    "a step that is a constant": (laned(2, 8, "2"), lane_sums(2, 2, 4)),
    "a bound that is one past": (laned(2, 7, bound="<=", cols=8), lane_sums(2, 2, 4)),
}
WRONG_LANE = {
    "a step that skips elements": (laned(2, 8, "4"), lane_sums(2, 2, 4)),
}
REFUSED_LANE = {
    "a block of two dimensions": (laned(2, 8).replace("block 2", "block dim3(2, 2)"), lane_sums(2, 2, 4), "runs between constants"),
    "lanes that run different numbers of iterations": (laned(2, 7), lane_sums(2, 2, 4), "runs between constants"),
    "a start that is not the lane": (laned(2, 8, start="threadIdx.x + 1"), lane_sums(2, 2, 4), "runs between constants"),
    "a step of one": (laned(2, 8, "1"), lane_sums(2, 2, 4), "runs between constants"),
}


# -- lambdas and function templates -------------------------------------------------------------------------------

EACH = ("template <typename Op>\n__device__ void each(const float* in, int n, int tid, int stride, Op&& op) {\n"
        "    for (int i = tid; i < n; i += stride) {\n        op(in[i]);\n    }\n}\n")


def lambdaed(decl="    auto add = [&acc](const float& v) {\n        acc += v * v;\n    };\n", call="each(x + blockIdx.x * 8, 8, threadIdx.x, "
             "blockDim.x, add);", head=EACH, block=2, store="acc", cols=8):
    body = f"    float acc = 0.0f;\n{decl}    {call}\n    o[blockIdx.x * {block} + threadIdx.x] = {store};\n"
    return text(body, block, cols, head, out_cols=block)


def squares_per_lane(rows, width, per, k=1.0):
    at = IBin("+", V1, IBin("*", V2, IConst(width)))
    sq = Mul(Read("x", (V0, at)), Read("x", (V0, at)))
    body = Sum("v2", per, sq)
    return Program([x_of(rows, width * per)], [Def("o", ("v0", "v1"), (rows, width), Mul(body, Const(k)) if k != 1.0 else body)], ["o"])


def two_squares(rows, width, per):
    """o[r, t] = the sum of x[r, t + width * j]^2 over j < per, plus the same over the next `per` columns' worth."""
    def part(first):
        at = IBin("+", IConst(first), IBin("+", V1, IBin("*", V2, IConst(width))))
        return Sum("v2", per, Mul(Read("x", (V0, at)), Read("x", (V0, at))))
    return Program([x_of(rows, 4 * width)], [Def("o", ("v0", "v1"), (rows, width), Add(part(0), part(2 * width)))], ["o"])


FAITHFUL_LAMBDA = {
    "a float captured by reference, in a template": (lambdaed(), squares_per_lane(2, 2, 4)),
    "a lambda called in the kernel": (
        lambdaed("    auto add = [&acc](float v) {\n        acc += v * v;\n    };\n",
                 "for (int i = 0; i < 4; i++) {\n        add(x[blockIdx.x * 8 + i * 2 + threadIdx.x]);\n    }", head=""),
        squares_per_lane(2, 2, 4)),
    "a float captured by value": (
        lambdaed("    float k = 2.0f;\n    auto add = [&acc, k](const float& v) {\n        acc += k * v * v;\n    };\n"),
        squares_per_lane(2, 2, 4, 2.0)),
    "two lambdas, two floats": (
        lambdaed("    float acc2 = 0.0f;\n    auto add = [&acc](const float& v) {\n        acc += v * v;\n    };\n"
                 "    auto twice = [&acc2](const float& v) {\n        acc2 += v * v;\n    };\n",
                 "each(x + blockIdx.x * 8, 4, threadIdx.x, blockDim.x, add);\n    each(x + blockIdx.x * 8 + 4, 4, threadIdx.x, "
                 "blockDim.x, twice);", store="acc + acc2"), two_squares(2, 2, 2)),
    "a lambda that returns a value": (
        lambdaed("    auto sq = [](float v) {\n        return v * v;\n    };\n",
                 "for (int i = 0; i < 4; i++) {\n        acc += sq(x[blockIdx.x * 8 + i * 2 + threadIdx.x]);\n    }", head=""),
        squares_per_lane(2, 2, 4)),
    "a function passed a float to add to": (
        lambdaed("    auto add = [&acc](const float& v) {\n        acc += v * v;\n    };\n",
                 "each(x + blockIdx.x * 8, 8, threadIdx.x, blockDim.x, add);",
                 head=EACH.replace("op(in[i]);", "op(in[i]);\n        op(0.0f);")), squares_per_lane(2, 2, 4)),
}
WRONG_LAMBDA = {
    "the lambda adds something else": (lambdaed("    auto add = [&acc](const float& v) {\n        acc += v;\n    };\n"),
                                       squares_per_lane(2, 2, 4)),
    "the lambda overwrites what it captured": (
        lambdaed("    auto add = [&acc](const float& v) {\n        acc = v * v;\n    };\n"), squares_per_lane(2, 2, 4)),
}
REFUSED_LAMBDA = {
    "a default capture": (lambdaed("    auto add = [&](const float& v) {\n        acc += v * v;\n    };\n"), squares_per_lane(2, 2, 4),
                          "captures variables by name"),
    "a capture by copy of everything": (lambdaed("    auto add = [=](const float& v) {\n        float w = v * v + acc;\n    };\n"),
                                        squares_per_lane(2, 2, 4), "captures variables by name"),
    "a mutable lambda": (lambdaed("    auto add = [&acc](const float& v) mutable {\n        acc += v * v;\n    };\n"),
                         squares_per_lane(2, 2, 4), "not `mutable`"),
    "an int captured by reference": (
        lambdaed("    int c = 0;\n    auto add = [&acc, &c](const float& v) {\n        acc += v * v;\n        c += 1;\n    };\n"),
        squares_per_lane(2, 2, 4), "only a float local"),
    "a closure copied": (
        lambdaed("    auto add0 = [&acc](const float& v) {\n        acc += v * v;\n    };\n    auto add = add0;\n"),
        squares_per_lane(2, 2, 4), "made by a lambda expression"),
    "a const float& that names the thread's own array": (
        lambdaed("    float w[2];\n    w[0] = 0.0f;\n    w[1] = 1.0f;\n    auto add = [&acc](const float& v) {\n        acc += v * v;\n    };\n",
                 "add(w[1]);"), squares_per_lane(2, 2, 4), "const float&"),
    "a lambda that returns from inside a loop": (
        lambdaed("    auto add = [&acc](const float& v) {\n        for (int j = 0; j < 2; j++) {\n            acc += v * v;\n            "
                 "return;\n        }\n    };\n"), squares_per_lane(2, 2, 4), "returns|unsupported"),
}


# -- a function that returns inside a branch ------------------------------------------------------------------------

def returning(cond="true", other="2.0f", first="3.0f"):
    helper = ("__device__ void put(float* o, const float* x, int c) {\n"
              f"    if ({cond}) {{\n        o[threadIdx.x] = x[threadIdx.x] * {first};\n        return;\n    }}\n"
              f"    o[threadIdx.x] = x[threadIdx.x] * {other};\n}}\n")
    return text("    put(o + blockIdx.x * 2, x + blockIdx.x * 2, 1);\n", 2, 2, helper)


FAITHFUL_RETURN = {
    "the branch taken": (returning("true"), twice(2, 2, 3.0)),
    "the branch not taken": (returning("false"), twice(2, 2, 2.0)),
    "a condition on a constant": (returning("c == 1"), twice(2, 2, 3.0)),
    "a condition on a size": (returning("blockDim.x == 2"), twice(2, 2, 3.0)),
    "a condition that is false": (returning("c == 2"), twice(2, 2, 2.0)),
}
WRONG_RETURN = {
    "the branch not taken, the other constant": (returning("false", other="5.0f"), twice(2, 2, 2.0)),
    "a return that does not skip": (returning("true", first="3.0f"), twice(2, 2, 2.0)),
}
REFUSED_RETURN = {
    "a branch some threads take": (returning("threadIdx.x == 0"), twice(2, 2, 3.0),
                                   "compares one index with a constant|a condition on the lane or the block"),
    "a branch on the block": (returning("blockIdx.x == 0"), twice(2, 2, 3.0),
                              "compares one index with a constant|a condition on the lane or the block"),
    "a return in a loop": (
        text("    put(o + blockIdx.x * 2, x + blockIdx.x * 2);\n", 2, 2,
             "__device__ void put(float* o, const float* x) {\n    for (int j = 0; j < 2; j++) {\n        o[threadIdx.x] = x[threadIdx.x];\n"
             "        return;\n    }\n}\n"), twice(2, 2, 1.0), "returns from a branch that every thread takes"),
}


# -- small readings -------------------------------------------------------------------------------------------------

def chain(rows, n, k, squared=False):
    """o[r, 0] = x[r, 0] * k + x[r, 1] * k + ... for n columns (each squared first, when `squared`)."""
    def term(j):
        a = Read("x", (V0, IConst(j)))
        return Mul(Mul(a, a) if squared else a, Const(k))
    out = term(0)
    for j in range(1, n):
        out = Add(out, term(j))
    return Program([x_of(rows, n)], [Def("o", ("v0", "v1"), (rows, 1), out)], ["o"])


def accumulated_by_a_helper(op="+=", n=2, factor="2.0f", squared=False):
    """A helper called in a loop of the kernel, `a[0] op v` into the kernel's own array, which the loop does not unroll over."""
    head = f"__device__ void put(float* a, float v) {{\n    a[0] {op} v;\n}}\n"
    item = f"x[blockIdx.x * {n} + i]"
    arg = f"{item} * {item} * {factor}" if squared else f"{item} * {factor}"
    body = (f"    float acc[1];\n    acc[0] = 0.0f;\n    for (int i = 0; i < {n}; i++) {{\n        put(acc, {arg});\n    }}\n"
            "    o[blockIdx.x] = acc[0];\n")
    return text(body, 1, n, head, out_cols=1)


def accumulated_in_a_loop(op="+=", factor="", tiles=False):
    """The same helper, called in a loop the proof keeps as a loop (a lane-strided one), or in a loop with a barrier (`tiles`)."""
    head = f"__device__ void put(float* a, float v) {{\n    a[0] {op} v;\n}}\n"
    if tiles:
        loop, item, sync = "int i = 0; i < 4; i++", "x[blockIdx.x * 8 + i * 2 + threadIdx.x]", "        __syncthreads();\n"
    else:
        loop, item, sync = "int i = threadIdx.x; i < 8; i += blockDim.x", "x[blockIdx.x * 8 + i]", ""
    body = (f"    float acc[1];\n    acc[0] = 0.0f;\n    for ({loop}) {{\n        put(acc, {item} * {item}{factor});\n{sync}    }}\n"
            "    o[blockIdx.x * 2 + threadIdx.x] = acc[0];\n")
    return text(body, 2, 8, head, out_cols=2)


FAITHFUL_SMALL = {
    "a helper called in a lane-strided loop, adding to the kernel's array": (accumulated_in_a_loop(), squares_per_lane(2, 2, 4)),
    "sizeof of int and unsigned, alignof of float": (
        text("    constexpr int w = sizeof(int) + sizeof(unsigned) + alignof(float);\n    bool big = (w == 12);\n"
             "    if (big) {\n        o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + threadIdx.x] * 2.0f;\n    }\n", 2, 2),
        twice(2, 2)),
    "a scalar in shared memory": (
        text("    __shared__ float s;\n    if (threadIdx.x == 0) {\n        s = 2.0f;\n    }\n    __syncthreads();\n"
             "    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + threadIdx.x] * s;\n", 2, 2), twice(2, 2)),
    "constexpr and bool locals": (
        text("    constexpr int w = 4 * sizeof(float);\n    bool big = (w == 16) && (blockDim.x == 2);\n"
             "    if (big) {\n        o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + threadIdx.x] * 2.0f;\n    }\n", 2, 2),
        twice(2, 2)),
    "rsqrtf": (text("    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + threadIdx.x] * rsqrtf(4.0f) * 4.0f;\n", 2, 2),
               twice(2, 2)) if False else (
        text("    o[blockIdx.x * 2 + threadIdx.x] = rsqrtf(x[blockIdx.x * 2 + threadIdx.x]);\n", 2, 2),
        Program([x_of(2, 2)], [Def("o", ("v0", "v1"), (2, 2), Fn("recip", Fn("sqrt", Read("x", (V0, V1)))))], ["o"])),
    "min and max of ints": (
        text("    int bd = blockDim.x;\n    int a = min(3, bd);\n    int b = max(a, 1);\n"
             "    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + b - 2 + threadIdx.x] * 2.0f;\n", 2, 2), twice(2, 2)),
    "a float passed by pointer to a function that accumulates in a loop": (
        text("    float acc[1];\n    acc[0] = 0.0f;\n    sums(acc, x + blockIdx.x * 2);\n"
             "    o[blockIdx.x * 2 + threadIdx.x] = acc[0] * 0.5f * x[blockIdx.x * 2 + threadIdx.x] * 0.0f + x[blockIdx.x * 2 + threadIdx.x] * 2.0f;\n",
             2, 2, "__device__ void sums(float* acc, const float* in) {\n    for (int j = 0; j < 2; j++) {\n        acc[0] += in[j];\n    }\n}\n"),
        twice(2, 2)),
    "a helper called in a loop, adding to the kernel's array": (accumulated_by_a_helper(), chain(2, 2, 2.0)),
    "a helper called in a loop, three times, by 0.5": (accumulated_by_a_helper(n=3, factor="0.5f"), chain(2, 3, 0.5)),
    "a helper called in a loop, squares": (accumulated_by_a_helper(squared=True, factor="1.0f"), chain(2, 2, 1.0, True)),
    "a struct with __align__": (
        text("    V v = *reinterpret_cast<const V*>(x + blockIdx.x * 2);\n    V w;\n    w.val[0] = v.val[0] * 2.0f;\n"
             "    w.val[1] = v.val[1] * 2.0f;\n    *reinterpret_cast<V*>(o + blockIdx.x * 2) = w;\n", 1, 2,
             "struct __align__(2 * sizeof(float)) V {\n    float val[2];\n};\n"), twice(2, 2)),
}
WRONG_SMALL = {
    "max of ints that is one for both threads, read as the thread": (
        text("    int t = threadIdx.x;\n    int a = max(t, 1);\n    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + a - 1];\n", 2, 2),
        twice(2, 2)),
    "constexpr and bool locals, the condition false": (
        text("    constexpr int w = 4 * sizeof(float);\n    bool big = (w == 8) && (blockDim.x == 2);\n"
             "    if (big) {\n        o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + threadIdx.x] * 2.0f;\n    }\n", 2, 2),
        twice(2, 2)),
    "a helper called in a lane-strided loop, overwriting the kernel's array": (accumulated_in_a_loop("="), squares_per_lane(2, 2, 4)),
    "a helper called in a lane-strided loop, subtracting": (accumulated_in_a_loop("-="), squares_per_lane(2, 2, 4)),
    "a helper called in a lane-strided loop, adding twice what it should": (
        accumulated_in_a_loop(factor=" * 2.0f"), squares_per_lane(2, 2, 4)),
    "a helper called in a loop, overwriting the kernel's array": (accumulated_by_a_helper("="), chain(2, 2, 2.0)),
    "a helper called in a loop, subtracting": (accumulated_by_a_helper("-="), chain(2, 2, 2.0)),
    "a helper called in a loop, adding another factor": (accumulated_by_a_helper(factor="3.0f"), chain(2, 2, 2.0)),
    "a helper called in a loop, overwriting, three times": (accumulated_by_a_helper("=", n=3, factor="0.5f"), chain(2, 3, 0.5)),
    "a float passed by pointer to a function, overwritten in its loop": (
        text("    float acc[1];\n    acc[0] = 0.0f;\n    sums(acc, x + blockIdx.x * 2);\n"
             "    o[blockIdx.x * 2 + threadIdx.x] = acc[0];\n", 2, 2,
             "__device__ void sums(float* acc, const float* in) {\n    for (int j = 0; j < 2; j++) {\n        acc[0] = in[j];\n    }\n}\n"),
        twice(2, 2)),
}
def sized(what):
    return text(f"    int n = {what};\n    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + threadIdx.x] * (float)n;\n", 2, 2)


SIZED = "sizeof and alignof are read for the type float, int or unsigned"
REFUSED_SMALL = {
    "a helper that writes the kernel's array, called in a loop with a barrier": (
        accumulated_in_a_loop(tiles=True), squares_per_lane(2, 2, 4), "written in straight-line code or in a loop short enough"),
    "a helper that overwrites the kernel's array, called in a loop with a barrier": (
        accumulated_in_a_loop("=", tiles=True), squares_per_lane(2, 2, 4), "written in straight-line code or in a loop short enough"),
    "the size of a double": (sized("sizeof(double)"), twice(2, 2, 1.0), SIZED),
    "the size of a pointer": (sized("sizeof(float*)"), twice(2, 2, 1.0), SIZED),
    "the size of a short": (sized("sizeof(short)"), twice(2, 2, 1.0), SIZED),
    "the size of an expression": (sized("sizeof(x[0])"), twice(2, 2, 1.0), SIZED),
    "the size of a name for a type": (sized("sizeof(f32)").replace("__global__", "typedef float f32;\n__global__"),
                                      twice(2, 2, 1.0), SIZED),
    "the alignment of a double": (sized("alignof(double)"), twice(2, 2, 1.0), SIZED),
    "a bool that depends on the thread": (
        text("    bool first = threadIdx.x == 0;\n    if (first) {\n        o[blockIdx.x * 2 + threadIdx.x] = 1.0f;\n    }\n", 2, 2),
        twice(2, 2), "a bool is a condition that is the same for every thread|compares one index with a constant|"
                                                                  "a condition on the lane or the block of a thread"),
    "max of ints that depends on the thread": (
        text("    int t = threadIdx.x;\n    int a = max(t, 1);\n    o[blockIdx.x * 3 + threadIdx.x] = x[blockIdx.x * 3 + a - 1];\n", 3, 3),
        twice(2, 3), "which is larger depends on the thread"),
    "a const float& that names an element of the thread's own array": (
        text("    float w[1];\n    w[0] = x[blockIdx.x * 2 + threadIdx.x];\n    o[blockIdx.x * 2 + threadIdx.x] = twice(w[0]);\n", 2, 2,
             "__device__ float twice(const float& v) {\n    return v * 2.0f;\n}\n"),
        twice(2, 2), "a const float& is passed"),
    "an & of an int that may be negative": (
        text("    int a = (int)threadIdx.x - 1;\n    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + (a & 1)];\n", 2, 2),
        twice(2, 2), "cannot be negative|go below zero|a constant"),
}


# -- the tables -------------------------------------------------------------------------------------------------

FAITHFUL = {**{f"reduce: {k}": v for k, v in FAITHFUL_REDUCE.items()},
            **{f"address: {k}": v for k, v in FAITHFUL_ADDRESS.items()},
            **{f"lane loop: {k}": v for k, v in FAITHFUL_LANE.items()},
            **{f"lambda: {k}": v for k, v in FAITHFUL_LAMBDA.items()},
            **{f"return: {k}": v for k, v in FAITHFUL_RETURN.items()},
            **{f"small: {k}": v for k, v in FAITHFUL_SMALL.items()}}
WRONG = {**{f"reduce: {k}": v for k, v in WRONG_REDUCE.items()},
         **{f"address: {k}": v for k, v in WRONG_ADDRESS.items()},
         **{f"lane loop: {k}": v for k, v in WRONG_LANE.items()},
         **{f"lambda: {k}": v for k, v in WRONG_LAMBDA.items()},
         **{f"return: {k}": v for k, v in WRONG_RETURN.items()},
         **{f"small: {k}": v for k, v in WRONG_SMALL.items()}}
REFUSED = {**{f"reduce: {k}": v for k, v in REFUSED_REDUCE.items()},
           **{f"address: {k}": v for k, v in REFUSED_ADDRESS.items()},
           **{f"lane loop: {k}": v for k, v in REFUSED_LANE.items()},
           **{f"lambda: {k}": v for k, v in REFUSED_LAMBDA.items()},
           **{f"return: {k}": v for k, v in REFUSED_RETURN.items()},
           **{f"small: {k}": v for k, v in REFUSED_SMALL.items()}}


@pytest.mark.parametrize("name", FAITHFUL)
def test_the_faithful_kernel_is_proved(name):
    src, spec = FAITHFUL[name]
    v = gate(src, spec)
    assert v.ok and v.stage == "proved" and v.claim, (v.stage, v.detail)


@pytest.mark.parametrize("name", WRONG)
def test_a_kernel_that_computes_something_else_is_not_proved(name):
    src, spec = WRONG[name]
    v = gate(src, spec)
    assert not v.ok and v.stage in ("prove", "front-end") and v.claim is None, (v.stage, v.detail)


@pytest.mark.parametrize("name", REFUSED)
def test_what_is_not_read_is_refused(name):
    src, spec, why = REFUSED[name]
    v = gate(src, spec)
    assert not v.ok and v.stage == "front-end", (v.stage, v.detail)
    assert re.search(why, v.detail), v.detail


def _nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    return nvrtc


def test_every_text_compiles_under_nvrtc():
    """A text that NVRTC rejects shows nothing. (The texts that clang is refused, or that name a header or a
    class that does not exist, are the ones whose refusal is the point; they are compiled as well where NVRTC accepts
    the text at all, and the others are left out by name.)"""
    nvrtc = _nvrtc()
    not_cuda = {"reduce: another method", "reduce: no count", "reduce: a class of ints", "reduce: the class without its header",
                "reduce: the operator without its header", "reduce: a name that is a macro of the library",
                "reduce: a name the library reserves", "reduce: the storage of another class",
                "reduce: a block larger than the class", "reduce: a class that is not a multiple of 32",
                "reduce: a class of more than 1024", "reduce: a #define beside the library",
                "address: an address that is a 32-bit number", "address: a mask past what the launcher promises",
                "lambda: a closure copied", "lambda: a mutable lambda"}
    for table in (FAITHFUL, WRONG, REFUSED):
        for name, entry in table.items():
            if table is REFUSED and name in not_cuda:
                continue
            ok, log, _ = nvrtc.compile_cuda(entry[0])
            assert ok, (name, log)


# -- the benchmark itself, as the launcher would compile it -----------------------------------------------------------

def rms_spec():
    """ret[t, c] = input[t, c] / sqrt(sum_j input[t, j]^2 / 8 + 1e-6) * weight[c], from the op's definition."""
    from lemma.core import Fn, real_literal
    inp = lambda j: Read("input", (V0, j))                                        # noqa: E731
    mean = Mul(Sum("v2", 8, Mul(inp(V2), inp(V2))), Const(0.125))
    scale = Fn("recip", Fn("sqrt", Add(mean, Const(real_literal(1e-06)))))
    body = Mul(Mul(inp(V1), scale), Read("weight", (V1,)))
    return Program([Input("input", (2, 8)), Input("weight", (8,))], [Def("ret", ("v0", "v1"), (2, 8), body)], ["ret"])


def benchmark():
    return (HERE / "vllm-rmsnorm" / "kernel.cu").read_text()


def test_the_benchmark_kernel_is_proved_and_its_plan_names_what_it_took_for_granted():
    v = gate(benchmark(), rms_spec())
    assert v.ok and v.stage == "proved", (v.stage, v.detail)
    plan = v.plan
    assert plan.alignment == 16
    lines = "\n".join(plan.assumes)
    assert f"CUB_VERSION == {library_macros.VERSION}" in lines and "sizeof(void*) == 8" in lines
    assert "sizeof(&vectorize_read_with_alignment" not in lines       # a template: its name is not probed, see the doc


def test_the_benchmark_text_and_its_assumptions_compile_under_nvrtc():
    nvrtc = _nvrtc()
    v = gate(benchmark(), rms_spec())
    assert v.ok, v.detail
    ok, log, _ = nvrtc.compile_cuda(gpu.agreed(benchmark(), v.plan))
    assert ok, log


# -- the library, as the headers on disk say ---------------------------------------------------------------------------

def _headers():
    nvrtc = _nvrtc()
    dirs = nvrtc.include_dirs()
    if not any((pathlib.Path(d) / "cub" / "block" / "block_reduce.cuh").is_file() for d in dirs):
        pytest.skip("the CUB headers are not installed")
    return dirs


def test_the_macro_names_are_those_of_the_headers_installed():
    """No name of a text may be a macro of the headers: the list is what the headers `#define`, and the version is
    the one that was read."""
    dirs = _headers()
    assert library_macros.library_names(dirs) <= library_macros.NAMES
    version = next(re.search(r"#define CUB_VERSION (\d+)", (pathlib.Path(d) / "cub" / "version.cuh").read_text())[1]
                   for d in dirs if (pathlib.Path(d) / "cub" / "version.cuh").is_file())
    assert int(version) == library_macros.VERSION


def test_the_model_declares_what_the_headers_declare():
    """The prelude's `cub::BlockReduce` and `cuda::std::plus` are the headers': the template parameters and their
    defaults, the enumerators of the algorithms, `TempStorage`, the constructor from a storage and the method that
    takes (input, operator, num_valid), and a `plus<void>` that is no template of its own."""
    dirs = _headers()
    cub = next((pathlib.Path(d) / "cub" / "block" / "block_reduce.cuh").read_text() for d in dirs
               if (pathlib.Path(d) / "cub" / "block" / "block_reduce.cuh").is_file())
    squeeze = lambda s: re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", s))      # noqa: E731
    flat = squeeze(cub)
    assert "template <typename T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS, " \
           "int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0> class BlockReduce" in flat
    assert "enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_RAKING, BLOCK_REDUCE_WARP_REDUCTIONS" in flat
    assert re.search(r"T Reduce\(T input, ReductionOp reduction_op, int num_valid\)", flat)
    assert re.search(r"BlockReduce\(TempStorage& temp_storage\)", flat)
    assert "struct TempStorage : Uninitialized<_TempStorage>" in flat
    prelude = squeeze(clang.PRELUDE)
    assert ("template <typename T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS, "
            "int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0> class BlockReduce") in prelude
    assert ("enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_RAKING, "
            "BLOCK_REDUCE_WARP_REDUCTIONS }") in prelude
    functional = next((pathlib.Path(d) / "cuda" / "std" / "__functional" / "operations.h").read_text() for d in dirs
                      if (pathlib.Path(d) / "cuda" / "std" / "__functional" / "operations.h").is_file())
    assert "struct _CCCL_TYPE_VISIBILITY_DEFAULT plus<void>" in squeeze(functional)
    assert re.search(r"template <class _Tp = void> struct _CCCL_TYPE_VISIBILITY_DEFAULT plus", squeeze(functional)) or \
        re.search(r"template <class _Tp(?: = void)?> struct _CCCL_TYPE_VISIBILITY_DEFAULT plus", squeeze(functional))
    assert "template <class T = void> struct plus {};" in prelude and "template <> struct plus<void> {};" in prelude


def test_a_converted_argument_is_read_only_where_nvrtc_has_one_function_of_the_name():
    """`Plan.assumes` has `static_assert(sizeof(&f) > 0)` for a function called with an integer converted to another
    type (`threadIdx.x`, unsigned, for an int): taking the address of a name of several functions is ill-formed."""
    nvrtc = _nvrtc()
    one = "__device__ int pick(int a) {\n    return a;\n}\n"
    ok, log, _ = nvrtc.compile_cuda(one + "namespace lemma_agree {\nstatic_assert(sizeof(&pick) > 0, \"x\");\n}\n")
    assert ok, log
    two = "__device__ int abs(unsigned a) {\n    return 0;\n}\n"            # NVRTC has abs(int) and more
    ok, log, _ = nvrtc.compile_cuda(two + "namespace lemma_agree {\nstatic_assert(sizeof(&abs) > 0, \"x\");\n}\n")
    assert not ok and "abs" in log, log


def test_a_plan_for_a_converted_argument_asserts_one_function():
    src = text("    o[blockIdx.x * 2 + threadIdx.x] = x[blockIdx.x * 2 + pick(threadIdx.x)] * 2.0f;\n", 2, 2,
               "__device__ int pick(int t) {\n    return t;\n}\n")
    v = gate(src, twice(2, 2))
    assert v.ok and "static_assert(sizeof(&pick) > 0" in "\n".join(v.plan.assumes), v.detail


# -- the launcher's alignment ----------------------------------------------------------------------------------------

def test_the_plan_of_an_address_says_what_it_read_and_the_launcher_holds_it():
    v = gate(*FAITHFUL["address: aligned to 16 bytes"])
    assert v.ok and v.plan.alignment == 16
    assert "sizeof(void*) == 8" in "\n".join(v.plan.assumes)
    assert gate(*FAITHFUL["small: a scalar in shared memory"]).plan.alignment == 1       # nothing read of addresses
    assert gpu._guaranteed(32, "a buffer") == 32
    with pytest.raises(RuntimeError, match="not a multiple of 16 bytes"):
        gpu._guaranteed(36, "a buffer")
    assert gpu._guaranteed(36, "a buffer", 1) == 36                # the proof read nothing of it: nothing to hold
    assert kernels.ALIGNED == gpu.ALIGNMENT == 16


def test_a_kernel_that_reads_addresses_is_not_read_on_several_gpus():
    src = FAITHFUL["address: aligned to 16 bytes"][0].replace("// lemma: launch", "// lemma: ranks x 2\n// lemma: launch")
    v = gate(src, shifted_twice(2, 8, 2, 0))
    assert not v.ok and v.stage == "front-end", (v.stage, v.detail)
