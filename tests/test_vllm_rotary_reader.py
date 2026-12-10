"""What the reader learned for vllm-rotary (Fortuna-laboratories/lemma#52), one construct at a time.

Each is a faithful mini-kernel proved end to end against its spec, and mutants of it, one token
away, that compute something else on the GPU: the reader refuses them, or the prover leaves them
unproved, and the test says which and why. Every text compiles under NVRTC
(`test_every_text_compiles_under_nvrtc`, where NVRTC is installed): a kernel NVRTC rejects
would show nothing.

  * `__restrict__` on the pointer parameters of a `__device__` function, checked at each call;
  * `p != nullptr` and `p == nullptr` on a pointer parameter;
  * `long long` / `int64_t` index buffers;
  * `int a; a = e;`, a declaration without a value that is assigned before it is read;
  * a call to a function with a loop that strides from `threadIdx.x`, which the thread reads
    in the position split into block and lane;
  * the two stores of a call, a constant apart, read as one store of two lanes;
  * a buffer updated in place that each thread reads only where it writes.
"""
import importlib.util
import pathlib
import re

import pytest

from lemma import clang, prove, verify
from lemma.core import Add, Const, Def, IBin, IConst, Input, IRead, IVar, Mul, Program, Read, Select

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
V = IVar("v0")


def doubled(n):
    """o[v] = 2 * x[v]."""
    return Program([Input("x", (n,))], [Def("o", ("v0",), (n,), Mul(Read("x", (V,)), Const(2.0)))], ["o"])


def summed(n):
    """o[v] = x[v] + x[v]."""
    x = Read("x", (V,))
    return Program([Input("x", (n,))], [Def("o", ("v0",), (n,), Add(x, x))], ["o"])


def fives_and_sums():
    """Two blocks of two rows of four: o[v] is 5 where the lane (v % 4) // 2 is 0, and x[v % 2 + v // 4 * 2] twice where it is 1."""
    x = Read("x", (IBin("+", IBin("%", V, IConst(2)), IBin("*", IBin("//", V, IConst(4)), IConst(2))),))
    body = Select(IBin("//", IBin("%", V, IConst(4)), IConst(2)), IConst(0), Const(5.0), Add(x, x))
    return Program([Input("x", (8,))], [Def("o", ("v0",), (16,), body)], ["o"])


def halves_spec():
    """The two stores of a call, a constant apart: o[v] is 2 * x[v % 2 + v // 4 * 4] where the lane (v % 4) // 2
    is 0, and 2 * x[v % 2 + v // 4 * 4 + 2] where it is 1."""
    at = IBin("+", IBin("%", V, IConst(2)), IBin("*", IBin("//", V, IConst(4)), IConst(4)))
    first, second = Read("x", (at,)), Read("x", (IBin("+", at, IConst(2)),))
    body = Select(IBin("//", IBin("%", V, IConst(4)), IConst(2)), IConst(0), Mul(first, Const(2.0)),
                  Mul(second, Const(2.0)))
    return Program([Input("x", (16,))], [Def("o", ("v0",), (16,), body)], ["o"])


def gathered(n):
    """o[v] = 2 * x[idx[v]]."""
    return Program([Input("x", (n,)), Input("idx", (n,), "index", n)],
                   [Def("o", ("v0",), (n,), Mul(Read("x", (IRead("idx", (V,)),)), Const(2.0)))], ["o"])


def updated(n):
    """ret[v] = 2 * q[v], the memory of q."""
    return Program([Input("q", (n,))], [Def("ret", ("v0",), (n,), Mul(Read("q", (V,)), Const(2.0)))], ["ret"])


def kernel(body, before="", block=2, params="float* o, const float* x", head=""):
    return (f"// lemma: launch k grid 2 block {block}\n{head}{before}__global__ void k({params}) {{\n"
            f"    int i = blockIdx.x * blockDim.x + threadIdx.x;\n{body}}}\n")


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")      # proved means: Bend derived the claim itself
    yield
    verify._PROVED.clear()


def gate(src, spec):
    return verify.prove_text(spec, None, src, [])


# -- __restrict__ on the pointers of a __device__ function ---------------------------------
#
# The reader reads the function as if the word were not there, which is what it computes when
# the promise holds. Where `a` and `b` are one buffer that is written, the promise does not hold
# and NVRTC reads b[r] once, before the store of 5.0, where the reading has the second load see
# what was stored (`test_nvrtc_loads_once...`): another program than the GPU runs. So each call
# is checked, and the buffer that is written is reached by one pointer only.

PAIR_R = """__device__ void pair(float* __restrict__ a, const float* __restrict__ b, int r) {
    float t = b[r];
    a[r] = 5.0f;
    float u = b[r];
    a[r + 2] = t + u;
}
"""
# two blocks of four threads; thread k takes row k / 2 and the place k % 2 in it
PAIR_CALL = ("    for (int k = threadIdx.x; k < 4; k += blockDim.x) {\n"
             "        pair(o + blockIdx.x * 8 + (k / 2) * 4, %s + blockIdx.x * 4 + (k / 2) * 2, k %% 2);\n    }\n")
SUM2 = """__device__ void sum2(float* __restrict__ out, const float* __restrict__ a, const float* __restrict__ b, int j) {
    out[j] = a[j] + b[j];
}
"""

# -- nullptr -------------------------------------------------------------------------------

NOT_NULL = "    if (x != nullptr) {\n        o[i] = x[i] * 2.0f;\n    }\n"

# -- int64 ---------------------------------------------------------------------------------

GATHER = "    o[i] = x[idx[i]] * 2.0f;\n"
IDX_PARAMS = "float* o, const float* x, const {} idx"

# -- a declaration without a value -----------------------------------------------------------

ASSIGNED = "    int t;\n    t = 2;\n    o[i] = x[i] * (float)t;\n"

# -- a call with a loop that strides from the lane ---------------------------------------------

ROWS = """__device__ void rows(float* o, const float* x, int row) {
    for (int j = threadIdx.x; j < 4; j += blockDim.x) {
        o[row * 4 + j] = x[row * 4 + j] * 2.0f;
    }
}
"""
ROWS_CALL = "    int r = blockIdx.x;\n    rows(o, x, r);\n"

# -- the two stores of a call, a constant apart ----------------------------------------------------

HALVES = """__device__ void halves(float* a, const float* b, int r) {
    a[r] = b[r] * 2.0f;
    a[r + 2] = b[r + 2] * 2.0f;
}
"""
HALVES_CALL = ("    for (int k = threadIdx.x; k < 4; k += blockDim.x) {\n"
               "        halves(o + blockIdx.x * 8 + (k / 2) * 4, x + blockIdx.x * 8 + (k / 2) * 4, k % 2);\n    }\n")

# -- in place ----------------------------------------------------------------------------------

IN_PLACE = "    q[i] = q[i] * 2.0f;\n"


def in_place(body, block=2, before=""):
    return kernel(body, before, block, params="float* q", head="// lemma: update ret q\n")


# a struct of two floats loaded at a + r: its second cell is the neighbour's element
SPILL = """struct P { float a; float b; };
__device__ void h(float* a, int r) {
    P v = *reinterpret_cast<const P*>(a + r);
    a[r] = v.a * 2.0f;
    a[r + 2] = v.b * 2.0f;
}
"""
SPILL_CALL = ("    for (int k = threadIdx.x; k < 4; k += blockDim.x) {\n"
              "        h(q + blockIdx.x * 8 + (k / 2) * 4, k % 2);\n    }\n")
NULL_HELPER = ("__device__ void chk(const float* p, float* o, const float* x, int i) {\n"
               "    if (p != nullptr) {\n        o[i] = x[i] * 2.0f;\n    } else {\n        o[i] = 0.0f;\n    }\n}\n")

FAITHFUL = {
    "restrict: two buffers": (kernel(PAIR_CALL % "x", PAIR_R, 4), fives_and_sums()),
    "restrict: a read-only buffer reached twice": (kernel("    sum2(o, x, x, i);\n", SUM2), summed(4)),
    "nullptr: a pointer that is not null": (kernel(NOT_NULL), doubled(4)),
    "nullptr: a local that is null takes the other branch": (
        kernel("    const float* p = nullptr;\n    if (p == nullptr) {\n        o[i] = x[i] * 2.0f;\n    }\n"), doubled(4)),
    "nullptr: a thread's own array is not null": (
        kernel("    float w[2];\n    w[0] = x[i];\n    if (w != nullptr) {\n        o[i] = w[0] * 2.0f;\n    }\n"), doubled(4)),
    "int64 indices": (kernel(GATHER, params=IDX_PARAMS.format("long long*")), gathered(4)),
    "int64_t indices": (kernel(GATHER, "typedef long long int64_t;\n", params=IDX_PARAMS.format("int64_t*")), gathered(4)),
    "a declaration, then its value": (kernel(ASSIGNED), doubled(4)),
    "a call with a lane loop": (kernel(ROWS_CALL, ROWS), doubled(8)),
    "the two stores of a call, a constant apart": (kernel(HALVES_CALL, HALVES, 4), halves_spec()),
    "in place": (in_place(IN_PLACE), updated(4)),
}

# what reads as another program: left unproved
WRONG = {
    "nullptr: passed to a helper, which takes the other branch": (
        kernel("    chk(nullptr, o, x, i);\n", NULL_HELPER), doubled(4)),
    "the two stores of a call: another constant": (
        kernel(HALVES_CALL, HALVES.replace("b[r + 2] * 2.0f", "b[r + 2] * 3.0f"), 4), halves_spec()),
    "a call with a lane loop: another constant": (kernel(ROWS_CALL, ROWS.replace("* 2.0f", "* 3.0f")), doubled(8)),
    "a declaration, then its value: another value": (kernel(ASSIGNED.replace("t = 2", "t = 3")), doubled(4)),
    "int64 indices: the next row": (kernel("    o[i] = x[(idx[i] + 1) % 4] * 2.0f;\n", params=IDX_PARAMS.format("long long*")),
                                    gathered(4)),
    "in place: another constant": (in_place(IN_PLACE.replace("2.0f", "3.0f")), updated(4)),
}

# what the reader does not read, and why
REFUSED = {
    # a restrict pointer may not share what is written
    "restrict: one buffer written, reached by two": (
        kernel(PAIR_CALL % "o", PAIR_R, 4), fives_and_sums(),
        "pair: its pointer parameters a and b all reach o, one of them __restrict__ and one that may write it"),
    "restrict: the written buffer is the second read-only one": (
        kernel("    sum2(o, x, o, i);\n", SUM2), summed(4),
        "sum2: its pointer parameters out and b all reach o, one of them __restrict__ and one that may write it"),
    "restrict: a pointer into the thread's own array": (
        kernel("    float w[8];\n    w[0] = x[i];\n    pair(w, x, 0);\n    o[i] = w[0];\n", PAIR_R), doubled(4),
        "pair has __restrict__ pointer parameters, which are checked only for pointers into the kernel's buffers"),
    # a pointer reaches a helper only as a parameter of pointer type: a struct holds none, so no
    # accessor can carry a second way to a buffer past the `__restrict__` check
    "restrict: a pointer inside a struct passed by value": (
        kernel("    T t;\n    t.p = o;\n    h(o, t, i);\n",
               "struct T { float* p; };\n__device__ void h(float* __restrict__ a, T b, int r) {\n"
               "    a[r] = 5.0f;\n    a[r + 2] = b.p[r];\n}\n", 2),
        doubled(4), "struct T: field p has type `float \\*`"),
    "restrict: on a local pointer": (
        kernel("    float* __restrict__ p = o;\n    p[i] = x[i] * 2.0f;\n"), doubled(4), "'__restrict__' is reserved"),
    # nullptr is compared to a pointer, nothing else
    "nullptr: a pointer compared with another": (
        kernel("    if (x != o) {\n        o[i] = x[i] * 2.0f;\n    }\n"), doubled(4),
        "a pointer is compared only with nullptr"),
    "nullptr: a pointer that is null, so that nothing is stored": (
        kernel(NOT_NULL.replace("!=", "==")), doubled(4), "no launch computes all of o"),
    "nullptr: read through": (
        kernel("    const float* p = nullptr;\n    o[i] = p[0] * 2.0f;\n"), doubled(4), "unsupported subscript"),
    # int64 indices are read at their bound
    "int64 indices: past the buffer": (
        kernel("    o[i] = x[idx[i] + 1] * 2.0f;\n", params=IDX_PARAMS.format("long long*")), gathered(4),
        "reading x: index may reach"),
    "int64: a buffer stored to": (
        "// lemma: launch k grid 2 block 2\n__global__ void k(float* o, const float* x, long long* idx) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n    idx[i] = 1;\n    o[i] = x[i] * 2.0f;\n}\n",
        gathered(4), "parameter idx has type int\\*; parameters are float\\* or int\\* buffers"),
    # an int that is read before it is assigned
    "a declaration, read before its value": (kernel("    int t;\n    o[i] = x[i] * (float)t;\n"), doubled(4),
                                             "t is read before it has a value"),
    "a declaration, a value on one branch only": (
        kernel("    int t;\n    if (i == 1) {\n        t = 2;\n    }\n    o[i] = x[i] * (float)t;\n"), doubled(4),
        "t is read before it has a value"),
    # the lane loop
    "a call with a lane loop: a hole in the row": (kernel(ROWS_CALL, ROWS.replace("j < 4", "j < 3")), doubled(8),
                                                    "store to o: the index q2 \\* 4 \\+ q4 skips or repeats elements"),
    "a call with a lane loop: every thread, every element": (
        kernel(ROWS_CALL, ROWS.replace("j += blockDim.x", "j += 1")), doubled(8), "strides from the thread's own index"),
    "a call with a lane loop: rows that overlap": (
        kernel(ROWS_CALL, ROWS.replace("row * 4 + j] = x", "row * 3 + j] = x")), doubled(8),
        "store to o: the index q2 \\* 3 \\+ q4 skips or repeats elements"),
    # the two stores a constant apart
    "the two stores of a call: overlapping": (
        kernel(HALVES_CALL, HALVES.replace("a[r + 2]", "a[r + 1]"), 4), halves_spec(),
        "is not a row-major position of the thread and the loops around the store"),
    "the two stores of a call: a hole": (
        kernel(HALVES_CALL, HALVES.replace("a[r + 2]", "a[r + 3]"), 4), halves_spec(),
        "is not a row-major position of the thread and the loops around the store"),
    # in place: only where the thread writes
    "in place: the next element": (in_place("    q[i] = q[(i + 1) % 4] * 2.0f;\n"), updated(4),
                                   "the launch that stores a row of q reads nothing from it"),
    "in place: the first element, for every thread": (in_place("    q[i] = q[0] * 2.0f;\n"), updated(4),
                                                      "the launch that stores a row of q reads nothing from it"),
    "in place: another thread's element, read before a barrier": (
        in_place("    float a = q[(i + 1) % 4];\n    __syncthreads();\n    q[i] = a * 2.0f;\n"), updated(4),
        "the launch that stores a row of q reads nothing from it"),
    "in place: read after the store": (in_place("    q[i] = q[i] * 2.0f;\n    q[i] = q[i] * 1.0f;\n"), updated(4),
                                       "two stores write the same elements of q|the launch that stores a row of q"),
    "in place: a struct load that reaches the neighbour's element": (
        in_place(SPILL_CALL, 4, SPILL), updated(16),
        "the launch that stores a row of q reads nothing from it"),
    "in place: the neighbour's element, read after a barrier": (
        kernel("    q[i] = q[i] * 2.0f;\n    __syncthreads();\n    o[i] = q[(i + 1) % 4];\n", "", 2,
               params="float* q, float* o", head="// lemma: update ret q\n"), updated(4),
        "q is read in the launch that writes it, and blocks do not wait for each other"),
    "in place: __ldg of the buffer written": (
        in_place("    q[i] = __ldg(q + i) * 2.0f;\n"), updated(4),
        "q is read with __ldg and written by the same launch"),
}


@pytest.mark.parametrize("name", FAITHFUL)
def test_the_faithful_kernel_is_proved(name):
    src, spec = FAITHFUL[name]
    v = gate(src, spec)
    assert v.ok and v.stage == "proved" and v.claim, (v.stage, v.detail)


@pytest.mark.parametrize("name", WRONG)
def test_a_kernel_that_computes_something_else_is_not_proved(name):
    src, spec = WRONG[name]
    v = gate(src, spec)
    assert not v.ok and v.stage == "prove" and v.claim is None, (v.stage, v.detail)


@pytest.mark.parametrize("name", REFUSED)
def test_what_is_not_read_is_refused(name):
    src, spec, why = REFUSED[name]
    v = gate(src, spec)
    assert not v.ok and v.stage == "front-end", (v.stage, v.detail)
    assert re.search(why, v.detail), v.detail


def test_an_int64_buffer_is_stored_as_eight_bytes():
    """The launcher allocates what the plan says; a buffer read as `long long` is not four bytes."""
    v = gate(kernel(GATHER, params=IDX_PARAMS.format("long long*")), gathered(4))
    assert v.ok and v.plan.elements["idx"] == "int64", v.plan.elements
    v = gate(kernel(GATHER, params=IDX_PARAMS.format("int*")), gathered(4))
    assert v.ok and v.plan.elements["idx"] == "int", v.plan.elements


def _nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    return nvrtc


def test_every_text_compiles_under_nvrtc():
    nvrtc = _nvrtc()
    for table in (FAITHFUL, WRONG, REFUSED):
        for name, entry in table.items():
            ok, log, _ = nvrtc.compile_cuda(entry[0])
            assert ok, (name, log)


def test_nvrtc_loads_once_where_a_restrict_pointer_promises_nothing_else_writes():
    """In the refused text `pair(o + .., o + .., r)` (`restrict: one buffer written, reached by two`),
    `a[r]` is stored between two reads of `b[r]`: with `__restrict__` NVRTC reads `b[r]` once and,
    without the word, twice. The two are different programs on the GPU while the reader sees one
    text, which is why a call that reaches the written buffer twice is refused."""
    nvrtc = _nvrtc()
    src = REFUSED["restrict: one buffer written, reached by two"][0]
    with_restrict = nvrtc.compile_cuda(src)[2]
    without = nvrtc.compile_cuda(src.replace("__restrict__ ", ""))[2]
    loads = lambda ptx: len(re.findall(r"ld\.global", ptx))      # noqa: E731
    assert with_restrict and without and loads(with_restrict) == 1 and loads(without) == 2, (
        loads(with_restrict), loads(without))
