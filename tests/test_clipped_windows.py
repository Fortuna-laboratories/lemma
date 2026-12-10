"""What the torch-depthwise kernel needs of the reader (Fortuna-laboratories/lemma#52).

Tensor accessors passed by value, `__host__` and `__launch_bounds__`, CUDA's grid-stride loop
that runs once, integers that may go below zero, `x - (x / w) * w`, and branches that only
assign integers. Each comes as a faithful kernel that is proved end to end, and as mutants one
token away that compute something else on the GPU: the test says where each is stopped. Every
text compiles under NVRTC (`test_every_text_compiles_under_nvrtc`).
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, prove, verify
from lemma.core import Add, Const, Def, IBin, IConst, Input, IRead, IVar, Mul, Program, Read

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    yield
    verify._PROVED.clear()


def doubled(n):
    return Program([Input("x", (n,))], [Def("o", ("v0",), (n,), Mul(Read("x", (IVar("v0"),)), Const(2.0)))], ["o"])


def pair_sum(n):
    """o[v] = x[v] + x[v + 1]."""
    v = IVar("v0")
    return Program([Input("x", (n + 1,))], [Def("o", ("v0",), (n,), Add(Read("x", (v,)), Read("x", (IBin("+", v, IConst(1)),))))], ["o"])


def copied(n):
    return Program([Input("x", (n,))], [Def("o", ("v0",), (n,), Read("x", (IVar("v0"),)))], ["o"])


def parity(n):
    """o[v] = x[v % 2]."""
    return Program([Input("x", (2,))], [Def("o", ("v0",), (n,), Read("x", (IBin("%", IVar("v0"), IConst(2)),)))], ["o"])


def gate(src, spec):
    return verify.prove_text(spec, None, src, [])


# -- tensor accessors, __host__, __launch_bounds__ and the grid-stride loop ----------------------

ACCESSOR = """typedef long long int64_t;
class Base {
 public:
  __host__ __device__ int size(int i) const { return sizes_[i]; }
  __host__ __device__ const float* data() const { return data_; }
 protected:
  const float* data_;
  int sizes_[1];
  int strides_[1];
};
class Acc : public Base {
 public:
  using PtrType = const float*;
};
"""
STRIDE = """// lemma: launch k grid 1 block 8
__global__ void __launch_bounds__(8) k(const Acc x, float* o) {
  int64_t t = ((int64_t) blockIdx.x) * blockDim.x + threadIdx.x;
  for (int i = t; t < 4; t += blockDim.x * gridDim.x, i = t) {
    o[i] = x.data()[i] * 2.0f;
  }
}
"""
ACC = ACCESSOR + STRIDE


def swap(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


# the faithful text, then (name -> (text, stage, a word of the message))
ACCESSOR_MUTANTS = {
    "a block of 16 threads under __launch_bounds__(8)": (swap(ACC, "grid 1 block 8", "grid 1 block 16"),
                                                         "front-end", "__launch_bounds__"),
    "a bound that is not a constant": (swap(ACC, "__launch_bounds__(8)", "__launch_bounds__(sizeof(int) * 2)"), "front-end", ""),
    "two arguments to __launch_bounds__": (swap(ACC, "__launch_bounds__(8)", "__launch_bounds__(8, 2)"),
                                           "front-end", "__launch_bounds__"),
    "a stride of one: the loop runs four times": (swap(ACC, "t += blockDim.x * gridDim.x", "t += 1"),
                                                  "front-end", "at most once"),
    "a stride of 3, below the 4 elements": (swap(ACC, "t += blockDim.x * gridDim.x", "t += 3"),
                                            "front-end", "at most once"),
    "the body moves the counter": (swap(ACC, "    o[i] =", "    t = 0;\n    o[i] ="), "front-end", "at most once"),
    "the counter is read after the loop": (swap(ACC, "    o[i] = x.data()[i] * 2.0f;\n  }\n",
                                                "    o[i] = x.data()[i] * 2.0f;\n  }\n  o[0] = (float) t;\n"),
                                           "front-end", "before it has a value"),
    "the counter and the variable are not tied": (swap(ACC, ", i = t)", ", i = 0)"), "front-end", "at most once"),
    "another factor": (swap(ACC, "x.data()[i] * 2.0f", "x.data()[i] * 3.0f"), "prove", ""),
    "another element": (swap(ACC, "x.data()[i] *", "x.data()[i + 0] * x.data()[0] *"), "prove", ""),
    "the size of the tensor is read": (swap(ACC, "x.data()[i] * 2.0f", "x.data()[i] * x.size(0)"), "front-end", "method"),
    "a method that is not the pointer": (swap(ACC, "return data_; }", "return data_ + 1; }"), "front-end", "method"),
    "a field of the derived class": (swap(ACC, "using PtrType = const float*;", "int extra_;"), "front-end", "plain class"),
    "a constructor": (swap(ACC, "__host__ __device__ int size(int i) const { return sizes_[i]; }",
                           "__host__ __device__ Base() { sizes_[0] = 1; }"), "front-end", "plain class"),
    "a pointer that is not the first field": (swap(ACC, "  const float* data_;\n  int sizes_[1];",
                                                   "  int sizes_[1];\n  const float* data_;"), "front-end", ""),
}


def test_the_accessor_kernel_is_proved():
    v = gate(ACC, doubled(4))
    assert v.ok and v.stage == "proved" and v.claim, v.detail
    # NVRTC is told the layout the reader took: the pointer, then its ints, 8-aligned
    assert 'sizeof(Acc) == 16 && alignof(Acc) == 8' in "\n".join(v.plan.assumes)


@pytest.mark.parametrize("name", ACCESSOR_MUTANTS)
def test_an_accessor_mutant_is_not_proved(name):
    text, stage, word = ACCESSOR_MUTANTS[name]
    v = gate(text, doubled(4))
    assert not v.ok and v.stage == stage and v.claim is None, (v.stage, v.detail)
    if stage == "front-end":
        assert "rejected by the front-end" in v.detail and word in v.detail, v.detail


# -- integers that may be negative, remainders, and branches that assign integers ----------------

CLIP = """// lemma: launch k grid 1 block 4
__global__ void k(float* o, const float* x) {
  int t = threadIdx.x;
  int edge = t + 2 - 4;
  int stop = 2;
  if (edge >= 0) {
    stop = 2 - edge / 4;
  }
  float s = 0.0f;
  for (int k = 0; k < stop; ++k) {
    s += x[t + k];
  }
  o[t] = s;
}
"""
CLIP_MUTANTS = {
    "the clipped bound differs between threads (edge * 2)": (swap(CLIP, "edge / 4", "edge * 2"), "front-end",
                                                             "different values"),
    "the default bound differs between threads": (swap(CLIP, "int stop = 2;", "int stop = 3;"), "front-end",
                                                  "different values"),
    "the bound is the edge itself": (swap(CLIP, "2 - edge / 4", "2 - edge"), "front-end", "different values"),
    "a window of one": (swap(CLIP, "int stop = 2;", "int stop = 1;\n  stop = stop + 0;"), "front-end", "different values"),
    "a window of three reads past x": (swap(CLIP, "stop = 2 - edge / 4;", "stop = 3 - edge / 4;"), "front-end",
                                       "different values"),
}

SIGNED = """// lemma: launch k grid 1 block 4
__global__ void k(float* o, const float* x) {
  int t = threadIdx.x;
  int m = t - 1;
  o[t] = x[m + 1];
}
"""
SIGNED_MUTANTS = {
    "the negative integer is an index": (swap(SIGNED, "x[m + 1]", "x[m]"), "front-end", "below zero"),
    "a different offset back": (swap(SIGNED, "x[m + 1]", "x[m + 2]"), "front-end", ""),
    "an unsigned counter does not go below zero": (swap(SIGNED, "int m = t - 1;", "unsigned m = t - 1;"), "front-end",
                                                   "below zero"),
    "a negative integer is divided": (swap(SIGNED, "x[m + 1]", "x[(m / 2) + 1]"), "front-end", "below zero"),
}

REMAINDER = """// lemma: launch k grid 1 block 6
__global__ void k(float* o, const float* x) {
  int t = threadIdx.x;
  int q = t / 2;
  int r = t - q * 2;
  o[t] = x[r];
}
"""
REMAINDER_MUTANTS = {
    "another divisor in the product": (swap(REMAINDER, "q * 2", "q * 3"), "front-end", "below zero"),
    "another quotient": (swap(REMAINDER, "t / 2", "t / 3"), "front-end", "below zero"),
    "the quotient of another number": (swap(REMAINDER, "int q = t / 2;", "int q = (t + 1) / 2;"), "front-end",
                                       "below zero"),
}


WINDOW = """// lemma: launch k grid 1 block 4
__global__ void k(float* o, const float* x) {
  int t = threadIdx.x;
  int first = 2 - 2;
  float s = 0.0f;
  for (int k = first; k < 2; ++k) {
    s += x[t + k];
  }
  o[t] = s;
}
"""
WINDOW_MUTANTS = {
    "a window that starts below zero": (swap(WINDOW, "2 - 2", "1 - 2"), "front-end", "below zero"),
    "a window that starts at one": (swap(WINDOW, "2 - 2", "3 - 2"), "prove", ""),
    "a window that ends past x": (swap(WINDOW, "k < 2", "k < 3"), "front-end", ""),
}


@pytest.mark.parametrize(("text", "spec"), [
    pytest.param(WINDOW, pair_sum(4), id="a loop that starts at a difference"),
    pytest.param(CLIP, pair_sum(4), id="a clipped window that clips nothing"),
    pytest.param(SIGNED, copied(4), id="a negative integer made natural again"),
    pytest.param(REMAINDER, parity(6), id="x - (x / 2) * 2"),
])
def test_the_faithful_kernel_is_proved(text, spec):
    v = gate(text, spec)
    assert v.ok and v.stage == "proved" and v.claim, v.detail


@pytest.mark.parametrize(("table", "name", "spec"), [
    *((CLIP_MUTANTS, n, pair_sum(4)) for n in CLIP_MUTANTS),
    *((SIGNED_MUTANTS, n, copied(4)) for n in SIGNED_MUTANTS),
    *((REMAINDER_MUTANTS, n, parity(6)) for n in REMAINDER_MUTANTS),
    *((WINDOW_MUTANTS, n, pair_sum(4)) for n in WINDOW_MUTANTS),
], ids=lambda x: x if isinstance(x, str) else "")
def test_a_mutant_is_stopped_where_it_says(table, name, spec):
    text, stage, word = table[name]
    v = gate(text, spec)
    assert not v.ok and v.claim is None and v.stage == stage, (v.stage, v.detail)
    if stage == "front-end":
        assert "rejected by the front-end" in v.detail and word in v.detail, v.detail


def _nvrtc():
    spec = importlib.util.spec_from_file_location(
        "nvrtc_check", pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production" / "nvrtc_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.library() is None:
        pytest.skip("NVRTC is not installed")
    return module


def test_every_text_compiles_under_nvrtc():
    nvrtc = _nvrtc()
    texts = {"accessor": ACC, "clip": CLIP, "signed": SIGNED, "remainder": REMAINDER, "window": WINDOW}
    for table in (ACCESSOR_MUTANTS, CLIP_MUTANTS, SIGNED_MUTANTS, REMAINDER_MUTANTS, WINDOW_MUTANTS):
        texts.update({k: v[0] for k, v in table.items()})
    for name, src in texts.items():
        ok, log, _ = nvrtc.compile_cuda(src)
        # a few mutants are not C++ (`unsigned` aside, none is expected to fail)
        assert ok, (name, log)
