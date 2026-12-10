"""A `__device__` helper called from a kernel that is read lane by lane (one with `__shfl_xor_sync`).

The helper forms of the reader (a block-stride loop in a call, two stores a constant apart, an input updated in
place) were made for kernels read one thread at a time; the warp reader (`_Warps`) puts the lanes' stores together
itself and checks an in-place update with its own rule. Here the two meet. Each kernel sums a row with a butterfly
and scales the row by the sum: the faithful ones are proved, and each mutant is refused or left unproved, at the
stage and with the message asserted. Every text compiles under NVRTC.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"

SPEC = """import lemma as lm


@lm.compile
def f(x):
    return x * x.sum(-1, keepdim=True)


f(lm.rand(1, %d))
"""
BUTTERFLY = "    for (int m = 1; m < 32; m *= 2) s += __shfl_xor_sync(0xffffffff, s, m);\n"

# two stores a constant apart, made by the helper, in the lanes below 16
PAIR = ("// lemma: launch k grid 1 block 32\n"
        "__device__ void pair(float* a, const float* b, float s, int r) {\n"
        "    a[r] = b[r] * s;\n    a[r + 16] = b[r + 16] * s;\n}\n"
        "__global__ void k(float* ret, const float* x) {\n"
        "    int lane = threadIdx.x;\n    float s = x[lane];\n" + BUTTERFLY +
        "    if (lane < 16) {\n        pair(ret, x, s, lane);\n    }\n}\n")
# a block-stride loop in the helper, two elements to a lane
STRIDE = ("// lemma: launch k grid 1 block 32\n"
          "__device__ void row(float* o, const float* x, float s) {\n"
          "    for (int j = threadIdx.x; j < 64; j += blockDim.x) {\n        o[j] = x[j] * s;\n    }\n}\n"
          "__global__ void k(float* ret, const float* x) {\n"
          "    int lane = threadIdx.x;\n    float s = x[lane] + x[lane + 32];\n" + BUTTERFLY +
          "    row(ret, x, s);\n}\n")
# the input updated in place: each lane scales its own element
IN_PLACE = ("// lemma: launch k grid 1 block 32\n// lemma: update ret q\n"
            "__device__ void h(float* a, float s, int r) {\n    a[r] = a[r] * s;\n    a[r + 16] = a[r + 16] * s;\n}\n"
            "__global__ void k(float* q) {\n"
            "    int lane = threadIdx.x;\n    float s = q[lane];\n" + BUTTERFLY +
            "    if (lane < 16) {\n        h(q, s, lane);\n    }\n}\n")
OWN = ("// lemma: launch k grid 1 block 32\n// lemma: update ret q\n"
       "__device__ void h(float* a, float s, int r) {\n    a[r] = a[r] * s;\n}\n"
       "__global__ void k(float* q) {\n"
       "    int lane = threadIdx.x;\n    float s = q[lane];\n" + BUTTERFLY + "    h(q, s, lane);\n}\n")

FAITHFUL = {"two stores a constant apart": (PAIR, 32), "a block-stride loop": (STRIDE, 64),
            "in place, each lane its own element": (OWN, 32)}
# name -> (text, width of the row, stage, what it says)
MUTANTS = {
    "the second store scales by another value": (PAIR.replace("b[r + 16] * s", "b[r + 16] * 2.0f"), 32, "front-end",
                                                 "are not one formula of the element's place in the row"),
    "the stride loop reads the lane's element twice": (STRIDE.replace("o[j] = x[j] * s;", "o[j] = x[j % 32] * s;"), 64,
                                                       "front-end",
                                                       "are not one formula of the element's place in the row"),
    "the stride loop leaves a hole": (STRIDE.replace("j < 64", "j < 63"), 64, "front-end",
                                      "the output ret is written once, whole, by a single store"),
    "the sum leaves out the second half": (STRIDE.replace("float s = x[lane] + x[lane + 32];", "float s = x[lane];"), 64,
                                           "prove", "not proven"),
    "in place, a lane reads after it has stored": (
        IN_PLACE, 32, "front-end", "q is updated in place: lane 0 reads an element that it does not store"),
}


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


def run(work, text, width):
    spec = SPEC % width
    if "update ret q" in text:
        spec = spec.replace("def f(x)", "def f(q)").replace("x * x.sum(-1", "q * q.sum(-1")
    (work / "spec.py").write_text(spec)
    (work / "kernel.cu").write_text(text)
    return cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "f"])


@pytest.mark.parametrize("name", FAITHFUL)
def test_the_kernel_is_proved(name, work, capsys):
    text, width = FAITHFUL[name]
    assert run(work, text, width) == cli.PROVED, capsys.readouterr().out


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    text, width, stage, why = MUTANTS[name]
    assert run(work, text, width) == cli.REFUSED
    out = capsys.readouterr().out
    assert f"stage  {stage}" in out and why in out, out


def test_every_text_compiles_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, text in [(n, t) for n, (t, _) in FAITHFUL.items()] + [(n, m[0]) for n, m in MUTANTS.items()]:
        ok, log, _ = nvrtc.compile_cuda(text)
        assert ok, (name, log)
