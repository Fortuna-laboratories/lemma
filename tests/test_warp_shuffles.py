"""Warp shuffles and minus infinity, read in two small kernels (the large one is in test_production_openfold_softmax).

`rs` sums a row of 32 with one warp: a butterfly of `__shfl_xor_sync` with masks 1, 2, 4, 8, 16, after which every lane
holds the sum of the whole row. `sm` is a softmax in one thread per row that starts its maximum at `-1 * CUDART_INF_F`
and uses `max`, `__expf` and `__fdividef`. Each is proved as written, and each mutant (one token or one line away) is
refused where and why asserted: the reader follows the 32 lanes of a warp one by one, and gives a shuffle a meaning
only when every lane of the warp reaches it together and takes the value of the lane whose number differs in the
bits of a constant mask; minus infinity means the start of a maximum and nothing else. All sources compile under NVRTC.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"

ROWSUM_SPEC = """import lemma as lm


@lm.compile
def rowsum(x):
    return x.sum(-1)


rowsum(lm.rand(6, 32))
"""
ROWSUM = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
  if (lane == 0) ret[w] = v;
}
"""
ROWSUM_3_SPEC = ROWSUM_SPEC.replace("rand(6, 32)", "rand(3, 32)")
# six warps, three rows: the warps from the third on do nothing
GUARDED = """// lemma: launch rs grid 1 block 192
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  if (w < 3) {
    float v = x[w * 32 + lane];
    for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);
    if (lane == 0) ret[w] = v;
  }
}
"""
HELPER = """// lemma: launch rs grid 1 block 192
__device__ float step(float v, int m) { return v + __shfl_xor_sync(0xffffffff, v, m); }
__global__ void rs(float* ret, const float* x) {
  int w = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float v = x[w * 32 + lane];
  for (int m = 1; m < 32; m *= 2) v = step(v, m);
  if (lane == 0) ret[w] = v;
}
"""
GUARD = GUARDED[GUARDED.index("  if (w < 3) {"):GUARDED.rindex("}\n")]
READ = "  float y = x[w * 32 + lane];\n"
SOFTMAX_SPEC = """import lemma as lm
import lemma.nn.functional as F


@lm.compile
def softmax(input):
    return F.softmax(input, -1)


softmax(lm.rand(6, 33))
"""
SOFTMAX = """// lemma: launch sm grid 1 block 6
#define CUDART_INF_F __int_as_float(0x7f800000U)
__global__ void sm(float* ret, const float* input) {
  int r = threadIdx.x;
  float m = -1 * CUDART_INF_F;
  for (int c = 0; c < 33; c++) m = max(m, input[r * 33 + c]);
  float s = 0.0f;
  for (int c = 0; c < 33; c++) s += __expf(input[r * 33 + c] - m);
  for (int c = 0; c < 33; c++) ret[r * 33 + c] = __fdividef(__expf(input[r * 33 + c] - m), s);
}
"""

# the kernel -> (its spec, its name, its file); every mutant: name -> (text, text in its place, stage, what it says)
KERNELS = {"rs": (ROWSUM_SPEC, "rowsum", ROWSUM), "sm": (SOFTMAX_SPEC, "softmax", SOFTMAX),
           "rs_guarded": (ROWSUM_3_SPEC, "rowsum", GUARDED), "rs_helper": (ROWSUM_SPEC, "rowsum", HELPER)}
BUTTERFLY = "for (int m = 1; m < 32; m *= 2) v += __shfl_xor_sync(0xffffffff, v, m);"
SHUFFLE = "__shfl_xor_sync(0xffffffff, v, m)"
# the butterfly in a loop of six iterations whose last shuffles nothing; and the same with the lanes from 16 on one
# iteration behind (each lane still shuffles by 1, 2, 4, 8, 16 in this order, and all at the one call of the text)
STEPS = "for (int i = 0; i < 6; i++) {\n    int j = i;\n    %s    if (%sj < 5) v += __shfl_xor_sync(0xffffffff, v, 1 << j);\n  }"
IN_STEP = STEPS % ("", "")
OUT_OF_STEP = STEPS % ("if (lane >= 16) j = i - 1;\n    ", "j >= 0 && ")
MUTANTS = {
    # the butterfly must reach every lane once
    "m *= 3": ("rs", "m *= 2", "m *= 3", "prove", "not proven"),
    "m starts at 2": ("rs", "int m = 1", "int m = 2", "prove", "not proven"),
    "m stops at 16": ("rs", "m < 32", "m < 16", "prove", "not proven"),
    "m reaches 32": ("rs", "m < 32", "m <= 32", "front-end", "the lane mask of a shuffle is a constant below 32"),
    "shuffle of another value": ("rs", SHUFFLE, "__shfl_xor_sync(0xffffffff, x[w * 32 + lane], m)", "prove",
                                 "not proven"),
    "a maximum, not a sum": ("rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) v = max(v, __shfl_xor_sync(0xffffffff, v, m));",
                             "prove", "not proven"),
    "the first lane's value twice": ("rs", "float v = x[w * 32 + lane];", "float v = x[w * 32];", "prove", "not proven"),
    # a shuffle is read when the whole warp reaches it, with the mask and the width the reading assumes
    "the mask names 16 lanes": ("rs", "0xffffffff, v", "0xffffU, v", "front-end", "the mask 0xffffffff"),
    "the width is 16": ("rs", SHUFFLE, "__shfl_xor_sync(0xffffffff, v, m, 16)", "front-end", "width 32"),
    "the lanes meet in different iterations": ("rs", BUTTERFLY, OUT_OF_STEP, "front-end", "reach different shuffles"),
    "the shuffle is in an arm of a conditional on the lane": (
        "rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) v = lane == 3 ? v + __shfl_xor_sync(0xffffffff, v, m) : v;",
        "front-end", "a lane has returned while 1 wait at a shuffle"),
    "a function with the shuffle is called under a condition on the lane": (
        "rs_helper", "v = step(v, m);", "v = lane < 16 ? step(v, m) : v;", "front-end",
        "a lane has returned while 16 wait at a shuffle"),
    "the shuffled sum is compared": (
        "rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) v = (v + __shfl_xor_sync(0xffffffff, v, m)) > 0.0f ? "
                         "(v + __shfl_xor_sync(0xffffffff, v, m)) : 0.0f;", "front-end",
        "a value from another lane is used by max and by +, nothing else"),
    # the guard `if (w < 3)` ends the warps from the third on, when nothing follows it; whatever follows it is read by
    # all six warps, however the guard is wrapped
    "a read follows the guard": ("rs_guarded", GUARD, GUARD + READ, "front-end", "past the end of a buffer of 96"),
    "a read follows the guard in a block": ("rs_guarded", GUARD, "  {\n" + GUARD + "  }\n" + READ, "front-end",
                                            "past the end of a buffer of 96"),
    "a read follows the guard in a true conditional": ("rs_guarded", GUARD, "  if (lane < 32) {\n" + GUARD + "  }\n" + READ,
                                                       "front-end", "past the end of a buffer of 96"),
    "half the lanes shuffle": ("rs", BUTTERFLY, "for (int m = 1; m < 32; m *= 2) if (lane < 16) v += __shfl_xor_sync("
                                                "0xffffffff, v, m);", "front-end", "a lane has returned while 16 wait"),
    "a lane returns first": ("rs", "float v = x[w * 32 + lane];", "if (lane == 7) return;\n  float v = x[w * 32 + lane];",
                             "front-end", "a lane has returned while 31 wait at a shuffle"),
    "the lanes shuffle by their number": ("rs", SHUFFLE, "__shfl_xor_sync(0xffffffff, v, lane)", "front-end",
                                          "different lane masks"),
    "blocks of 200 threads": ("rs", "block 192", "block 200", "front-end", "blocks of whole warps"),
    # what is read and written stays inside the row, once
    "a lane reads the next element": ("rs", "float v = x[w * 32 + lane];", "float v = x[w * 32 + lane + 1];", "front-end",
                                      "past the end of a buffer of 192"),
    "two lanes store": ("rs", "if (lane == 0)", "if (lane < 2)", "front-end", "skip or repeat some"),
    # minus infinity starts a maximum and nothing else
    "minus infinity starts the sum": ("sm", "float s = 0.0f;", "float s = -1 * CUDART_INF_F;", "front-end", "is used in a sum"),
    "plus infinity starts the max": ("sm", "float m = -1 * CUDART_INF_F;", "float m = 1 * CUDART_INF_F;", "front-end",
                                     "infinity is read as -INF"),
    "infinity alone starts the max": ("sm", "float m = -1 * CUDART_INF_F;", "float m = CUDART_INF_F;", "front-end",
                                      "infinity is read as -INF"),
    "minus one over infinity": ("sm", "float m = -1 * CUDART_INF_F;", "float m = -1 / CUDART_INF_F;", "front-end",
                                "infinity is read as -INF"),
    "infinity and one": ("sm", "float m = -1 * CUDART_INF_F;", "float m = CUDART_INF_F + 1;", "front-end",
                         "infinity is read as -INF"),
    "not infinity: a NaN": ("sm", "0x7f800000U", "0x7f800001U", "front-end", "0x7f800000"),
    "the max is a min": ("sm", "m = max(m, input[r * 33 + c]);", "m = fminf(m, input[r * 33 + c]);", "front-end",
                         "-infinity is the identity of max"),
    "the max of a float and an int": ("sm", "m = max(m, input[r * 33 + c]);", "m = max(m, 1.0);", "front-end",
                                      "with the type of its parameter"),
    "the sum divides by the max": ("sm", ", s);", ", m);", "prove", "not proven"),
    "the max is not subtracted twice": ("sm", "__expf(input[r * 33 + c] - m), s)", "__expf(input[r * 33 + c] - s), s)",
                                        "prove", "not proven"),
}


def build(kernel, name=None):
    spec, _, text = KERNELS[kernel]
    if name is None:
        return text
    _, old, new, _, _ = MUTANTS[name]
    assert text.count(old) == 1, old
    return text.replace(old, new)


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


@pytest.mark.parametrize("kernel", KERNELS)
def test_the_kernel_is_proved(kernel, work, capsys):
    assert run(work, kernel, build(kernel)) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


def test_a_butterfly_leaves_the_sum_in_every_lane_so_any_lane_may_store_it(work, capsys):
    assert run(work, "rs", ROWSUM.replace("if (lane == 0)", "if (lane == 13)")) == cli.PROVED


def test_the_same_loop_with_every_lane_in_the_same_iteration_is_proved(work, capsys):
    assert BUTTERFLY in ROWSUM
    assert run(work, "rs", ROWSUM.replace(BUTTERFLY, IN_STEP)) == cli.PROVED


def test_the_maximum_may_start_from_the_first_element_as_well_as_from_minus_infinity(work, capsys):
    text = SOFTMAX.replace("float m = -1 * CUDART_INF_F;\n  for (int c = 0;", "float m = input[r * 33];\n  for (int c = 1;")
    assert text != SOFTMAX
    assert run(work, "sm", text) == cli.PROVED


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    kernel, _, _, stage, why = MUTANTS[name]
    assert run(work, kernel, build(kernel, name)) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


def test_the_kernels_and_their_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    sources = [(k, build(k)) for k in KERNELS] + [(n, build(MUTANTS[n][0], n)) for n in MUTANTS]
    for name, src in sources:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
