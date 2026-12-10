"""The production kernel openfold-softmax, proved as it stands.

OpenFold's attn_softmax_inplace_: one warp per row, each lane owning one or two columns of a
33-column row in a register array, the row maximum and the row sum taken by `__shfl_xor_sync`
butterflies, the result written back over the input. The files are read from
benchmarks/production/openfold-softmax unchanged. Mutants of the kernel, one token or one line
away, compute something else or are not a warp the reader can follow, and are refused: each
at the stage and with the reason asserted below.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
PORT = HERE / "openfold-softmax"
MAX = "mask *= 2) {\n        val = max("
SUM = "mask *= 2) {\n        val += "
STORE = "static_cast<float>(__fdividef(buf[i], warp_sum));\n        }"

# name -> (the text, the text in its place, where the verifier stops, what it says)
MUTANTS = {
    # the butterfly: every lane must end with every lane's value, once
    "the max butterfly multiplies by 3": (MAX, MAX.replace("*= 2", "*= 3"), "front-end", "not one formula of the element"),
    "the max butterfly starts at 2": ("mask = 1; mask < 32; " + MAX, "mask = 2; mask < 32; " + MAX, "front-end",
                                      "not one formula of the element"),
    "the sum butterfly stops at 16": ("mask < 32; " + SUM, "mask < 16; " + SUM, "front-end", "not one formula of the element"),
    "the sum shuffles by 0": ("val += __shfl_xor_sync(0xffffffff, val, mask);",
                              "val += __shfl_xor_sync(0xffffffff, val, 0);", "front-end", "not one formula of the element"),
    "the max shuffle has width 16": ("val = max(val, __shfl_xor_sync(0xffffffff, val, mask));",
                                     "val = max(val, __shfl_xor_sync(0xffffffff, val, mask, 16));", "front-end",
                                     "width 32"),
    "the sum shuffle names 31 lanes": ("val += __shfl_xor_sync(0xffffffff, val, mask);",
                                       "val += __shfl_xor_sync(0xfffffffe, val, mask);", "front-end",
                                       "the mask 0xffffffff"),
    "a lane returns before the shuffles": ("float buf[32];", "float buf[32];\n    if (threadidx_y == 5) return;",
                                           "front-end", "a lane has returned while 31 wait at a shuffle"),
    "blocks of 200 threads": ("grid 2 block 128", "grid 2 block 200", "front-end", "blocks of whole warps"),
    # minus infinity: the start of a maximum, and nothing else
    "minus infinity starts the sum": ("float thread_sum = 0.f;", "float thread_sum = -1 * CUDART_INF_F;",
                                      "front-end", "is used in a sum"),
    "plus infinity starts the max": ("float thread_max = -1 * CUDART_INF_F;", "float thread_max = 1 * CUDART_INF_F;",
                                     "front-end", "infinity is read as -INF"),
    "infinity alone starts the max": ("float thread_max = -1 * CUDART_INF_F;", "float thread_max = CUDART_INF_F;",
                                      "front-end", "infinity is read as -INF"),
    "minus one over infinity": ("float thread_max = -1 * CUDART_INF_F;", "float thread_max = -1 / CUDART_INF_F;",
                                "front-end", "infinity is read as -INF"),
    "twice minus infinity": ("float thread_max = -1 * CUDART_INF_F;", "float thread_max = -2 * CUDART_INF_F;",
                             "front-end", "infinity is read as -INF"),
    "the max is a min": ("val = max(val, __shfl_xor_sync(0xffffffff, val, mask));",
                         "val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));", "front-end",
                         "-infinity is the identity of max"),
    "the lanes' max is not combined": ("float warp_max = WarpAllReduceMax(thread_max);", "float warp_max = thread_max;",
                                       "front-end", "not one formula of the element"),
    "the lanes' sum is not combined": ("float warp_sum = WarpAllReduceSum(thread_sum);", "float warp_sum = thread_sum;",
                                       "front-end", "not one formula of the element"),
    "the shift is the lane's own max": ("buf[i] = __expf(buf[i] - warp_max);", "buf[i] = __expf(buf[i] - thread_max);",
                                        "front-end", "not one formula of the element"),
    "the divisor is the lane's own sum": ("__fdividef(buf[i], warp_sum)", "__fdividef(buf[i], thread_sum)",
                                          "front-end", "not one formula of the element"),
    # the sum is not the sum
    "each lane adds one column": ("thread_sum += buf[i];", "thread_sum += buf[0];", "prove", "not proven"),
    "the sum divides by the max": ("__fdividef(buf[i], warp_sum)", "__fdividef(buf[i], warp_max)", "prove",
                                   "not proven"),
    # the columns: every one read and written once, by the lane that owns it
    "(cols + 30) / 32 leaves column 32 out": ("int cols_per_thread = (cols + 31) / 32;",
                                              "int cols_per_thread = (cols + 30) / 32;", "front-end",
                                              "skips or repeats elements"),
    "the last lane takes no column": ("cols_this_thread = cols - cols_per_thread * last_y;", "cols_this_thread = 0;",
                                      "front-end", "skips or repeats elements"),
    "the last lane takes two columns": ("cols_this_thread = cols - cols_per_thread * last_y;",
                                        "cols_this_thread = cols_per_thread;", "front-end",
                                        "past the end of a buffer of 198"),
    "the next lane takes the last column": ("if (threadidx_y == last_y) {", "if (threadidx_y == last_y + 1) {",
                                            "front-end", "past the end of a buffer of 198"),
    "a lane's two columns are swapped": ("int idx = lane_id * cols_per_thread + i;",
                                         "int idx = lane_id * cols_per_thread + (cols_this_thread - 1 - i);",
                                         "front-end", "not one formula of the element"),
    # in place: an element is read by the lane that writes it, before it writes it
    "row_input[idx + 1] is read": ("buf[i] = static_cast<float>(row_input[idx]);",
                                   "buf[i] = static_cast<float>(row_input[idx + 1]);", "front-end",
                                   "past the end of a buffer of 198"),
    "the result is written one place on": ("row_output[lane_id * cols_per_thread + i] =",
                                           "row_output[lane_id * cols_per_thread + i + 1] =", "front-end",
                                           "reads an element that it does not store"),
    "an element is read again after it is stored": (STORE, STORE + "\n        for (int i = 0; i < cols_this_thread; i++) {"
                                                    "\n            buf[i] = row_input[lane_id * cols_per_thread + i];"
                                                    "\n        }", "front-end", "reads an element that it does not store, "
                                                    "or reads one after it has stored"),
    # the rows: a warp for each, and no other
    "five rows": ("const long long rows = 6;", "const long long rows = 5;", "front-end", "rewrites input whole and once"),
    "seven rows": ("const long long rows = 6;", "const long long rows = 7;", "front-end",
                   "past the end of a buffer of 198"),
}


# Changes that leave what the kernel computes alone (benchmarks/production/mutate.py reports them as survivors, and
# NOTES.md explains each one): they are proved, and compile under NVRTC like the rest.
EQUIVALENTS = {
    # the offsets 2, 3, 5, 9, 17 are independent over GF(2): every lane still meets every lane once
    "the max butterfly shuffles by mask + 1": ("val = max(val, __shfl_xor_sync(0xffffffff, val, mask));",
                                                "val = max(val, __shfl_xor_sync(0xffffffff, val, (mask) + 1));"),
    "the sum butterfly shuffles by mask + 1": ("val += __shfl_xor_sync(0xffffffff, val, mask);",
                                                "val += __shfl_xor_sync(0xffffffff, val, (mask) + 1);"),
    # last_y = 1: lane 0 takes columns 0 and 1, lane 1 the other 31, the rest none
    "last_y is cols % cols_per_thread": ("int last_y = (cols / cols_per_thread);", "int last_y = (cols % cols_per_thread);"),
    # the lane that is last_y has been handled by the branch before
    "lanes from last_y on take none, last_y included": ("else if (threadidx_y > last_y) {", "else if (threadidx_y >= last_y) {"),
}


def mutant(name):
    old, new = (MUTANTS.get(name) or EQUIVALENTS[name])[:2]
    text = (PORT / "kernel.cu").read_text()
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    prover_overlay.reset_prover()
    (tmp_path / "spec.py").write_bytes((PORT / "spec.py").read_bytes())
    (tmp_path / "kernel.cu").write_bytes((PORT / "kernel.cu").read_bytes())
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()
    assert verify.CLI_HOOK is None


def test_the_kernel_is_proved_as_it_stands(work, capsys):
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "attn_softmax_inplace"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")
    (kernel,) = work.glob(".lemma/attn_softmax_inplace-*")
    candidate = (kernel / "candidate.lm").read_text()
    # the 32 lanes' butterflies were read as the row reductions they are: a maximum and a sum of the 33 columns
    assert candidate.count("max[") == 2 and candidate.count("sum[") == 1 and "[v2:33]" in candidate, candidate


@pytest.mark.parametrize("name", EQUIVALENTS)
def test_a_change_that_computes_the_same_is_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "attn_softmax_inplace"]) == cli.PROVED


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "attn_softmax_inplace"]) == cli.REFUSED
    out = capsys.readouterr().out
    _, _, stage, why = MUTANTS[name]
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


def test_the_kernel_and_its_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, src in [("kernel.cu", (PORT / "kernel.cu").read_text()), *((n, mutant(n)) for n in (*MUTANTS, *EQUIVALENTS))]:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
