"""The production kernel torch-softmax, proved as it stands.

PyTorch's softmax_warp_forward (aten/src/ATen/native/cuda/PersistentSoftmax.cuh), instantiated for float, 64
columns, 16 rows: a warp for every two rows, each lane holding two elements of each (`float elements[2][2]`),
the maximum and the sum taken by shuffles through `WARP_SHFL_XOR` and the functors `Max_float` and `Add_float`,
and launched as the host launches it, `dim3(32, 4, 1)`, so the row of a warp is `threadIdx.y`. The files are
read from benchmarks/production/torch-softmax unchanged. Mutants of the kernel, one token or one line away,
compute something else or are not what the reader follows, and are refused: each at the stage and with the
reason asserted below. The others compute the same (a dead arm, a dimension that the launch line states as 1) and
are proved. A third kind is proved although the GPU computes something else: a shift of the row's exponent
(`exp(x)` for `exp(x - max)`) is the same softmax over the reals and overflows in fp32; see
SHIFTS_THE_REAL_MODEL_CANNOT_SEE. Everything compiles under NVRTC.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
PORT = HERE / "torch-softmax"
LAUNCH = "block dim3(32, 4, 1)"
ROW = "(blockDim.y * blockIdx.x + threadIdx.y) * WARP_BATCH"
STORE = "ret[i*element_count+it*WARP_SIZE] = elements[i][it] / sum[i];"
NAN = "ret[i*element_count+it*WARP_SIZE] = std::numeric_limits<float>::quiet_NaN();"
MAX_LOOP = "void warp_reduce_Max(float* sum) {\n    Max_float r;\n    #pragma unroll\n    for (int offset = 32 / 2;"
ADD_LOOP = "void warp_reduce_Add(float* sum) {\n    Add_float r;\n    #pragma unroll\n    for (int offset = 32 / 2;"
CALL = ("WARP_SHFL_XOR(sum[i], offset, 32);\n            sum[i] = r(sum[i], b);\n        }\n    }\n}\n\n"
        "// --- PersistentSoftmax.cuh lines 39-50: warp_reduce<float, WARP_BATCH = 2, WARP_SIZE = 32, Add>")
OUT_OF_BUFFER = "past the end of a buffer of 1024"

# name -> (the text, the text in its place, where the verifier stops, what it says); a list of texts is a list of
# replacements made together
MUTANTS = {
    # the block: X and Y are the lane and the warp of the block, and the launch line states the dimensions it uses
    "X and Y of the block are swapped": (LAUNCH, "block dim3(4, 32, 1)", "front-end", "local_batches is changed"),
    "a block of 8 warps, a grid of 2": (LAUNCH, "block dim3(32, 8, 1)", "front-end", "local_batches is changed"),
    "a grid of 3 blocks": ("grid 2 block", "grid 3 block", "front-end", "local_batches is changed"),
    "the block is one number but blockDim.y is used": (LAUNCH, "block 128", "front-end",
                                                      "states only the first 1 dimension of its block"),
    "threadIdx.z is used and the launch states two dimensions": (
        [LAUNCH, ROW], ["block dim3(32, 4)", ROW.replace("threadIdx.y", "threadIdx.y + threadIdx.z")], "front-end",
        "threadIdx.z is used, and the launch line states only the first 2 dimensions"),
    # the guard: sum == 0 of a number that is positive; any other, or the other arm, is not read
    "the guard is sum == 1": ("if (sum[i] == 0) {", "if (sum[i] == 1) {", "front-end", "a branch on a float is read only"),
    "the guard is on the maximum": ("if (sum[i] == 0) {", "if (max_value[i] == 0) {", "front-end",
                                    "a branch on a float is read only"),
    "the guard is sum != 0": ("if (sum[i] == 0) {", "if (sum[i] != 0) {", "front-end", "NaN is no real number"),
    "the arms of the guard are swapped": (NAN + "\n                } else {\n                    " + STORE,
                                          STORE + "\n                } else {\n                    " + NAN, "front-end",
                                          "NaN is no real number"),
    # the shuffles: a maximum, a sum, every lane once, the whole warp
    "the maximum is a minimum": ("return a < b ? b : a;", "return a < b ? a : b;", "front-end",
                                 "a conditional expression on values from other lanes is a maximum"),
    "the sum is a difference": ("return a + b;", "return a - b;", "front-end", "a branch on a float is read only"),
    "the sum of a lane is doubled": ("return a + b;", "return a + a;", "front-end", "a branch on a float is read only"),
    "the maximum halves by 4": (MAX_LOOP, MAX_LOOP.replace("32 / 2", "32 / 4"), "front-end",
                                "not one formula of the element's place in the row"),
    "the sum starts at 8": (ADD_LOOP, ADD_LOOP.replace("32 / 2", "32 / 4"), "front-end",
                            "not one formula of the element's place in the row"),
    "the shuffle names 16 lanes": (CALL, CALL.replace("offset, 32)", "offset, 16)"), "front-end",
                                   "read with the width 32, the whole warp"),
    "a shuffle is passed the mask 0xffff": (CALL, CALL.replace("offset, 32)", "offset, 32, 0xffffu)"), "front-end",
                                            "read with the mask 0xffffffff, every lane of the warp"),
    "the default mask is 0xffff": ("unsigned int mask = 0xffffffff)", "unsigned int mask = 0x0000ffff)", "front-end",
                                   "a default argument is a number written as one"),
    # what is read and written: every element, once, inside the buffer
    "one element a lane": ("constexpr int WARP_ITERATIONS = next_power_of_two / WARP_SIZE;",
                           "constexpr int WARP_ITERATIONS = 1;", "front-end", "skip or repeat some"),
    "one row a warp": ("constexpr int WARP_BATCH = (next_power_of_two <= 128) ? 2 : 1;",
                       "constexpr int WARP_BATCH = 1;", "front-end", "read at a position that may reach 1"),
    "the first row is not the row of the warp": (ROW, "(2 * blockIdx.x + threadIdx.y) * WARP_BATCH", "front-end",
                                                 "under different conditions or at positions that differ"),
    "the result is stored one place on": (STORE, STORE.replace("WARP_SIZE]", "WARP_SIZE + 1]"), "front-end", OUT_OF_BUFFER),
    "a row is 65 elements apart": ("const int stride = 64;", "const int stride = 65;", "front-end", OUT_OF_BUFFER),
    "src is moved one place on": ("src += idx_offset;", "src += idx_offset + 1;", "front-end", OUT_OF_BUFFER),
    "the halves of a row are 33 apart": ("src[i*element_count+it*WARP_SIZE];", "src[i*element_count+it*33];", "front-end",
                                         OUT_OF_BUFFER),
    "the rows are 15": ("const int batch_size = 16;", "const int batch_size = 15;", "front-end",
                        "local_batches is changed"),
    "the break leaves the first row": ("if (i >= local_batches)\n            break;", "if (i >= 0)\n            break;",
                                       "front-end", "no launch computes all of ret"),
    "the break leaves the second half of a row": (
        "            } else {\n                break;\n            }", "            } else {\n                break;\n"
                                                                     "            }\n            break;",
        "front-end", "skip or repeat some"),
    "the mask is a transformer mask": ("const bool is_transformer_mask = false;", "const bool is_transformer_mask = true;",
                                       "front-end", "a subtraction may go below zero"),
    # the arithmetic of the result: not the spec, and the prover says so
    "the result is divided by the maximum": ("elements[i][it] / sum[i];", "elements[i][it] / max_value[i];", "prove",
                                             "not proven"),
    "the result is multiplied by the sum": ("elements[i][it] / sum[i];", "elements[i][it] * sum[i];", "prove",
                                            "not proven"),
    "the halves of a row are stored swapped": (STORE, STORE.replace("it*WARP_SIZE]", "(1-it)*WARP_SIZE]"), "prove",
                                               "not proven"),
}


# Changes that leave what the kernel computes alone (benchmarks/production/mutate.py reports them as survivors, and
# NOTES.md explains each one): they are proved, and compile under NVRTC like the rest.
EQUIVALENTS = {
    # the launch line states z as 1: threadIdx.z is 0
    "threadIdx.z is added to the row": (ROW, ROW.replace("threadIdx.y", "threadIdx.y + threadIdx.z")),
    "the block states two dimensions": (LAUNCH, "block dim3(32, 4)"),
    # the arm that no row meets: sum is a sum of exponentials, positive over the reals, as the maximum's own is 1
    "the guard is sum < 0": ("if (sum[i] == 0) {", "if (sum[i] < 0) {"),
    "the NaN arm stores infinity": (NAN, NAN.replace("quiet_NaN", "infinity")),
    # every row of the launch is complete (16 of 16) and every element is meant (element_index < 64)
    "the padding is +infinity": ("elements[i][it] = -std::numeric_limits<float>::infinity();",
                                 "elements[i][it] = std::numeric_limits<float>::infinity();"),
    "the padding is 0": ("elements[i][it] = -std::numeric_limits<float>::infinity();", "elements[i][it] = 0.0f;"),
    "a lane is meant up to 100": ("if (element_index < batch_element_count) {", "if (element_index < 100) {"),
    "the batch is 17 rows, the grid covers 16": ("const int batch_size = 16;", "const int batch_size = 17;"),
    "local_batches is cut at 1": ("if (local_batches > WARP_BATCH)", "if (local_batches > 1)"),
    # both calls say the width, and the default is not used
    "the default width is 16": ("int width = warpSize,", "int width = 16,"),
}

# NOT changes that leave the kernel alone. Over the reals softmax(x + c) = softmax(x), and Lemma's floats are reals
# (docs/verification-boundaries.md: no overflow, no inf/NaN, no rounding), so a kernel that shifts by any value that
# is the same for the whole row is proved. On the GPU these differ: exp(x) of an fp32 above 88.7 is infinity and the
# row is NaN. They are proved by the model's boundary, not because they compute the same, and they stay here so that
# the boundary is a test and not a surprise; mutate.py reports them as SURVIVED, and NOTES.md leads its doubts with it.
SHIFTS_THE_REAL_MODEL_CANNOT_SEE = {
    "the maximum is not subtracted": ("std::exp(elements[i][it] - max_value[i])", "std::exp(elements[i][it])"),
    "the maximum is added": ("std::exp(elements[i][it] - max_value[i])", "std::exp(elements[i][it] + max_value[i])"),
    "the maximum is the first element of a lane's": ("max_value[i] = max_value[i] > elements[i][it] ? max_value[i] : elements[i][it];", ";"),
}


def mutant(name):
    old, new = (MUTANTS.get(name) or EQUIVALENTS.get(name) or SHIFTS_THE_REAL_MODEL_CANNOT_SEE[name])[:2]
    text = (PORT / "kernel.cu").read_text()
    for o, n in zip(old if isinstance(old, list) else [old], new if isinstance(new, list) else [new]):
        assert text.count(o) == 1, o
        text = text.replace(o, n)
    return text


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
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "softmax"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")
    (kernel,) = work.glob(".lemma/softmax-*")
    candidate = (kernel / "candidate.lm").read_text()
    # the 32 lanes' two halves of two rows were read as the row reductions they are: a maximum and a sum of 64
    assert candidate.count("max[") == 2 and candidate.count("sum[") == 1 and "[v3:64]" in candidate, candidate


@pytest.mark.parametrize("name", EQUIVALENTS)
def test_a_change_that_computes_the_same_is_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "softmax"]) == cli.PROVED


@pytest.mark.parametrize("name", SHIFTS_THE_REAL_MODEL_CANNOT_SEE)
def test_a_shift_that_overflows_on_the_gpu_is_proved_over_the_reals(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "softmax"]) == cli.PROVED


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "softmax"]) == cli.REFUSED
    out = capsys.readouterr().out
    _, _, stage, why = MUTANTS[name]
    assert out.startswith("REFUSED") and f"stage  {stage}" in out and why in out, out


def test_the_kernel_and_its_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, src in [("kernel.cu", (PORT / "kernel.cu").read_text()), *((n, mutant(n)) for n in (*MUTANTS, *EQUIVALENTS, *SHIFTS_THE_REAL_MODEL_CANNOT_SEE))]:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
