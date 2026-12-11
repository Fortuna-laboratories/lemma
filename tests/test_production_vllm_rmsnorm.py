"""The production kernel vllm-rmsnorm, proved as it stands (PLAN.md wave 4, I11 and I13).

vLLM's rms_norm_kernel<float, 4, 2, true>: the sum of squares of a row is gathered by
`vectorize_read_with_alignment`, which takes two lambdas as arguments of a function template and
tests the alignment of the row's address, then reduced over the block by the real
`cub::BlockReduce<float, 1024>::Reduce(v, cuda::std::plus<>{}, blockDim.x)`, and the row is
scaled and written as vectors. The files are read from benchmarks/production/vllm-rmsnorm
unchanged. Mutants of the kernel, one token away, compute something else (or read what the
verifier does not model) and are not proved, and the verdict says at which stage they stop.
"""
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
PORT = HERE / "vllm-rmsnorm"

# (line of kernel.cu, the text there, the text in its place, where the verifier stops, what it says)
MUTANTS = {
    "the squares added as x + x": (110, "x * x", "x + x", "prove", ""),
    "the first lane of every vector": (109, "vec.val[i]", "vec.val[0]", "prove", ""),
    "the sum multiplied by the width": (125, "variance / hidden_size", "variance * hidden_size", "prove", ""),
    "epsilon taken off": (125, "+ epsilon", "- epsilon", "prove", ""),
    "the weight added": (143, "x * s_variance * w", "x * s_variance + w", "prove", ""),
    "the row of the weight": (104, "blockIdx.x * weight_stride", "blockIdx.x * 4", "front-end", ""),
    "the stride of the input": (89, "input_stride_d2 = 8", "input_stride_d2 = 4", "prove", "eq_ret"),
    "a vector past the end": (134, "i < hidden_size / 4", "i <= hidden_size / 4", "front-end", ""),
    "the lanes not strided": (47, "i += stride", "i += 1", "front-end", "a loop that accumulates"),
    # what the library call may be used for: the count of threads that took part, the thread that holds
    # the result, the class that is modelled
    "a count that is not the block": (122, "blockDim.x);", "1);", "front-end", "given 1 valid threads"),
    "a block that is not whole warps": (120, "<float, 1024>", "<float, 1000>", "front-end", "a multiple of 32"),
    "the result taken by the second thread": (124, "threadIdx.x == 0", "threadIdx.x == 1", "front-end",
                                              "compares one index with a constant"),
    "the result read by every thread": (143, "x * s_variance * w", "x * variance * w", "front-end", "first thread of the block"),
    # what the launcher can promise about the address
    "an alignment of 32 bytes": (36, "4 * sizeof(float)", "8 * sizeof(float)", "front-end", "masked with at most 15"),
    "an alignment of 32, tested as a mask": (40, "(WIDTH - 1)) == 0", "(WIDTH * 2 - 1)) == 0", "front-end", "masked with at most 15"),
}


# one token away, and the same program on the launcher's aligned buffers: the path of a misaligned row is not taken
UNREAD = {
    "the tail read from the lane": (79, "tid + tail_start", "tid + 1"),
    "the prefix not strided": (61, "i += stride", "i += 1"),
    "the prefix taken from a vector": (62, "scalar_op(in[i])", "scalar_op(in[0])"),
    "the vectors of the slow path past the end": (73, "i < num_vec", "i <= num_vec"),
}


def mutant(name):
    line, old, new = (MUTANTS[name] if name in MUTANTS else UNREAD[name])[:3]
    lines = (PORT / "kernel.cu").read_text().split("\n")
    assert lines[line - 1].count(old) == 1, lines[line - 1]
    lines[line - 1] = lines[line - 1].replace(old, new)
    return "\n".join(lines)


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
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "rms_norm"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "rms_norm"]) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {MUTANTS[name][3]}" in out, out
    assert MUTANTS[name][4] in out, out


@pytest.mark.parametrize("name", UNREAD)
def test_a_change_to_the_path_of_a_misaligned_row_is_not_what_the_kernel_runs(name, work, capsys):
    """The launcher aligns every buffer to 16 bytes and the plan asserts it, so `can_vec` is true and the
    returns before the slow path: a change there leaves what the kernel computes alone (the text still compiles
    under NVRTC, which `run.py` and the mutation tool check)."""
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "rms_norm"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")
