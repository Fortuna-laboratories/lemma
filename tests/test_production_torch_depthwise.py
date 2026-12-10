"""The production kernel torch-depthwise, proved as it stands (Fortuna-laboratories/lemma#52).

PyTorch's generic depthwise conv2d forward kernel: tensor accessors passed by value, CUDA's
grid-stride loop, integer arithmetic that goes below zero on the way to the window bounds,
branches that clip the window, and the sum over the window. The files are read from
benchmarks/production/torch-depthwise unchanged. Mutants of the kernel, one token away,
compute something else and are not proved.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
PORT = HERE / "torch-depthwise"

# (the text, the text in its place, where the verifier stops)
MUTANTS = {
    "the products are subtracted": ("value += (static_cast", "value -= (static_cast", "prove"),
    "the weight row is divided": ("kH * kernelWidth + kW]", "kH / kernelWidth + kW]", "prove"),
    "the batch index is divided": ("(n * inputChannels", "(n / inputChannels", "prove"),
    "the input width is a divisor": ("h_in * inputWidth + w_in", "h_in / inputWidth + w_in", "prove"),
    "one row past the window": ("kH < kHmax", "kH <= kHmax", "front-end"),
    "one column past the window": ("kW < kWmax", "kW <= kWmax", "front-end"),
    "a grid-stride loop of stride one": ("_i_n_d_e_x+=blockDim.x * gridDim.x", "_i_n_d_e_x+=1", "front-end"),
    "17 elements": ("const int totalElements = 16;", "const int totalElements = 17;", "front-end"),
    "launch bounds below the block": ("? (1024) : 256", "? (512) : 256", "front-end"),
    "the other kernel row for the weight": ("c * kernelHeight * kernelWidth", "c * kernelWidth", "prove"),
}


def mutant(name):
    old, new, _ = MUTANTS[name]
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
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "conv_depthwise2d"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")
    (kernel,) = work.glob(".lemma/conv_depthwise2d-*")
    candidate = (kernel / "candidate.lm").read_text()
    # read iteration by iteration: the six products of the window, added one after another
    assert candidate.count("weight[") == 6 and "sum[" not in candidate, candidate


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "conv_depthwise2d"]) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {MUTANTS[name][2]}" in out, out


def test_the_kernel_and_its_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, src in [("kernel.cu", (PORT / "kernel.cu").read_text()), *((n, mutant(n)) for n in MUTANTS)]:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
