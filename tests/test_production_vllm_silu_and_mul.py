"""The production kernel vllm-silu-and-mul, proved as it stands (Fortuna-laboratories/lemma#52).

vLLM's act_and_mul kernel on its vector path: 16 bytes loaded with `__ldg` as an int4 into a
struct of two float2, each pair computed by functions that take and return structs, and the
16 bytes stored back as an int4. The files are read from benchmarks/production/vllm-silu-and-mul
unchanged. Mutants of the kernel, one token away, compute something else and are not proved.
"""
import importlib.util
import pathlib

import pytest

from lemma import clang, cli, prove, prover_overlay, verify

pytestmark = [pytest.mark.skipif(not clang.available(), reason="the launch-line front-end reads CUDA with clang"),
              pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")]

HERE = pathlib.Path(__file__).resolve().parent.parent / "benchmarks" / "production"
PORT = HERE / "vllm-silu-and-mul"

# (line of kernel.cu, the text there, the text in its place, where the verifier stops)
MUTANTS = {
    "the other lane of up": (63, "u.x + beta", "u.y + beta", "prove"),
    "y from the gate's x": (47, "fval.y / (", "fval.x / (", "prove"),
    "the gate loaded twice": (92, "&y_vec[i]", "&x_vec[i]", "prove"),
    "the vector stored is y": (97, "st128(x,", "st128(y,", "prove"),
    "alpha is 2": (74, "alpha = 1.0f", "alpha = 2.0f", "prove"),
    "half of each pair": (94, "j < pvec_t::NUM_ELTS", "j < 1", "prove"),
    "rows of ret four apart": (79, "token_idx * d", "token_idx * 4", "front-end"),
    "one vector past the end": (89, "i < num_vecs", "i <= num_vecs", "front-end"),
}


def mutant(name):
    line, old, new, _ = MUTANTS[name]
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
    assert cli.main(["verify", "spec.py", "kernel.cu", "--kernel", "silu_and_mul"]) == cli.PROVED
    assert capsys.readouterr().out.startswith("PROVED")
    (kernel,) = work.glob(".lemma/silu_and_mul-*")
    claim = (kernel / "CLAIM.bend").read_text()
    assert "ml_4" in claim and "qr_4" in claim          # the lanes of a 16-byte store, told apart


@pytest.mark.parametrize("name", MUTANTS)
def test_a_mutant_is_not_proved(name, work, capsys):
    (work / "mutant.cu").write_text(mutant(name))
    assert cli.main(["verify", "spec.py", "mutant.cu", "--kernel", "silu_and_mul"]) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and f"stage  {MUTANTS[name][3]}" in out, out


def test_the_clang_program_reads_the_kernel_as_the_library_does(monkeypatch):
    import test_libclang
    if test_libclang.PROGRAM is None:
        pytest.skip("needs the clang program")
    test_libclang._same((PORT / "kernel.cu").read_text(), monkeypatch)
    assert test_libclang._read((PORT / "kernel.cu").read_text(), True, monkeypatch)[0] == "read"


def test_the_kernel_and_its_mutants_compile_under_nvrtc():
    spec = importlib.util.spec_from_file_location("nvrtc_check", HERE / "nvrtc_check.py")
    nvrtc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nvrtc)
    if nvrtc.library() is None:
        pytest.skip("NVRTC is not installed")
    for name, src in [("kernel.cu", (PORT / "kernel.cu").read_text()), *((n, mutant(n)) for n in MUTANTS)]:
        ok, log, _ = nvrtc.compile_cuda(src)
        assert ok, (name, log)
