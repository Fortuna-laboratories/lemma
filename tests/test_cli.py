"""The `lemma` command line: spec, verify, prover, for any coding agent."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from conftest import HAVE_BEND
from lemma import cli, prover_overlay, verify

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")

SCRIPT = """
import sys
import lemma as lm

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3

@lm.compile(model="none", effort="low")
def add(x, y):
    return x + y

@lm.compile(model="none", effort="low")
def double(x):
    return x * 2.0

add(lm.rand(n), lm.rand(n))
double(lm.rand(n))
"""


def _cuda(n=3, body="y[i] + x[i]"):
    return ("__global__ void ret(float* out, const float* x, const float* y) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"    if (i >= {n}) return;\n"
            f"    out[i] = {body};\n"
            "}\n")


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    prover_overlay.reset_prover()
    (tmp_path / "script.py").write_text(SCRIPT)
    (tmp_path / "good.cu").write_text(_cuda())
    (tmp_path / "wrong.cu").write_text(_cuda(body="x[i] + x[i]"))
    yield tmp_path
    prover_overlay.reset_prover()
    verify._PROVED.clear()           # proofs accepted here must not answer other tests' checks
    assert verify.CLI_HOOK is None


def test_spec_lists_every_kernel_and_prints_one(work, capsys):
    assert cli.main(["spec", "script.py"]) == 0
    out = capsys.readouterr().out
    assert "== kernel add-" in out and "== kernel double-" in out
    assert "def ret" not in out                       # several kernels: paths only
    assert cli.main(["spec", "script.py", "--kernel", "double"]) == 0
    out = capsys.readouterr().out
    assert "== kernel double-" in out and "add-" not in out
    assert "def ret[v0:3] = x[v0] * 2" in out
    assert list(work.glob(".lemma/double-*/spec.lm"))


def test_script_arguments_after_double_dash(work, capsys):
    assert cli.main(["spec", "script.py", "--kernel", "add", "--", "5"]) == 0
    assert "real[5]" in capsys.readouterr().out


@needs_bend
def test_verify_proves_and_refuses(work, capsys):
    assert cli.main(["verify", "script.py", "good.cu", "--kernel", "add"]) == cli.PROVED
    out = capsys.readouterr().out
    assert out.startswith("PROVED") and "stock Tier 1 prover" in out
    (kernel,) = work.glob(".lemma/add-*")
    assert (kernel / "CLAIM.bend").is_file() and not (kernel / "candidate.cu").exists()

    assert cli.main(["verify", "script.py", "wrong.cu", "--kernel", "add"]) == cli.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("REFUSED") and "stage  prove" in out
    assert "x[v0] + x[v0]" in out                     # the CUDA as read back, beside the spec


@needs_bend
def test_verify_uses_the_first_kernel_and_reads_the_shape_given(work, capsys):
    # `verify` traces again: at 5 elements the text written for 3 is not the spec's.
    assert cli.main(["verify", "script.py", "good.cu"]) == cli.PROVED
    capsys.readouterr()
    assert cli.main(["verify", "script.py", "good.cu", "--", "5"]) == cli.REFUSED


@needs_bend
def test_verify_save_writes_the_candidate(work, capsys):
    assert cli.main(["verify", "script.py", "good.cu", "--kernel", "add", "--save"]) == cli.PROVED
    (kernel,) = work.glob(".lemma/add-*")
    assert (kernel / "candidate.cu").read_text() == _cuda()


def test_verify_errors_are_not_verdicts(work, capsys, monkeypatch):
    if HAVE_BEND:
        assert cli.main(["verify", "script.py", "good.cu", "--kernel", "nope"]) == cli.ERROR
        assert "no kernel matches" in capsys.readouterr().err
        assert cli.main(["verify", "script.py", "missing.cu"]) == cli.ERROR
        assert cli.main(["verify", "script.py", "good.cu", "--prover", "nodir"]) == cli.ERROR
        (work / "broken.py").write_text("raise RuntimeError('boom')\n")
        assert cli.main(["verify", "broken.py", "good.cu"]) == cli.ERROR
    monkeypatch.setenv("LEMMA_BEND", str(work / "no-bend"))
    monkeypatch.setattr("lemma.prove.bend_binary", lambda: None)
    assert cli.main(["verify", "script.py", "good.cu"]) == cli.ERROR
    assert "Bend was not found" in capsys.readouterr().err


@needs_bend
def test_prover_overlay_is_used_only_when_asked(work, capsys):
    assert cli.main(["prover", "init"]) == 0
    overlay = work / ".lemma" / "prover"
    assert (overlay / "autoprove.py").is_file()
    # init makes the files and nothing else: the next check is the stock prover's
    assert prover_overlay.prover_dir() is None
    assert "LEMMA_PROVER_DIR" not in os.environ
    capsys.readouterr()
    assert cli.main(["prover", "diff"]) == 0
    assert capsys.readouterr().err == "no edits\n"

    lemmas = overlay / "bend" / "Lemmas.bend"
    lemmas.write_text(lemmas.read_text() + "\n# a comment, as an edit\n")
    assert cli.main(["verify", "script.py", "good.cu", "--kernel", "add"]) == cli.PROVED
    assert "stock Tier 1 prover" in capsys.readouterr().out
    assert cli.main(["verify", "script.py", "good.cu", "--kernel", "add", "--prover", str(overlay)]) == cli.PROVED
    out = capsys.readouterr().out
    assert "local overlay" in out and "with local edits" in out
    assert "LEMMA_PROVER_DIR" not in os.environ        # restored after the command
    assert cli.main(["prover", "diff"]) == 0
    assert "+# a comment, as an edit" in capsys.readouterr().out

    # An overlay can make a proof fail; it cannot make a wrong kernel pass.
    assert cli.main(["verify", "script.py", "wrong.cu", "--kernel", "add", "--prover", str(overlay)]) == cli.REFUSED


def test_guide_and_rules_print(capsys):
    assert cli.main(["guide"]) == 0
    assert "lemma verify" in capsys.readouterr().out
    assert cli.main(["rules"]) == 0
    assert "spec.lm" in capsys.readouterr().out


def test_a_crash_inside_the_gate_is_an_error_with_its_cause(work, capsys, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("lifter exploded")
    monkeypatch.setattr(verify, "prove_text", boom)
    monkeypatch.setattr("lemma.prove.bend_binary", lambda: "/bin/true")
    assert cli.main(["verify", "script.py", "good.cu"]) == cli.ERROR
    err = capsys.readouterr().err
    assert "lifter exploded" in err and "while it was checked" in err


@needs_bend
def test_saved_candidate_is_proved_again_and_used_by_a_normal_run(work, capsys):
    import lemma as lm
    assert cli.main(["verify", "script.py", "good.cu", "--kernel", "add", "--save"]) == cli.PROVED
    verify._PROVED.clear()

    def add(x, y):
        return x + y
    add.__code__ = add.__code__.replace(co_filename=str(work / "script.py"))
    f = lm.compile(add, model="none", effort="low")
    f(lm.rand(3), lm.rand(3))
    assert f.status == "verified", f.last.detail
    assert "bend: ALL PROOFS CHECK" in (Path(f.last.dir) / "report.txt").read_text()


def test_spec_names_a_loop_read_once_for_its_rows(work, capsys):
    (work / "loop.py").write_text(
        "import lemma as lm\n"
        "from examples import transformer\n"
        "layer = transformer.TransformerLayer(8, 4, 16)\n"
        "f = lm.compile(transformer.replay, model='none', effort='low')\n"
        "f(lm.rand(1, 2, 8), layer)\n")
    os.environ.setdefault("LEMMA_CACHE", str(work / ".lemma"))
    try:
        assert cli.main(["spec", "loop.py", "--kernel", "replay"]) == 0
    finally:
        os.environ.pop("LEMMA_CACHE", None)
    out = capsys.readouterr().out
    assert "[loop read once for its 2 rows]" in out and "output ret" in out
