"""Tests for the local Tier 1 prover overlay (`.lemma/prover/` and `lemma.propose_proof()`)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

import lemma as lm
from conftest import HAVE_BEND
from lemma import core, prove, prover_overlay

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


@pytest.fixture(autouse=True)
def _clean_overlay():
    prover_overlay.reset_prover()
    yield
    prover_overlay.reset_prover()


def _commuted_add_pair():
    inputs = [core.Input("x", (3,)), core.Input("y", (3,))]
    i = core.IVar("i")
    x, y = core.Read("x", (i,)), core.Read("y", (i,))
    spec = core.Program(inputs, [core.Def("out", ("i",), (3,), core.Add(x, y))], ["out"])
    cand = core.Program(inputs, [core.Def("out", ("i",), (3,), core.Add(y, x))], ["out"])
    wrong = core.Program(inputs, [core.Def("out", ("i",), (3,), core.Add(x, x))], ["out"])
    return spec, cand, wrong


def test_propose_proof_materializes_only_tier1_files(tmp_path):
    target = lm.propose_proof(tmp_path / "prover")
    assert target == (tmp_path / "prover").resolve()

    expected_py = {f"{m}.py" for m in prover_overlay.TIER1_PY_MODULES}
    expected_bend = set(prover_overlay.TIER1_BEND_LIBRARIES)

    actual_top = {p.name for p in target.iterdir() if p.is_file()}
    actual_bend = {p.name for p in (target / "bend").iterdir() if p.is_file()}
    assert actual_top == expected_py
    assert actual_bend == expected_bend

    # Tier 2 TCB files must never be materialized.
    for forbidden in ("prove.py", "verify.py", "kernels.py", "ipoly.py", "core.py"):
        assert not (target / forbidden).exists()
    for forbidden_bend in ("Kernel.bend", "Prelude.bend", "Loop.bend"):
        assert not (target / "bend" / forbidden_bend).exists()

    # Existing edits are preserved unless overwrite=True.
    marker = "# custom overlay edit\n"
    autoprove_file = target / "autoprove.py"
    autoprove_file.write_text(marker + autoprove_file.read_text(encoding="utf-8"), encoding="utf-8")
    lm.propose_proof(target)
    assert autoprove_file.read_text(encoding="utf-8").startswith(marker)
    assert "custom overlay edit" in prover_overlay.prover_diff(target)

    lm.propose_proof(target, overwrite=True)
    assert not autoprove_file.read_text(encoding="utf-8").startswith(marker)
    assert prover_overlay.prover_diff(target) == ""


@needs_bend
def test_overlay_python_hot_reloads_and_restores_on_reset(tmp_path):
    spec, cand, _ = _commuted_add_pair()
    target = lm.propose_proof(tmp_path / "prover")
    autoprove_file = target / "autoprove.py"
    original = autoprove_file.read_text(encoding="utf-8")

    # 1. Edit `.lemma/prover/autoprove.py` to fail with a distinctive message.
    broken = original + "\n\ndef synthesize(*args, **kwargs):\n    raise prove.Unsupported('overlay-marker-hit')\n"
    autoprove_file.write_text(broken, encoding="utf-8")
    # Bump mtime explicitly in case filesystem timestamp granularity is coarse.
    st = autoprove_file.stat()
    os.utime(autoprove_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    r1 = prove.check(spec, cand)
    assert not r1.ok and "overlay-marker-hit" in r1.reason

    # 2. Fix `.lemma/prover/autoprove.py` in-place -> hot-reloads and Bend accepts.
    autoprove_file.write_text(original, encoding="utf-8")
    st2 = autoprove_file.stat()
    os.utime(autoprove_file, ns=(st2.st_atime_ns, st2.st_mtime_ns + 2_000_000))

    r2 = prove.check(spec, cand)
    assert r2.ok and r2.claim, r2

    # 3. Reset & delete restores stock modules cleanly.
    prover_overlay.reset_prover(delete=True)
    assert not target.exists()
    r3 = prove.check(spec, cand)
    assert r3.ok and r3.claim, r3


@needs_bend
def test_overlay_bend_library_is_used_and_screened(tmp_path):
    spec, cand, _ = _commuted_add_pair()
    target = lm.propose_proof(tmp_path / "prover")
    lemmas_file = target / "bend" / "Lemmas.bend"
    original = lemmas_file.read_text(encoding="utf-8")

    # Adding a valid proved lemma passes Bend.
    extra = "\n\nlaw overlay_refl:\n  for +a: Nat\n  {a == a : Nat}\n\ndef overlay_refl(a):\n  {==}\n"
    lemmas_file.write_text(original + extra, encoding="utf-8")
    assert prover_overlay.bend_library_path("Lemmas.bend") == lemmas_file
    r_ok = prove.check(spec, cand)
    assert r_ok.ok and r_ok.claim, r_ok

    # Sneaking an open hole `?` into Lemmas.bend is refused.
    lemmas_file.write_text(original + "\nlaw cheat:\n  {0n == 1n : Nat}\ndef cheat:\n  ?\n", encoding="utf-8")
    r_hole = prove.check(spec, cand)
    assert not r_hole.ok and "hole" in r_hole.reason

    # Sneaking `@unsafe` is refused.
    lemmas_file.write_text(original + "\n@unsafe\ndef bad(x: Nat) -> Nat:\n  x\n", encoding="utf-8")
    r_unsafe = prove.check(spec, cand)
    assert not r_unsafe.ok and "@unsafe" in r_unsafe.reason


@needs_bend
def test_overlay_ignores_forged_tcb_files(tmp_path):
    spec, cand, wrong = _commuted_add_pair()
    target = lm.propose_proof(tmp_path / "prover")

    # Drop forged Tier 2 files into the overlay directory.
    (target / "prove.py").write_text("def check(*a, **k):\n    raise RuntimeError('should never load')\n", encoding="utf-8")
    (target / "bend" / "Kernel.bend").write_text("# forged kernel\n", encoding="utf-8")
    (target / "bend" / "Prelude.bend").write_text("# forged prelude\n", encoding="utf-8")

    # Stock TCB paths are ALWAYS returned for Tier 2 Bend libraries.
    assert prover_overlay.bend_library_path("Kernel.bend") == prover_overlay.LEMMA_DIR / "bend" / "Kernel.bend"
    assert prover_overlay.bend_library_path("Prelude.bend") == prover_overlay.LEMMA_DIR / "bend" / "Prelude.bend"
    assert prover_overlay.bend_library_path("Loop.bend") == prover_overlay.LEMMA_DIR / "bend" / "Loop.bend"

    # Valid pair still proves, and invalid pair is still rejected by stock TCB.
    assert prove.check(spec, cand).ok
    assert not prove.check(spec, wrong).ok


def test_cli_initializes_and_diffs_overlay(tmp_path, capsys):
    target = tmp_path / "cli_prover"
    rc = prover_overlay._cli(["--path", str(target)])
    assert rc == 0
    assert (target / "autoprove.py").is_file()
    out = capsys.readouterr().out
    assert str(target) in out

    # Modify a file and verify `--diff` prints a unified diff.
    f = target / "algebra.py"
    f.write_text("# cli diff marker\n" + f.read_text(encoding="utf-8"), encoding="utf-8")
    rc2 = prover_overlay._cli(["--path", str(target), "--diff"])
    assert rc2 == 0
    diff_out = capsys.readouterr().out
    assert "+# cli diff marker" in diff_out
