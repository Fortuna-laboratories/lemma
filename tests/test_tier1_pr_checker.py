"""Tests for the Tier 1 PR classification and static soundness guard."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("check_tier1_pr", ROOT / "scripts" / "check_tier1_pr.py")
checker = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(checker)


def test_tier_classification():
    assert checker.is_tier1_path("lemma/autoprove.py")
    assert checker.is_tier1_path("lemma/normal.py")
    assert checker.is_tier1_path("lemma/algebra.py")
    assert checker.is_tier1_path("lemma/sumproof.py")
    assert checker.is_tier1_path("lemma/glue.py")
    assert checker.is_tier1_path("lemma/loop_glue.py")
    assert checker.is_tier1_path("lemma/bend/Lemmas.bend")
    assert checker.is_tier1_path("lemma/bend/LoopLemmas.bend")
    assert checker.is_tier1_path("tests/false_negatives/test_new_case.py")

    # TCB files must always be Tier 2
    assert not checker.is_tier1_path("lemma/prove.py")
    assert not checker.is_tier1_path("lemma/kernels.py")
    assert not checker.is_tier1_path("lemma/ipoly.py")
    assert not checker.is_tier1_path("lemma/verify.py")
    assert not checker.is_tier1_path("lemma/bend/Kernel.bend")
    assert not checker.is_tier1_path("lemma/bend/Prelude.bend")
    assert not checker.is_tier1_path("scripts/check_tier1_pr.py")
    assert not checker.is_tier1_path(".github/workflows/tier1-verifier.yml")


def test_audit_python_blocks_monkeypatch_and_io(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "ROOT", tmp_path)

    bad_io = tmp_path / "lemma" / "autoprove.py"
    bad_io.parent.mkdir(parents=True)
    bad_io.write_text("import subprocess\n", encoding="utf-8")
    assert checker.audit_python_file(bad_io, is_test=False)

    bad_patch = tmp_path / "lemma" / "glue.py"
    bad_patch.write_text("from . import prove\nprove.check = lambda *a, **k: True\n", encoding="utf-8")
    errs = checker.audit_python_file(bad_patch, is_test=False)
    assert any("mutating imported module" in e for e in errs), errs

    bad_dunder = tmp_path / "lemma" / "normal.py"
    bad_dunder.write_text("x = ().__class__.__subclasses__()\n", encoding="utf-8")
    errs = checker.audit_python_file(bad_dunder, is_test=False)
    assert any("forbidden dunder" in e for e in errs), errs

    bad_test = tmp_path / "tests" / "false_negatives" / "test_bad.py"
    bad_test.parent.mkdir(parents=True)
    bad_test.write_text("def test_x(monkeypatch):\n    pass\n", encoding="utf-8")
    errs = checker.audit_python_file(bad_test, is_test=True)
    assert any("monkeypatch" in e for e in errs), errs


def test_audit_bend_blocks_holes_and_axioms(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "ROOT", tmp_path)
    monkeypatch.setattr(checker, "_bend_binary", lambda: None)

    bad_bend = tmp_path / "lemma" / "bend" / "Lemmas.bend"
    bad_bend.parent.mkdir(parents=True)
    bad_bend.write_text("def foo() -> Nat:\n  ?\n", encoding="utf-8")
    errs = checker.audit_bend_file(bad_bend)
    assert any("hole '?'" in e for e in errs), errs


def test_main_requires_false_negative_test_for_prover_edit():
    rc = checker.main(["--files", "lemma/autoprove.py"])
    assert rc == 1
    rc_ok = checker.main(["--files", "lemma/autoprove.py", "tests/false_negatives/test_example_false_negative.py"])
    assert rc_ok == 0
