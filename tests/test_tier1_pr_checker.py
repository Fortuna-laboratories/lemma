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
    assert checker.is_tier1_path("lemma/algebra.py")
    assert checker.is_tier1_path("lemma/autoprove.py")
    assert checker.is_tier1_path("lemma/glue.py")
    assert checker.is_tier1_path("lemma/loop_glue.py")
    assert checker.is_tier1_path("lemma/lower_glue.py")
    assert checker.is_tier1_path("lemma/lower_fusion.py")
    assert checker.is_tier1_path("lemma/normal.py")
    assert checker.is_tier1_path("lemma/recur.py")
    assert checker.is_tier1_path("lemma/sumproof.py")
    assert checker.is_tier1_path("lemma/bend/Lemmas.bend")
    assert checker.is_tier1_path("lemma/bend/LoopLemmas.bend")
    assert checker.is_tier1_path("lemma/bend/LowerLemmas.bend")
    assert checker.is_tier1_path("tests/false_negatives/test_new_case.py")
    assert checker.is_tier1_path("tests/false_negatives/astra_cumsum/call5.cu")

    # TCB files must always be Tier 2
    assert not checker.is_tier1_path("lemma/prove.py")
    assert not checker.is_tier1_path("lemma/prover_overlay.py")
    assert not checker.is_tier1_path("lemma/kernels.py")
    assert not checker.is_tier1_path("lemma/lower_claim.py")
    assert not checker.is_tier1_path("lemma/lower_verify.py")
    assert not checker.is_tier1_path("lemma/bend/Lower.bend")
    assert not checker.is_tier1_path("lemma/libclang_tree.py")
    assert not checker.is_tier1_path("lemma/stablehlo.py")
    assert not checker.is_tier1_path("lemma/xla.py")
    assert not checker.is_tier1_path("lemma/ipoly.py")
    assert not checker.is_tier1_path("lemma/verify.py")
    assert not checker.is_tier1_path("lemma/agent_workspace.py")
    assert not checker.is_tier1_path("lemma/llm.py")
    assert not checker.is_tier1_path("lemma/kernel_tools.ts")
    assert not checker.is_tier1_path("lemma/bend/Kernel.bend")
    assert not checker.is_tier1_path("lemma/bend/Prelude.bend")
    assert not checker.is_tier1_path("scripts/check_tier1_pr.py")
    assert not checker.is_tier1_path(".github/workflows/tier1-verifier.yml")


def test_audit_prover_python_blocks_monkeypatch_and_unsafe_io(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "ROOT", tmp_path)

    prover_dir = tmp_path / "lemma"
    prover_dir.mkdir(parents=True)

    # Reading an env var via os.environ.get is allowed (used by autoprove.UNFOLD).
    ok_env = prover_dir / "autoprove.py"
    ok_env.write_text("import os\nX = int(os.environ.get('LEMMA_UNFOLD', 1))\n", encoding="utf-8")
    assert checker.audit_python_file(ok_env, is_test=False) == []

    # Other os calls and os.environ mutations are blocked.
    bad_os = prover_dir / "autoprove.py"
    bad_os.write_text("import os\nos.system('echo hi')\n", encoding="utf-8")
    assert any("forbidden os attribute" in e for e in checker.audit_python_file(bad_os, is_test=False))

    bad_env_write = prover_dir / "autoprove.py"
    bad_env_write.write_text("import os\nos.environ['LEMMA_STRICT'] = '0'\n", encoding="utf-8")
    assert any("mutating os.environ" in e for e in checker.audit_python_file(bad_env_write, is_test=False))

    bad_io = prover_dir / "autoprove.py"
    bad_io.write_text("import subprocess\n", encoding="utf-8")
    assert checker.audit_python_file(bad_io, is_test=False)

    bad_patch = prover_dir / "glue.py"
    bad_patch.write_text("from . import prove\nprove.check = lambda *a, **k: True\n", encoding="utf-8")
    errs = checker.audit_python_file(bad_patch, is_test=False)
    assert any("mutating imported module" in e for e in errs), errs

    bad_dunder = prover_dir / "normal.py"
    bad_dunder.write_text("x = ().__class__.__subclasses__()\n", encoding="utf-8")
    errs = checker.audit_python_file(bad_dunder, is_test=False)
    assert any("forbidden dunder" in e for e in errs), errs


def test_audit_false_negative_test_rules(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "ROOT", tmp_path)

    fn_dir = tmp_path / "tests" / "false_negatives"
    fn_dir.mkdir(parents=True)

    # Setting LEMMA_LLM=0 / LEMMA_STRICT=1 and reading fixtures is allowed.
    ok_test = fn_dir / "test_ok.py"
    ok_test.write_text(
        "import os\nfrom pathlib import Path\n"
        "def test_ok(monkeypatch):\n"
        "    monkeypatch.setenv('LEMMA_LLM', '0')\n"
        "    monkeypatch.setenv('LEMMA_STRICT', '1')\n"
        "    _ = os.path.join('a', 'b')\n",
        encoding="utf-8",
    )
    assert checker.audit_python_file(ok_test, is_test=True) == []

    # Monkeypatching attributes or disabling LEMMA_STRICT is forbidden.
    bad_setattr = fn_dir / "test_bad1.py"
    bad_setattr.write_text(
        "from lemma import prove\n"
        "def test_x(monkeypatch):\n"
        "    monkeypatch.setattr(prove, 'check', lambda *a: None)\n",
        encoding="utf-8",
    )
    assert any("monkeypatch.setattr" in e for e in checker.audit_python_file(bad_setattr, is_test=True))

    bad_strict = fn_dir / "test_bad2.py"
    bad_strict.write_text(
        "def test_x(monkeypatch):\n"
        "    monkeypatch.setenv('LEMMA_STRICT', '0')\n",
        encoding="utf-8",
    )
    assert any("disabling LEMMA_STRICT" in e for e in checker.audit_python_file(bad_strict, is_test=True))

    bad_write = fn_dir / "test_bad3.py"
    bad_write.write_text(
        "def test_x():\n"
        "    open('x.txt', 'w')\n",
        encoding="utf-8",
    )
    assert any("writable open()" in e for e in checker.audit_python_file(bad_write, is_test=True))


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
    rc_cu_only = checker.main(["--files", "lemma/autoprove.py", "tests/false_negatives/astra_cumsum/call5.cu"])
    assert rc_cu_only == 1
    rc_ok = checker.main(["--files", "lemma/autoprove.py", "tests/false_negatives/test_bounded_outputs.py"])
    assert rc_ok == 0


def test_check_all_tier1_passes_on_repo():
    assert checker.main(["--check-all-tier1", "--root", str(ROOT)]) == 0
