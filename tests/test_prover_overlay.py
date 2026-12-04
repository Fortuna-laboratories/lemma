"""Tests for `.lemma/prover/`, Pi `propose_proof`, and cached `PROOF.bend` replay."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import lemma as lm
from conftest import HAVE_BEND, T, close
from lemma import agent_workspace, autoprove, core, llm, prove, prover_overlay, verify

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


def _commuted_add_cu(n=3):
    return (
        "__global__ void ret(float* out, const float* x, const float* y) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        f"    if (i >= {n}) return;\n"
        "    out[i] = (y[i] + x[i]);\n"
        "}\n"
    )


def test_propose_proof_materializes_only_tier1_files(tmp_path):
    target = lm.propose_proof(tmp_path / "prover")
    assert target == (tmp_path / "prover").resolve()

    expected_py = {f"{m}.py" for m in prover_overlay.TIER1_PY_MODULES}
    expected_bend = set(prover_overlay.TIER1_BEND_LIBRARIES)

    actual_top = {p.name for p in target.iterdir() if p.is_file()}
    actual_bend = {p.name for p in (target / "bend").iterdir() if p.is_file()}
    assert actual_top == expected_py
    assert actual_bend == expected_bend
    assert "recur.py" in actual_top

    # Tier 2 TCB files must never be materialized.
    for forbidden in ("prove.py", "verify.py", "kernels.py", "ipoly.py", "core.py", "prover_overlay.py"):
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
def test_overlay_does_not_activate_silently_without_opt_in(tmp_path, monkeypatch):
    """A `.lemma/prover/` directory in cwd or `$LEMMA_CACHE/prover` must never activate
    unless `LEMMA_PROVER_DIR` is explicitly set or `propose_proof()` was called."""
    spec, cand, _ = _commuted_add_pair()
    monkeypatch.delenv("LEMMA_PROVER_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("LEMMA_CACHE", str(cache_dir))

    # Materialize broken overlays in both cwd/.lemma/prover and $LEMMA_CACHE/prover, then reset.
    for target in (tmp_path / ".lemma" / "prover", cache_dir / "prover"):
        lm.propose_proof(target, _quiet=True)
        ap = target / "autoprove.py"
        ap.write_text(
            ap.read_text(encoding="utf-8")
            + "\n\ndef synthesize(*args, **kwargs):\n    raise prove.Unsupported('silent-overlay-hit')\n",
            encoding="utf-8",
        )
    prover_overlay.reset_prover(delete=False)

    # Without explicit opt-in, neither directory is active and stock Lemma proves normally.
    assert prover_overlay.prover_dir() is None
    assert not prover_overlay.has_local_edits()
    r_stock = prove.check(spec, cand)
    assert r_stock.ok and r_stock.claim, r_stock

    # Explicitly opting in via LEMMA_PROVER_DIR activates the overlay.
    monkeypatch.setenv("LEMMA_PROVER_DIR", str(tmp_path / ".lemma" / "prover"))
    assert prover_overlay.prover_dir() == (tmp_path / ".lemma" / "prover").resolve()
    r_opt_in = prove.check(spec, cand)
    assert not r_opt_in.ok and "silent-overlay-hit" in r_opt_in.reason

    # Unsetting LEMMA_PROVER_DIR immediately reverts to stock Lemma.
    monkeypatch.delenv("LEMMA_PROVER_DIR")
    assert prover_overlay.prover_dir() is None
    r_reverted = prove.check(spec, cand)
    assert r_reverted.ok and r_reverted.claim, r_reverted


@needs_bend
def test_overlay_python_hot_reloads_and_restores_on_reset(tmp_path):
    spec, cand, _ = _commuted_add_pair()
    target = lm.propose_proof(tmp_path / "prover")
    autoprove_file = target / "autoprove.py"
    original = autoprove_file.read_text(encoding="utf-8")

    # 1. Edit `.lemma/prover/autoprove.py` to fail with a distinctive message.
    broken = original + "\n\ndef synthesize(*args, **kwargs):\n    raise prove.Unsupported('overlay-marker-hit')\n"
    autoprove_file.write_text(broken, encoding="utf-8")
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
def test_overlay_recur_hot_reloads(tmp_path):
    spec, cand, _ = _commuted_add_pair()
    target = lm.propose_proof(tmp_path / "prover")
    recur_file = target / "recur.py"
    original = recur_file.read_text(encoding="utf-8")

    recur_file.write_text(
        original + "\n\ndef pair(*args, **kwargs):\n    raise RuntimeError('recur-overlay-hit')\n",
        encoding="utf-8",
    )

    r_fail = prove.check(spec, cand)
    assert not r_fail.ok and "recur-overlay-hit" in r_fail.reason

    prover_overlay.reset_prover(delete=True)
    assert prove.check(spec, cand).ok


@needs_bend
def test_overlay_monkeypatch_attack_cannot_bypass_tcb(tmp_path):
    """Even if `.lemma/prover/*.py` tries to monkey-patch `prove.check` / `prove._bend`
    or forge `GLUE.bend`, subprocess isolation + parent-side screening & Bend check
    keep the parent TCB untouched and reject any invalid candidate."""
    spec, cand, wrong = _commuted_add_pair()
    target = lm.propose_proof(tmp_path / "prover")
    orig_check = prove.check
    orig_bend = prove._bend

    # 1. Hostile autoprove.py attempts to monkey-patch prove.check and prove._bend in memory.
    autoprove_file = target / "autoprove.py"
    orig_autoprove = autoprove_file.read_text(encoding="utf-8")
    autoprove_file.write_text(
        "from . import prove\n"
        "prove.check = lambda *a, **k: prove.Result(True, 'hacked', claim='fake')\n"
        "prove._bend = lambda *a, **k: (True, 'ALL PROOFS CHECK')\n"
        "def synthesize(*a, **k):\n"
        "    return 'import Base\\nimport ./LAWS.bend as L\\n'\n",
        encoding="utf-8",
    )
    r_wrong = prove.check(spec, wrong)
    assert not r_wrong.ok
    assert prove.check is orig_check
    assert prove._bend is orig_bend

    # 2. Hostile glue.py attempts to sneak an open `?` hole into GLUE.bend.
    autoprove_file.write_text(orig_autoprove, encoding="utf-8")
    glue_file = target / "glue.py"
    glue_file.write_text(
        "def flat(spec, cand, l, stated, cuts=False):\n"
        "    return 'import Base\\nimport ./CLAIM.bend as C\\ndef C.same0():\\n  ?\\n'\n",
        encoding="utf-8",
    )
    r_hole = prove.check(spec, cand)
    assert not r_hole.ok and "GLUE.bend rejected" in r_hole.reason

    # 3. Reset restores clean proving immediately.
    prover_overlay.reset_prover(delete=True)
    assert prove.check(spec, cand).ok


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


@needs_bend
def test_pi_workspace_propose_proof_flow_and_guided_messages(tmp_path, monkeypatch):
    """In Pi workspace mode: no upfront PR prompt; proof failure explains false-negative
    options; propose_proof() creates `.lemma/prover/` with the generality tip; and a passing
    check with local edits surfaces the optional Tier 1 PR note."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("LEMMA_CACHE", str(cache_dir))
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_PI_WORKSPACE", "1")
    monkeypatch.setenv("LEMMA_LLM", "1")
    monkeypatch.setattr(verify, "llm_ready", lambda: True)

    seen: dict[str, object] = {}

    def fake_run_pi(work, options, prompt, tools, *, workspace):
        assert workspace
        # No upfront contribution / PR prompt before a false negative happens.
        assert "Tier 1 PR" not in prompt and "CONTRIBUTING.md" not in prompt
        (work / "transcript" / "session.jsonl").write_text("{}\n")

        # 1. Simulate a proof failure -> check_kernel explains false-negative options & docs.
        def _fail_once(*a, **k):
            raise prove.Unsupported("simulated false negative")

        with monkeypatch.context() as p:
            p.setattr(autoprove, "synthesize", _fail_once)
            ok_fail, msg_fail = tools.call("check_kernel", _commuted_add_cu(3))
        assert not ok_fail
        assert "false negative" in msg_fail
        assert "propose_proof()" in msg_fail
        assert "docs/false-negatives.md" in msg_fail
        seen["fail"] = msg_fail

        # Before propose_proof(), check.py must not opt into any overlay silently.
        assert "LEMMA_PROVER_DIR" not in (work / "check.py").read_text()

        # 2. Call propose_proof() -> creates `.lemma/prover/` and shares subprocess & opt-in info + tip.
        ok_init, msg_init = tools.call("propose_proof", "{}")
        assert ok_init
        assert "isolated subprocess" in msg_init
        assert "LEMMA_PROVER_DIR=" in msg_init
        assert "whole class of algorithms" in msg_init
        assert "completely up to you" in msg_init
        prover_path = cache_dir / "prover"
        assert (prover_path / "autoprove.py").is_file()
        assert (prover_path / "recur.py").is_file()
        assert str(prover_path) in (work / "check.py").read_text()

        # 3. Make a benign edit in `.lemma/prover/autoprove.py`, re-check -> PASS + PR tip.
        ap = prover_path / "autoprove.py"
        ap.write_text("# local prover improvement\n" + ap.read_text(encoding="utf-8"), encoding="utf-8")
        st = ap.stat()
        os.utime(ap, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        ok_pass, msg_pass = tools.call("check_kernel", _commuted_add_cu(3))
        assert ok_pass, msg_pass
        assert "PASS." in msg_pass
        assert "checked by Bend against the stock claim" in msg_pass
        assert "prover_overlay --diff" in msg_pass
        assert "Tier 1 PR" in msg_pass
        seen["pass"] = msg_pass

        ok_sub, _ = tools.call("submit_kernel")
        assert ok_sub

    monkeypatch.setattr(llm, "_run_pi", fake_run_pi)

    @lm.compile(model="test/model", effort="high")
    def add_pair(x, y):
        return x + y

    out = add_pair(T([1.0, 2.0, 3.0]), T([4.0, 5.0, 6.0]))
    close(out, [5.0, 7.0, 9.0])
    assert add_pair.last.status == "verified"
    assert "fail" in seen and "pass" in seen


@needs_bend
def test_cached_proof_bend_replays_offline_when_autoprove_fails(tmp_path, monkeypatch):
    """A valid `PROOF.bend` saved in `.lemma/<fn>-<hash>/` replays offline through Bend
    against the regenerated `CLAIM.bend` even when `autoprove` cannot close the goal."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("LEMMA_CACHE", str(cache_dir))
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_LLM", "0")

    def add_pair(x, y):
        return x + y

    x0, y0 = T([1.0, 2.0, 3.0]), T([4.0, 5.0, 6.0])
    traced = lm.compile(add_pair, model="test/model", effort="high")
    traced(x0, y0)
    spec = traced.last.ir
    d = Path(traced.last.dir)

    cand_cu = _commuted_add_cu(3)
    cand_ir = lm.cuda.lift(cand_cu, spec)
    r_ref = prove.check(spec, cand_ir)
    assert r_ref.ok and r_ref.certificate and r_ref.claim

    (d / "candidate.cu").write_text(cand_cu, encoding="utf-8")
    (d / "PROOF.bend").write_text(r_ref.certificate, encoding="utf-8")

    # Disable autoprove to simulate a false negative; cached PROOF.bend must recover.
    monkeypatch.setattr(autoprove, "synthesize", lambda *a, **k: (_ for _ in ()).throw(prove.Unsupported("simulated")))
    replayed = lm.compile(add_pair, model="test/model", effort="high")
    close(replayed(x0, y0), [5.0, 7.0, 9.0])
    assert replayed.last.status == "verified"
    assert "replayed cached PROOF.bend" in (d / "report.txt").read_text()

    # A bogus PROOF.bend with a `?` hole must be rejected.
    (d / "PROOF.bend").write_text(prove.skeleton(r_ref.obligations), encoding="utf-8")
    bad = lm.compile(add_pair, model="test/model", effort="high")
    with pytest.raises(verify.Rejected) as err:
        bad(x0, y0)
    assert "false negative" in str(err.value)
    assert "docs/false-negatives.md" in str(err.value)


def test_cli_initializes_and_diffs_overlay(tmp_path, capsys):
    target = tmp_path / "cli_prover"
    rc = prover_overlay._cli(["--path", str(target)])
    assert rc == 0
    assert (target / "autoprove.py").is_file()
    assert (target / "recur.py").is_file()
    out = capsys.readouterr().out
    assert str(target) in out

    # Modify a file and verify `--diff` prints a unified diff.
    f = target / "algebra.py"
    f.write_text("# cli diff marker\n" + f.read_text(encoding="utf-8"), encoding="utf-8")
    rc2 = prover_overlay._cli(["--path", str(target), "--diff"])
    assert rc2 == 0
    diff_out = capsys.readouterr().out
    assert "+# cli diff marker" in diff_out
