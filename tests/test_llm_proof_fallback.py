"""Tests for in-session LLM Bend proof fallback and cached PROOF.bend replay."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import lemma as lm
from conftest import HAVE_BEND, T, close
from lemma import autoprove, cuda, llm, prove, verify

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


def _generate_valid_proof(spec, cand) -> str:
    """Use Lemma's own prover once to obtain a valid Bend proof term for a test pair."""
    r = prove.check(spec, cand)
    assert r.ok and r.certificate, r
    return r.certificate


@needs_bend
def test_llm_in_session_proof_recovers_from_autoprove_false_negative(tmp_path, monkeypatch):
    """When autoprove fails on valid CUDA, the LLM can supply PROOF.bend in-session,
    Bend checks it against the unmodified laws/claim, and PROOF.bend is cached for replay."""
    @lm.compile
    def add_pair(x, y):
        return x + y

    # Build the spec and a commuting candidate CUDA kernel (`y + x`).
    x0, y0 = T([1.0, 2.0, 3.0]), T([4.0, 5.0, 6.0])
    spec_out = add_pair(x0, y0)
    close(spec_out, [5.0, 7.0, 9.0])

    # Extract spec IR and build an equivalent candidate with commuted operands.
    spec = add_pair.last.ir
    out_def = spec.defs[-1]
    commuted_body = type(out_def.body)(out_def.body.b, out_def.body.a)
    cand_prog = type(spec)(spec.inputs, [*spec.defs[:-1], type(out_def)(out_def.name, out_def.vars, out_def.shape, commuted_body)], spec.outputs)
    cand_cu = cuda.emit(cand_prog)
    valid_proof = _generate_valid_proof(spec, cand_prog)

    # Fresh function + cache dir with LEMMA_LLM=1 and autoprove disabled (simulating a false negative).
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path / "cache1"))
    monkeypatch.setenv("LEMMA_LLM", "1")
    monkeypatch.setenv("LEMMA_LLM_ATTEMPTS", "1")
    monkeypatch.setenv("LEMMA_LLM_PROOF_ATTEMPTS", "2")
    def _fail_autoprove(*a, **k):
        raise prove.Unsupported("simulated false negative of eq_ret")

    monkeypatch.setattr(autoprove, "synthesize", _fail_autoprove)

    proof_calls = []

    def fake_propose_cuda(fn, ir, baseline, rejected=()):
        return cand_cu

    def fake_propose_proof(laws_text, skeleton, spec_text, cand_text, reason, detail=None, rejected=()):
        proof_calls.append((laws_text, skeleton, rejected))
        if len(proof_calls) == 1:
            # Attempt 1: try to cheat with a `?` hole -> must be rejected by prove.screen().
            return skeleton.replace("finally", "?")
        # Attempt 2: return a real Bend proof checked by `bend --check-only`.
        return valid_proof

    monkeypatch.setattr(llm, "propose", fake_propose_cuda)
    monkeypatch.setattr(llm, "propose_proof", fake_propose_proof)

    def add_pair_fn(x, y):
        return x + y

    add_pair_llm = lm.compile(add_pair_fn)
    out = add_pair_llm(x0, y0)
    close(out, [5.0, 7.0, 9.0])

    k = add_pair_llm.last
    assert k.status == "verified"
    assert len(proof_calls) == 2
    assert len(proof_calls[1][2]) == 1  # attempt 2 received attempt 1's rejection
    assert "?" in proof_calls[1][2][0][1] or "open goals" in proof_calls[1][2][0][1]

    cache_dir = Path(k.dir)
    assert (cache_dir / "PROOF.bend").is_file()
    assert (cache_dir / "rejected-proof-1.bend").is_file()
    assert (cache_dir / "candidate.cu").is_file()

    # Now replay offline (LEMMA_LLM=0) with autoprove still disabled: cached PROOF.bend must work!
    monkeypatch.setenv("LEMMA_LLM", "0")
    replayed = lm.compile(add_pair_fn)
    out2 = replayed(x0, y0)
    close(out2, [5.0, 7.0, 9.0])
    assert replayed.last.status == "verified"
    assert "replayed cached PROOF.bend" in (cache_dir / "report.txt").read_text()


@needs_bend
def test_llm_in_session_proof_skips_numerically_buggy_candidate(tmp_path, monkeypatch):
    """When a candidate disagrees numerically on tracing inputs, skip LLM proof attempts."""
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path / "cache2"))
    monkeypatch.setenv("LEMMA_LLM_ATTEMPTS", "1")
    monkeypatch.setenv("LEMMA_LLM_PROOF_ATTEMPTS", "2")

    def add_pair_bad_fn(x, y):
        return x + y

    # Build a WRONG candidate (`x + x` instead of `x + y`).
    x0, y0 = T([1.0, 2.0, 3.0]), T([4.0, 5.0, 6.0])
    monkeypatch.setenv("LEMMA_LLM", "0")
    traced = lm.compile(add_pair_bad_fn)
    traced(x0, y0)
    spec = traced.last.ir
    out_def = spec.defs[-1]
    wrong_body = type(out_def.body)(out_def.body.a, out_def.body.a)
    wrong_prog = type(spec)(spec.inputs, [*spec.defs[:-1], type(out_def)(out_def.name, out_def.vars, out_def.shape, wrong_body)], spec.outputs)
    wrong_cu = cuda.emit(wrong_prog)

    monkeypatch.setenv("LEMMA_LLM", "1")
    add_pair_bad = lm.compile(add_pair_bad_fn)

    attempts = []
    monkeypatch.setattr(llm, "propose", lambda *a, **k: wrong_cu)
    monkeypatch.setattr(
        llm,
        "propose_proof",
        lambda laws, skel, *a, **k: (attempts.append(1), skel.replace("?", "finally"))[1],
    )

    with pytest.raises(verify.Rejected):
        add_pair_bad(x0, y0)
    assert len(attempts) == 0


@needs_bend
def test_llm_in_session_proof_cannot_accept_unsound_candidate_even_when_numeric_matches(tmp_path, monkeypatch):
    """Even when a wrong candidate happens to match numerically on tracing inputs (x == y),
    Bend rejects any bogus proof for an inequivalent kernel."""
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path / "cache3"))
    monkeypatch.setenv("LEMMA_LLM_ATTEMPTS", "1")
    monkeypatch.setenv("LEMMA_LLM_PROOF_ATTEMPTS", "2")

    def add_pair_coincide_fn(x, y):
        return x + y

    # Same values for x0 and y0 so `x + x` accidentally matches `x + y` numerically!
    x0, y0 = T([1.0, 2.0, 3.0]), T([1.0, 2.0, 3.0])
    monkeypatch.setenv("LEMMA_LLM", "0")
    traced = lm.compile(add_pair_coincide_fn)
    traced(x0, y0)
    spec = traced.last.ir
    out_def = spec.defs[-1]
    wrong_body = type(out_def.body)(out_def.body.a, out_def.body.a)
    wrong_prog = type(spec)(spec.inputs, [*spec.defs[:-1], type(out_def)(out_def.name, out_def.vars, out_def.shape, wrong_body)], spec.outputs)
    wrong_cu = cuda.emit(wrong_prog)

    monkeypatch.setenv("LEMMA_LLM", "1")
    add_pair_coincide = lm.compile(add_pair_coincide_fn)

    attempts = []
    monkeypatch.setattr(llm, "propose", lambda *a, **k: wrong_cu)
    monkeypatch.setattr(
        llm,
        "propose_proof",
        lambda laws, skel, *a, **k: (attempts.append(1), skel.replace("?", "finally"))[1],
    )

    with pytest.raises(verify.Rejected):
        add_pair_coincide(x0, y0)
    assert len(attempts) == 2


def test_strip_fences_and_lemmas_signatures():
    assert llm._strip_fences("```bend\nimport Base\n```") == "import Base"
    assert llm._strip_fences("  import Base  ") == "import Base"
    sigs = llm._lemmas_signatures()
    assert "law sum_init:" in sigs
    assert "def sum_init(" not in sigs
