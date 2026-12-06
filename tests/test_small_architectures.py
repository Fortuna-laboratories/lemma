"""Compare the source, IR replay and admitted candidates to the NumPy models."""
import hashlib
from pathlib import Path

import pytest

import lemma as lm
from lemma import core, verify
from examples.benchmark_small_architectures import check_outputs, prepare
from examples.historical_architectures import cases as historical_cases
from examples.small_architectures import cases as small_cases
from conftest import HAVE_BEND


HISTORICAL = historical_cases()
CASES = (*small_cases(), *HISTORICAL)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_architecture_trace_and_replay(case):
    if case.keeps_loops:
        with pytest.raises(verify.Rejected, match="unsupported loop construct: a slice of a tensor") as err:
            lm.compile(case.model)(*case.inputs(12))
        assert err.value.kernel.status == "rejected"
    compiled = lm.compile(case.model, loops=not case.keeps_loops, model="test/model", effort="high")
    for seed in (12, 73):
        args = case.inputs(seed)
        expected = case.expected(*args)
        check_outputs(case.model(*args), expected, rtol=1e-10, atol=1e-12)
        check_outputs(compiled(*args), expected, rtol=1e-10, atol=1e-12)
        if seed == 12:
            kernel = compiled.last
            assert isinstance(compiled.spec, core.Program)
        else:
            assert compiled.last is kernel
        assert len(compiled.kernels) == 1


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
@pytest.mark.parametrize("case", HISTORICAL, ids=lambda case: case.name)
def test_saved_optimizer_cuda_in_default_precision(case, monkeypatch):
    from examples.benchmark_torch_compile import fixtures, lemma_run

    monkeypatch.delenv("LEMMA_DTYPE", raising=False)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    saved = Path(__file__).resolve().parents[1] / "examples/proposals/historical"
    _, stats = lemma_run(case, fixtures(case, 3, hashlib.sha256()), "cpu", 0, "model", saved)
    assert stats["changed_ir"] and stats["candidate_stages"] < stats["baseline_stages"]


@pytest.mark.skipif(not HAVE_BEND, reason="candidate admission requires Bend")
@pytest.mark.parametrize(("case", "strict"), [
    *(pytest.param(case, False, id=case.name) for case in CASES if not case.keeps_loops),
    *(pytest.param(case, True, id=f"{case.name}-strict") for case in HISTORICAL),
])
def test_architecture_candidate_replay(case, strict, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1" if strict else "0")
    initial = case.inputs(12)
    compiled = prepare(case, initial)
    # Flat compilation returns the original trace on its first call. Exercise
    # the installed executor on two additional inputs of the same shape.
    for args in (initial, case.inputs(37), case.inputs(73)):
        expected = case.expected(*args)
        check_outputs(compiled(*args), expected, rtol=2e-6, atol=2e-7)
        assert compiled.status == "verified", compiled.last.detail
        assert compiled.last.executor is not None
        assert isinstance(compiled.last.candidate, core.Program)
        if args is initial:
            kernel = compiled.last
        else:
            assert compiled.last is kernel
        assert len(compiled.kernels) == 1
