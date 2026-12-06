"""Shared fixtures.  Every test gets its own LEMMA_CACHE (nothing is written
into the repo), the reference interpreter as the device, and a fixed seed."""
import numpy as np
import pytest

import lemma as lm
from lemma import prove, verify
from verify_timing import (  # noqa: F401  (pytest --verify-times=FILE.json)
    pytest_addoption, pytest_configure, pytest_unconfigure, pytest_runtest_call,
    pytest_runtest_makereport, pytest_sessionfinish)

# the binary lemma itself would use: $LEMMA_BEND, `bend` on PATH, or ~/.bend/bin/bend
HAVE_BEND = prove.bend_binary() is not None


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path / "lemma-cache"))
    monkeypatch.setenv("LEMMA_QUIET", "1")
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_LLM", "0")
    # Tests that turn the LLM on replace it with a stub, so Codex need not be installed.
    monkeypatch.setattr(verify, "llm_ready", lambda: True)
    # The reference and gradient oracles in the legacy suite use FP64 tolerances.
    monkeypatch.setenv("LEMMA_DTYPE", "float64")
    lm.manual_seed(0)
    yield


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def T(a):
    """A real lemma tensor from anything array-like (ints become floats)."""
    return lm.tensor(np.asarray(a, dtype=np.float64))


def close(t, expected, rtol=1e-12, atol=1e-13):
    got = t.numpy() if isinstance(t, lm.Tensor) else np.asarray(t)
    expected = np.asarray(expected, dtype=np.float64)
    assert got.shape == expected.shape, f"shape {got.shape} != {expected.shape}"
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
