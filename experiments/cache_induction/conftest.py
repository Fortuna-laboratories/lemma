"""The experiment's tests run apart from the main suite: `pytest experiments/cache_induction`."""
import numpy as np
import pytest

import lemma as lm
from lemma import verify


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path / "lemma-cache"))
    monkeypatch.setenv("LEMMA_QUIET", "1")
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setattr(verify, "llm_ready", lambda: True)
    lm.manual_seed(0)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
