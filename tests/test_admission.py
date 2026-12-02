"""Backend selection and numeric checks at the boundary of the proof."""
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import core, gpu, verify


def test_gpu_runs_the_candidate_source_as_written(monkeypatch):
    """The text that was lifted and proved is the text handed to the GPU backend,
    comments included, and the backend may not swap in a kernel of its own."""
    def square(x):
        return x * x

    x = lm.tensor([2.0, -3.0])
    first = lm.compile(square)
    first(x)
    directory = Path(first.last.dir)
    candidate = "// independent proposal\n" + (directory / "spec.cu").read_text()
    (directory / "candidate.cu").write_text(candidate)
    built = []

    def build(src, ir, *, cooperative):
        assert not cooperative
        built.append(src)
        def replay(inputs):
            return core.run(ir, inputs)
        replay.cooperative_names = ()
        return replay

    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "GpuProgram", build)
    compiled = lm.compile(square)
    compiled(x)
    np.testing.assert_array_equal(compiled(x).numpy(), [4, 9])
    assert compiled.status == "verified" and built == [candidate]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_matching_nonfinite_values_cannot_admit_a_candidate(value):
    outputs = {"loss": np.asarray(value)}
    assert "nonfinite" in verify._close(outputs, outputs, ["loss"])
