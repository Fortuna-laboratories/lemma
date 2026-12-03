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
    first = lm.compile(square, model="test/model", effort="high")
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
    compiled = lm.compile(square, model="test/model", effort="high")
    compiled(x)
    np.testing.assert_array_equal(compiled(x).numpy(), [4, 9])
    assert compiled.status == "verified" and built == [candidate]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_matching_nonfinite_values_cannot_admit_a_candidate(value):
    outputs = {"loss": np.asarray(value)}
    assert "nonfinite" in verify._close(outputs, outputs, ["loss"])


def test_rounding_is_allowed_for_at_the_scale_of_the_tensor():
    """A float32 sum near zero carries the rounding of terms as large as its neighbours."""
    reference = {"x": np.array([48.0, 0.0036, -3.0])}
    assert verify._close({"x": np.array([48.0, 0.0036 + 2e-5, -3.0])}, reference, ["x"]) is None
    assert "differs" in verify._close({"x": np.array([48.0, 0.0036 + 2e-3, -3.0])}, reference, ["x"])
    assert "differs" in verify._close({"x": np.array([2e-3])}, {"x": np.array([1e-3])}, ["x"])
