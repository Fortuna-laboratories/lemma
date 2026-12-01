"""Backend selection and numeric checks at the boundary of the proof."""
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, gpu, verify


def test_gpu_compiles_the_checked_equations(monkeypatch):
    def square(x):
        return x * x

    x = lm.tensor([2.0, -3.0])
    first = lm.compile(square)
    first(x)
    directory = Path(first.last.dir)
    canonical = (directory / "spec.cu").read_text()
    (directory / "candidate.cu").write_text("// independent proposal\n" + canonical)
    built = []

    def build(src, ir, *, cooperative):
        assert cooperative
        built.append(src)
        assert src == cuda.emit(ir)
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
    assert compiled.status == "verified" and built == [canonical]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_matching_nonfinite_values_cannot_admit_a_candidate(value):
    outputs = {"loss": np.asarray(value)}
    assert "nonfinite" in verify._close(outputs, outputs, ["loss"])
