import pytest

import lemma as lm
from conftest import HAVE_BEND
from examples import transformer
from experiments.cache_induction import induction
from lemma import control_frontend, prove


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_transformer_cache_induction_at_65536_tokens(tmp_path):
    """Unrolling causal attention here would expose over two billion token pairs."""
    layer = transformer.TransformerLayer(4, 3, 6)

    def capture(fn, x):
        bound = {"x": x, "layer": layer}
        cells, _, _ = lm.compile(fn, loops=True)._discover(bound)
        result = control_frontend.capture(fn, bound, cells)
        assert result is not None
        return result.program

    def certificate(length):
        x = lm.zeros(1, length, 4)
        reference = capture(transformer.parallel, x)
        candidate = capture(transformer.cached, x)
        directory = tmp_path / str(length)
        prove.check_generated.cache_clear()
        result = induction.compare(reference, candidate, directory)
        assert result.checked, result.detail
        return tuple((directory / name).read_bytes() for name in ("CLAIM.bend", "Proof.bend"))

    assert certificate(16) == certificate(65_536)
