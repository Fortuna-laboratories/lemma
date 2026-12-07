"""Tests of the two prototype checkers. Neither is part of Lemma's verifier: each writes
its own Bend claim, so a pass shows the prototype works, not that a lowering is proved."""
import shutil
import subprocess
from pathlib import Path

import pytest

import lemma as lm
from examples import recurrent_blocks as blocks, transformer
from experiments.cache_induction import induction, token_scan
from lemma import control_frontend, prove

needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")


@needs_bend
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


@needs_bend
@pytest.mark.parametrize("name", ["lstm", "mamba", "gated_delta"])
def test_token_scan_lifts_the_one_token_proof(name, rng, monkeypatch):
    """The one-token proof is the production gate's; lifting it over time is the prototype."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    weights = blocks.Weights(blocks.parameters(name, rng))
    h, cache = map(lm.tensor, blocks.states(name, rng))
    row = lm.tensor(rng.normal(size=2 if name == "lstm" else 3))
    programs = []
    for fn in blocks.token_functions(name):
        compiled = lm.compile(fn, loops=True)
        compiled(row, h, cache, weights)
        programs.append(compiled.last.ir)
    spec, candidate, wrong = programs
    good = prove.check(spec, candidate)
    assert good.ok and good.claim, (good.reason[:300], good.output[:600])
    feedback = {"h": "ret1", "cache": "ret2"}
    checked, log = token_scan.check(spec, candidate, feedback, good)
    assert checked, log
    assert not token_scan.check(spec, wrong, feedback, good)[0]


@pytest.mark.skipif(not shutil.which("lean"), reason="needs Lean 4")
def test_chunked_delta_streaming_theorem():
    source = Path(__file__).with_name("ChunkedDelta.lean")
    subprocess.run(["lean", "-DwarningAsError=true", str(source)], check=True)
