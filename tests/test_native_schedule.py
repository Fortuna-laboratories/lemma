"""The scheduler controls only stage placement. The final CUDA must pass both checks."""
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from examples.transformer import TransformerLayer, replay
from lemma import core, cuda, gpu, native_schedule, prove, verify
from conftest import HAVE_BEND

PROPOSALS = Path(__file__).parents[1] / "examples" / "proposals"


def test_decode_rejects_an_extra_store_or_missing_stage():
    good = '__launch_bounds__(32) void schedule() { phase<0>(); phase<1>(); }'
    assert native_schedule.decode(good, 2) == (((0,), (1,)), 32)
    for bad in (good.replace('phase<1>();', ''), good.replace('phase<0>();', 'out[0] = 2.0;'),
                good.replace('phase<1>', 'phase<0>')):
        with pytest.raises(cuda.Reject):
            native_schedule.decode(bad, 2)


@pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
def test_bend_checks_a_dependency_across_barriers():
    i = core.IVar('i')
    def copy(dst, src):
        return core.Def(dst, ('i',), (4,), core.Read(src, (i,)))
    flat = core.Program([core.Input('x', (4,))], [copy('a', 'x'), copy('b', 'a')], ['b'])
    for groups, expected in ((((0,), (1,)), True), (((1,), (0,)), False), (((0, 1),), False)):
        cert = native_schedule.certificate(flat, 'test source', groups)
        ok, _ = prove.check_generated('Schedule.bend', cert, (), prove.bend_binary(), 30)
        assert ok is expected


@pytest.mark.skipif(not (HAVE_BEND and gpu.available()), reason="needs Bend and CUDA")
def test_native_model_schedule_runs_fresh_inputs_and_weights(monkeypatch, rng):
    monkeypatch.setenv('LEMMA_DEVICE', 'gpu')
    layer = TransformerLayer(16, 8, 32)
    x = lm.tensor(rng.normal(size=(2, 8, 16)))
    ref = lm.compile(replay, model="test/model", effort="high")
    ref(x, layer)
    directory = Path(ref.last.dir)
    (directory / 'candidate.loop.json').write_bytes((PROPOSALS / 'transformer_replay_loop.json').read_bytes())
    # First compilation discovers the concrete equations and their cache address.
    compiler = lm.compile(replay, model="test/model", effort="high")
    compiler(x, layer)
    assert compiler.last.native_origin == 'compiler', compiler.last.detail
    path = directory / ('native-' + native_schedule.key(compiler.last.native.flat))
    text = (PROPOSALS / 'transformer_replay_8.schedule').read_text()
    (path / 'candidate.schedule').write_text(text)
    model = lm.compile(replay, model="test/model", effort="high")
    for _ in range(2):
        layer.k.weight.assign(lm.tensor(rng.normal(scale=.25, size=layer.k.weight.shape)))
        x = lm.tensor(rng.normal(size=x.shape))
        observed = model(x, layer)
        assert model.last.native_origin == 'saved', model.last.detail
        assert model.last.native.source == (path / 'kernel.cu').read_text()
        assert (path / 'Schedule.bend').is_file()
        for got, want in zip(observed, replay(x, layer), strict=True):
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2e-6, atol=1e-8)
    # A complete permutation with the barriers in reverse order cannot run.
    waves = text.splitlines()
    (path / 'candidate.schedule').write_text('\n'.join([waves[0], *reversed(waves[1:-1]), waves[-1]]))
    bad = lm.compile(replay, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match='schedule rejected'):
        bad(lm.zeros(*x.shape), layer)
