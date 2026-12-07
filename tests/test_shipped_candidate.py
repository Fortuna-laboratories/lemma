"""Compile the shipped training examples from candidate CUDA alone."""
import os
from pathlib import Path
import runpy
import shutil

import numpy as np
import pytest

import lemma as lm
from lemma import gpu, prove

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")


@pytest.fixture
def candidate_cache():
    cache = Path(os.environ["LEMMA_CACHE"])
    for candidate in (Path(EXAMPLES) / ".lemma").glob("step-*/candidate.cu"):
        directory = cache / candidate.parent.name
        directory.mkdir(parents=True)
        shutil.copyfile(candidate, directory / "candidate.cu")
    return cache


@pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
@pytest.mark.parametrize("name", ["untyped", "typed", "mixed"])
def test_examples_run_their_proven_candidate(name, candidate_cache, capsys):
    ns = runpy.run_path(os.path.join(EXAMPLES, f"{name}.py"))
    kernel = ns["step"].last
    assert os.path.basename(kernel.dir) == f"step-{kernel.key}"
    assert os.path.isfile(os.path.join(kernel.dir, "candidate.cu")), "the spec's hash changed: no candidate for it"
    assert kernel.status == "verified", kernel.detail
    directory = candidate_cache / f"step-{kernel.key}"
    assert (directory / "PROOF.auto.bend").is_file() and not (directory / "PROOF.bend").exists()
    assert len(kernel.candidate.defs) < len(kernel.ir.defs)
    losses = [float(line.split()[1]) for line in capsys.readouterr().out.splitlines()]
    assert len(losses) == 10 and all(b < a for a, b in zip(losses, losses[1:]))


@pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(
    not gpu.available(), reason="needs CuPy and a CUDA GPU"))])
def test_verified_adam_step_at_large_common_logit_offsets(device, monkeypatch, candidate_cache):
    monkeypatch.setenv("LEMMA_DEVICE", device)
    demo = runpy.run_path(os.path.join(EXAMPLES, "untyped.py"))
    step, model, opt = demo["step"], demo["model"], demo["opt"]
    assert step.status == "verified", step.last.detail
    if device == "gpu":
        assert isinstance(step.last.executor, gpu.GpuProgram), step.last.detail

    # Set the hidden activations to one and all logits to the same constant.
    # This gives analytic parameter gradients and checks every Adam output.
    labels = demo["y"].numpy()
    db = 0.1 - np.bincount(labels, minlength=10) / len(labels)
    gradients = [np.zeros(model.l1.weight.shape), np.zeros(model.l1.bias.shape),
                 np.broadcast_to(db[:, None], model.l2.weight.shape), db]
    b1, b2 = opt.betas
    for offset in (-1000., 0., 1000.):
        for p in (model.l1.weight, model.l2.weight, *opt.m, *opt.v):
            p.assign(lm.zeros(*p.shape))
        model.l1.bias.assign(lm.ones(*model.l1.bias.shape))
        model.l2.bias.assign(lm.tensor(np.full(10, offset)))
        opt.b1t.assign(lm.ones())
        opt.b2t.assign(lm.ones())
        start = [p.numpy() for p in opt.params]
        loss = step(demo["x"], demo["y"])
        np.testing.assert_allclose(loss.item(), np.log(10), rtol=2e-6)
        np.testing.assert_allclose([opt.b1t.item(), opt.b2t.item()], [b1, b2], rtol=2e-7)
        for g, w, p, m, v in zip(gradients, start, opt.params, opt.m, opt.v, strict=True):
            np.testing.assert_allclose(m.numpy(), (1 - b1) * g, rtol=2e-6, atol=1e-10)
            np.testing.assert_allclose(v.numpy(), (1 - b2) * g * g, rtol=2e-6, atol=1e-10)
            # At a bias of 1000, one float32 ulp is roughly 6e-5.
            expected = w - opt.lr * g / (np.abs(g) + opt.eps)
            np.testing.assert_allclose(p.numpy(), expected, rtol=0, atol=5e-5)


@pytest.mark.skipif(prove.bend_binary() is None or not gpu.available(), reason="needs Bend, CuPy and a CUDA GPU")
def test_training_state_stays_on_the_gpu_between_steps(monkeypatch, candidate_cache, capsys):
    """The weights and the moments a step returns are read in place by the next step, and
    come back to the host only when asked for, with the values the interpreter gives. A
    loss an earlier step returned is not overwritten by a later one. The CUDA is the
    candidate shipped for the example: no other text reaches the GPU here."""
    def run(device):
        monkeypatch.setenv("LEMMA_DEVICE", device)
        lm.manual_seed(0)
        demo = runpy.run_path(os.path.join(EXAMPLES, "untyped.py"))
        assert demo["step"].status == "verified", demo["step"].last.detail
        return demo, [demo["step"](demo["x"], demo["y"]) for _ in range(3)]

    ref, ref_losses = run("cpu")
    demo, losses = run("gpu")
    step, model, opt = demo["step"], demo["model"], demo["opt"]
    assert isinstance(step.last.executor, gpu.GpuProgram), step.last.detail
    for t in (model.l1.weight, model.l2.bias, opt.m[0], opt.b1t, losses[0], losses[-1]):
        assert t._v.device is not None and t._v._data is None      # nothing downloaded yet
    for got, want in zip(losses, ref_losses, strict=True):
        np.testing.assert_allclose(got.item(), want.item(), rtol=2e-4, atol=2e-5)
    for name in ("l1", "l2"):
        for got, want in ((getattr(model, name).weight, getattr(ref["model"], name).weight),
                          (getattr(model, name).bias, getattr(ref["model"], name).bias)):
            np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2e-3, atol=2e-4)
    for got, want in ((opt.m[0], ref["opt"].m[0]), (opt.v[1], ref["opt"].v[1]), (opt.b2t, ref["opt"].b2t)):
        np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=2e-3, atol=2e-5)


@pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(
    not gpu.available(), reason="needs CuPy and a CUDA GPU"))])
def test_replay_runs_the_cuda_the_llm_wrote_for_it(device, monkeypatch, rng):
    """examples/transformer.py::replay runs the whole layer on every growing prefix. The
    candidate shipped for it at [2, 8, 16] was written by pi (gpt-6.2-sol) inside lm.compile
    on 2026-12-04: one launch in which every output row computes only its own attention over
    the rows seen so far. It names its length (`// lemma: size n x 1`), so the same text is
    read and proved at other lengths too: 1, 5 and 16 tokens here (every length from 1 to 16,
    see tests/false_negatives/test_replay_padded_rows.py). Here it is read and proved
    again at each length, with the LLM off, and run."""
    from examples import transformer
    from lemma.compiler import Compiled
    from lemma.control_compile import ControlKernel

    monkeypatch.setattr(Compiled, "_trace", lambda *a: pytest.fail("unrolled replay with saved CUDA"))
    monkeypatch.setattr(ControlKernel, "run", lambda *a: pytest.fail("ran replay's Python loops with saved CUDA"))

    monkeypatch.setenv("LEMMA_DEVICE", device)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    cache = Path(os.environ["LEMMA_CACHE"])
    for candidate in (Path(EXAMPLES) / ".lemma").glob("replay-*/candidate.cu"):
        (cache / candidate.parent.name).mkdir(parents=True)
        shutil.copyfile(candidate, cache / candidate.parent.name / "candidate.cu")
    layer = transformer.TransformerLayer(features=16, head=8, hidden=32)
    replay = lm.compile(transformer.replay, model="test/model", effort="high")
    shipped = (Path(EXAMPLES) / ".lemma" / "replay-d8be962d093e" / "candidate.cu").read_bytes()
    for tokens in (8, 1, 5, 16):
        x = lm.tensor(rng.normal(size=(2, tokens, 16)))
        first = replay(x, layer)
        kernel = replay.last
        assert os.path.isfile(os.path.join(kernel.dir, "candidate.cu")), "the spec's hash changed: no candidate for it"
        assert replay.status == "verified", kernel.detail
        assert kernel.lowering == "checked" and kernel.ir == kernel.spec
        assert kernel.lowering_claim and kernel.lowering_certificate
        assert Path(kernel.dir, "candidate.cu").read_bytes() == shipped       # the same text at every length
        if tokens > 1:
            assert "sum[v3:v0 + 1]" in kernel.candidate.text()                  # over the rows seen so far
        if device == "gpu":
            assert isinstance(kernel.executor, gpu.GpuProgram), kernel.detail
        again = replay(lm.tensor(x.numpy()), layer)                             # this call runs the candidate
        for rows in (first, again):
            assert type(rows) is tuple and len(rows) == tokens
            for end, row in enumerate(rows, 1):
                np.testing.assert_allclose(row.numpy(), layer(x[:, :end])[-1].numpy(), rtol=2e-4, atol=2e-5)


@pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(
    not gpu.available(), reason="needs CuPy and a CUDA GPU"))])
def test_decode_runs_the_cuda_the_llm_wrote_for_it(device, monkeypatch, rng):
    """examples/transformer.py::decode_at takes one token against a cache of 16 rows. The
    candidate shipped for it was written by pi (gpt-6.2-sol) inside lm.compile on 2026-12-04:
    one launch that writes the whole cache out with the new row at the position, then attends
    to rows 0..position. Token by token it gives the rows of replay."""
    from examples import transformer

    monkeypatch.setenv("LEMMA_DEVICE", device)
    monkeypatch.setenv("LEMMA_STRICT", "1")
    cache = Path(os.environ["LEMMA_CACHE"])
    for candidate in (Path(EXAMPLES) / ".lemma").glob("decode_at-*/candidate.cu"):
        (cache / candidate.parent.name).mkdir(parents=True)
        shutil.copyfile(candidate, cache / candidate.parent.name / "candidate.cu")
    layer = transformer.TransformerLayer(features=16, head=8, hidden=32)
    x = lm.tensor(rng.normal(size=(2, 6, 16)))
    want = transformer.replay(x, layer)
    step = lm.compile(transformer.decode_at, model="test/model", effort="high")
    keys, values = lm.zeros(16, 2, 8), lm.zeros(16, 2, 8)
    for t in range(6):
        out, keys, values = step(x[:, t], keys, values, lm.tensor([t]), layer)
        assert step.status == "verified", step.last.detail
        if device == "gpu":
            assert isinstance(step.last.executor, gpu.GpuProgram), step.last.detail
        np.testing.assert_allclose(out.numpy(), want[t].numpy(), rtol=2e-4, atol=2e-5)
    assert keys.numpy()[:6].any() and not keys.numpy()[6:].any()
