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
