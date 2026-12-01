"""The candidate checked into examples/.lemma must still be the proven one.

Any change to the tracer, the normalizer or the law generator can change the
spec's hash (and silently drop the examples back to "no candidate") or break
the proof.  This test is the one that uses the real cache directory.
"""
import os
import runpy

import pytest

from lemma import prove

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, "examples")


@pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
@pytest.mark.parametrize("name", ["untyped", "typed", "mixed"])
def test_examples_run_their_proven_candidate(name, monkeypatch, capsys):
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    ns = runpy.run_path(os.path.join(EXAMPLES, f"{name}.py"))
    kernel = ns["step"].last
    assert os.path.basename(kernel.dir) == f"step-{kernel.key}"
    assert os.path.isfile(os.path.join(kernel.dir, "candidate.cu")), "the spec's hash changed: no candidate for it"
    assert kernel.status == "verified", kernel.detail
    assert len(kernel.candidate.defs) < len(kernel.ir.defs)
    losses = [float(line.split()[1]) for line in capsys.readouterr().out.splitlines()]
    assert len(losses) == 10 and all(b < a for a, b in zip(losses, losses[1:]))
