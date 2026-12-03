"""Fused row energy and the independently checked block schedule."""
from pathlib import Path
import runpy

import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, gpu, prove, reduction


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "row_energy.py"


def program(rows=9, width=32, squared=False):
    x = core.Input("x", (rows, width))
    load = core.Read("x", (core.IVar("i"), core.IVar("k")))
    term = core.Mul(load, load) if squared else load
    d = core.Def("ret", ("i",), (rows,), core.Sum("k", width, term))
    return core.Program([x], [d], ["ret"])


@pytest.mark.parametrize("width", (32, 64, 128, 256))
@pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
def test_shared_reduction_tree_is_a_serial_fold(width):
    assert reduction.certified(width, prove.bend_binary())


@pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
def test_schedule_proof_accounts_for_each_lane(monkeypatch):
    correct = reduction._certificate
    monkeypatch.setattr(reduction, "_certificate",
                        lambda width: correct(width).replace("T.Leaf{1n}", "T.Leaf{0n}"))
    # Bypass the process cache for this separate tree. The fold now counts
    # lane 0 twice and omits lane 1, so reassociation cannot prove the law.
    assert not reduction.certified.__wrapped__(32, prove.bend_binary())


def test_schedule_requires_exact_input_layout_and_a_checked_width():
    p = program(squared=True)
    (d,) = p.defs
    assert reduction.row_reduction(d, p) == (32, True)
    p.inputs[0] = core.Input("x", (32, 9))
    assert reduction.row_reduction(d, p) is None
    p = program(width=33)
    assert reduction.row_reduction(p.defs[0], p) is None
    assert not reduction.certified(32, None)


@pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
def test_row_energy_example_uses_verified_fusion(monkeypatch, rng):
    monkeypatch.delenv("LEMMA_CACHE", raising=False)
    energy = runpy.run_path(str(EXAMPLE))["row_energy"]
    x = rng.normal(size=(2048, 256))
    energy(lm.tensor(x))
    assert energy.status == "verified", energy.last.detail
    candidate = energy.last.candidate
    assert len(energy.last.ir.defs) == 2 and len(candidate.defs) == 1
    assert reduction.row_reduction(candidate.defs[0], candidate) == (256, True)
    x = rng.normal(size=x.shape)
    np.testing.assert_allclose(energy(lm.tensor(x)).numpy(), np.einsum("ij,ij->i", x, x))


@pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")
@pytest.mark.parametrize("shape", [(17, 64), (7, 45)])
def test_new_shape_generates_fusion_without_a_candidate(shape, rng):
    energy = runpy.run_path(str(EXAMPLE))["row_energy"]
    x = rng.normal(size=shape)
    energy(lm.tensor(x))
    k = energy.last
    assert k.status == "verified", k.detail
    assert len(k.candidate.defs) == 1
    cache = Path(k.dir)
    assert not (cache / "candidate.cu").exists()
    assert "proposed elementwise-to-sum fusion" in (cache / "report.txt").read_text()
    np.testing.assert_allclose(energy(lm.tensor(-x)).numpy(), (x * x).sum(axis=1))


def test_unmatched_program_with_fusion_enabled_uses_reference():
    @lm.compile(fuse=True, model="test/model", effort="high")
    def square(x):
        return x * x

    x = lm.tensor([1.5, 2.0])
    square(x)
    assert square.status == "reference" and square.last.detail == "no candidate"
    np.testing.assert_array_equal(square(x).numpy(), [2.25, 4.0])


def test_fusion_respects_an_existing_candidate():
    def energy(x):
        return (x * x).sum(1)

    x = lm.rand(4, 8)
    first = lm.compile(energy, model="test/model", effort="high")
    first(x)
    cache = Path(first.last.dir)
    # A user has deliberately chosen the original two kernels for this shape.
    original = cuda.emit(first.last.ir)
    (cache / "candidate.cu").write_text(original)
    fused = lm.compile(energy, fuse=True, model="test/model", effort="high")
    fused(x)
    assert fused.status == "verified", fused.last.detail
    assert len(fused.last.candidate.defs) == 2
    assert (cache / "candidate.cu").read_text() == original


@pytest.mark.skipif(not gpu.available() or prove.bend_binary() is None, reason="needs CUDA and Bend")
@pytest.mark.parametrize("square", (False, True))
@pytest.mark.parametrize("width", (32, 64, 128, 256))
def test_checked_cooperative_reduction_on_gpu(square, width, rng):
    p = program(width=width, squared=square)
    run = gpu.GpuProgram(cuda.emit(p), p, cooperative=True)
    assert run.cooperative_names == ("ret",)
    x = rng.normal(size=p.inputs[0].shape).astype(np.float32)
    expected = (x**2 if square else x).sum(axis=1, dtype=np.float64)
    np.testing.assert_allclose(run({"x": x})["ret"], expected, rtol=2e-6, atol=3e-6)
