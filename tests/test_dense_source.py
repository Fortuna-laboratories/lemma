"""Public verification and execution of dense tensor blocks."""
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pytest

import lemma as lm
from examples.small_architectures import residual_mlp
from lemma import core, cuda, prove, python_frontend, verify


def dense(x, w, bias):
    projection = x @ w
    return (projection + bias).relu()


def compile_source(fn):
    return lm.compile(fn, model="test/model", effort="high", verified_source=True)


needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")


@needs_bend
@pytest.mark.parametrize("dims", [(2, 3, 4), (1, 3, 1), (2, 1, 4)])
def test_verified_dense_specialization(dims, rng):
    m, k, n = dims
    compiled = compile_source(dense)
    w, bias = rng.normal(size=(k, n)), rng.normal(size=n)
    for _ in range(2):
        x = rng.normal(size=(m, k))
        got = compiled(lm.tensor(x), lm.tensor(w), lm.tensor(bias))
        np.testing.assert_allclose(got.numpy(), np.maximum(x @ w + bias, 0), atol=1e-12)
    assert len(compiled.kernels) == 1
    assert compiled.last.source_proof.ok


@needs_bend
def test_existing_residual_mlp(rng):
    compiled = compile_source(residual_mlp)
    x, up, bias, down = [rng.normal(size=s) for s in ((2, 3), (3, 4), (4,), (4, 3))]
    out = compiled(*(lm.tensor(a) for a in (x, up, bias, down)))
    np.testing.assert_allclose(out.numpy(), x + np.maximum(x @ up + bias, 0) @ down, atol=1e-12)
    assert compiled.last.source_proof.ok


@needs_bend
def test_corrupt_dense_lowering_is_rejected(monkeypatch):
    x, w, bias = lm.ones(2, 3), lm.ones(3, 4), lm.ones(4)
    source = python_frontend.capture(dense, dict(x=x, w=w, bias=bias))
    materialize = type(source).materialize

    def wrong(source):
        spec = materialize(source)
        last = spec.defs[-1]
        spec.defs[-1] = replace(last, body=core.Neg(last.body))
        return spec

    monkeypatch.setattr(type(source), "materialize", wrong)
    compiled = compile_source(dense)
    with pytest.raises(verify.Rejected, match="source lowering"):
        compiled(x, w, bias)
    assert not compiled.kernels


@pytest.mark.parametrize("weight,bias", [((2, 4), (4,)), ((3, 4), (3,))])
def test_incompatible_dense_shapes(weight, bias):
    compiled = compile_source(dense)
    with pytest.raises(python_frontend.Unsupported):
        compiled(lm.ones(2, 3), lm.ones(*weight), lm.ones(*bias))
    assert not compiled.kernels


@needs_bend
def test_changed_contraction_length_is_rejected():
    # The emitter can number the only extent zero in both programs even
    # though its numerical value differs. Shapes must pin down its meaning.
    source = python_frontend.capture(dense, dict(x=lm.ones(2, 3), w=lm.ones(3, 4), bias=lm.ones(4)))
    spec = source.materialize()
    first = spec.defs[0]
    spec.defs[0] = replace(first, body=replace(first.body, size=2))
    assert not prove.check_frontend(source, spec).ok


@needs_bend
@pytest.mark.parametrize("dims", [(2, 3, 4), (1, 3, 1), (2, 1, 4), (1, 1, 1)])
def test_dense_candidate_installation(monkeypatch, rng, dims):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    m, k, n = dims
    x, w, bias = [rng.normal(size=s) for s in ((m, k), (k, n), (n,))]
    inputs = tuple(lm.tensor(a) for a in (x, w, bias))
    reference = compile_source(dense)
    reference(*inputs)
    directory = Path(reference.last.dir)
    spec = reference.spec
    product, addition, activation = spec.defs
    # Fuse the matrix product, broadcast bias and activation into one kernel.
    fused = replace(activation, body=core.Fn("relu", core.Add(product.body, addition.body.b)))
    candidate = core.Program(spec.inputs, [fused], spec.outputs)
    (directory / "candidate.cu").write_text(cuda.emit(candidate))
    compiled = compile_source(dense)
    np.testing.assert_allclose(compiled(*inputs).numpy(), np.maximum(x @ w + bias, 0), atol=1e-12)
    assert compiled.status == "verified", compiled.last.detail
    assert "law source_result:" in (directory / "CLAIM.bend").read_text()


@needs_bend
def test_shape_certificate_rejects_dropped_output_rows():
    # A consistently undersized host result can stay in bounds and match
    # every IR body. Its declared shape still disagrees with matrix product.
    source = python_frontend.capture(dense, dict(x=lm.ones(2, 3), w=lm.ones(3, 4), bias=lm.ones(4)))
    truncated = replace(source, steps=tuple(replace(step, shape=(1, 4)) for step in source.steps))
    verdict = prove.check_frontend(truncated, truncated.materialize())
    assert not verdict.ok
    assert "BendTT rejected" in verdict.reason


@needs_bend
def test_independent_checker_catches_swapped_dot_indices(tmp_path, monkeypatch):
    from lemma import dense_claim

    library = tmp_path / "bend"
    library.mkdir()
    for name in dense_claim.SOURCE_LIBRARIES:
        shutil.copy(Path(prove.HERE) / "bend" / name, library)
    compiler = library / "DenseInstruction.bend"
    correct = compiler.read_text()
    broken = correct.replace("Dot{s,At{a,[1n,0n]},At{b,[0n,2n]}}",
                             "Dot{s,At{a,[0n,1n]},At{b,[0n,2n]}}")
    assert broken != correct
    compiler.write_text(broken)
    monkeypatch.setattr(prove, "HERE", str(tmp_path))
    source = python_frontend.capture(dense, dict(x=lm.ones(3, 3), w=lm.ones(3, 4), bias=lm.ones(4)))
    verdict = prove.check_frontend(source, source.materialize())
    assert not verdict.ok
    assert "BendTT rejected" in verdict.reason
