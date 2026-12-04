"""Public proof, execution and rejection tests for reductions and flattening."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from examples import historical_mnist
from examples.historical_mnist import mnist_mlp
from examples.small_architectures import linear_readout
from lemma import core, cuda, prove, python_frontend


pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="requires Bend")


def column_sum(x):
    return x.sum(dim=0)


def flatten_image(x):
    return x.flatten(1)


def compile_source(fn):
    return lm.compile(fn, model="test/model", effort="high", verified_source=True)


@pytest.mark.parametrize("shape", [(3, 5), (1, 4), (3, 1)])
@pytest.mark.parametrize("axis", [0, 1])
def test_axis_sums(shape, axis, rng):
    x = rng.normal(size=shape)
    if axis == 1:
        weights = rng.normal(size=shape[1])
        fn = compile_source(linear_readout)
        inputs = [lm.tensor(x), lm.tensor(weights)]
        expected = (x * weights).sum(axis=1)
    else:
        fn = compile_source(column_sum)
        inputs = [lm.tensor(x)]
        expected = x.sum(axis=0)
    np.testing.assert_allclose(fn(*inputs).numpy(), expected)
    assert fn.last.source_proof.ok
    (Path(fn.last.dir) / "candidate.cu").write_text(cuda.emit(fn.spec))
    candidate = compile_source(fn.fn)
    np.testing.assert_allclose(candidate(*inputs).numpy(), expected)
    assert candidate.status == "verified", candidate.last.detail


@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 1, 4, 2), (1, 1, 1)])
def test_flatten_keeps_batch_and_row_major_order(shape):
    x = np.arange(np.prod(shape), dtype=float).reshape(shape)
    compiled = compile_source(flatten_image)
    np.testing.assert_array_equal(compiled(lm.tensor(x)).numpy(), x.reshape(shape[0], -1))
    proof = (Path(compiled.last.dir) / "SOURCE.bend").read_text()
    assert "flatten0_axis1" in proof


def test_pointwise_vector_result(rng):
    def polynomial(x, y):
        return x * x + y

    x, y = rng.normal(size=(2, 7))
    compiled = compile_source(polynomial)
    np.testing.assert_allclose(compiled(lm.tensor(x), lm.tensor(y)).numpy(), x * x + y)
    assert compiled.last.source_proof.ok


def test_full_size_mnist_source():
    case = historical_mnist.cases()[0]
    inputs = case.inputs(2026)
    compiled = compile_source(case.model)
    np.testing.assert_allclose(compiled(*inputs).numpy(), case.expected(*inputs), atol=1e-12)
    assert compiled.last.source_proof.ok


def test_existing_mnist_mlp_composes_with_a_cuda_candidate(rng):
    # Keep proof replay fast while exercising batch > 1 and two distinct image axes.
    x, w, b, v, c = [rng.normal(size=s) for s in ((2, 1, 2, 3), (6, 4), (4,), (4, 3), (3,))]
    tensors = [lm.tensor(a) for a in (x, w, b, v, c)]
    expected = np.maximum(0, x.reshape(2, 6) @ w + b) @ v + c
    ref = compile_source(mnist_mlp)
    np.testing.assert_allclose(ref(*tensors).numpy(), expected)
    (Path(ref.last.dir) / "candidate.cu").write_text(cuda.emit(ref.spec))
    candidate = compile_source(mnist_mlp)
    np.testing.assert_allclose(candidate(*tensors).numpy(), expected)
    assert candidate.status == "verified", candidate.last.detail


def test_swapped_square_image_axes_fail_even_when_in_bounds():
    source = python_frontend.capture(flatten_image, dict(x=lm.ones(2, 3, 3)))
    program = source.materialize()
    definition, = program.defs
    batch, row, col = definition.body.idx
    program.defs[0] = replace(definition, body=replace(definition.body, idx=(batch, col, row)))
    assert not prove.check_frontend(source, program).ok


def test_wrong_reduction_axis_fails_even_for_square_input():
    source = python_frontend.capture(column_sum, dict(x=lm.ones(3, 3)))
    program = source.materialize()
    definition, = program.defs
    reduction = definition.body
    wrong = replace(reduction.body, idx=tuple(reversed(reduction.body.idx)))
    program.defs[0] = replace(definition, body=replace(reduction, body=wrong))
    assert not prove.check_frontend(source, program).ok


def test_flatten_shape_certificate_rejects_a_truncated_image():
    source = python_frontend.capture(flatten_image, dict(x=lm.ones(2, 3, 5)))
    flatten, = source.steps
    truncated = replace(source, steps=(replace(flatten, shape=(2, 14)),))
    # Every remaining read is legal, but flatten must produce all 15 columns.
    checked = prove.check_frontend(truncated, truncated.materialize())
    assert not checked.ok
    assert "BendTT rejected" in checked.reason
