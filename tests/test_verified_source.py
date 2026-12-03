"""The public verified-source path and its connection to the IR actually executed."""
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, prove, python_frontend, verify


def affine(x, scale, bias):
    scaled = x * scale
    scaled = scaled + bias
    return -scaled


needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")


@needs_bend
@pytest.mark.parametrize("shape", [(3, 5), (1, 4), (4, 1), (1, 1)])
def test_source_and_candidate_proofs_compose(shape, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    rows, cols = shape
    data = np.arange(rows * cols, dtype=float).reshape(shape)
    weights = np.arange(cols, dtype=float) + 2
    x, scale, bias = lm.tensor(data), lm.tensor(weights), lm.ones(cols)
    reference = lm.compile(affine, model="test/model", effort="high", verified_source=True)
    np.testing.assert_array_equal(reference(bias=bias, x=x, scale=scale).numpy(), -(data * weights + 1))
    assert reference.status == "reference" and reference.last.source_proof.claim
    directory = Path(reference.last.dir)
    # Compile a candidate with its sum commuted, so the end-to-end proof
    # also exercises the existing algebraic verifier.
    spec = reference.spec
    d, = spec.defs
    total = d.body.a
    candidate = core.Program(spec.inputs, [replace(d, body=core.Neg(core.Add(total.b, total.a)))], spec.outputs)
    (directory / "candidate.cu").write_text(cuda.emit(candidate))

    compiled = lm.compile(affine, model="test/model", effort="high", verified_source=True)
    np.testing.assert_array_equal(compiled(x, scale, bias).numpy(), -(data * weights + 1))
    assert compiled.status == "verified"
    np.testing.assert_array_equal(compiled(lm.tensor(data + 1), scale, bias).numpy(),
                                  -((data + 1) * weights + 1))
    assert len(compiled.kernels) == 1
    claim = (directory / "CLAIM.bend").read_text()
    source_claim = (directory / "SOURCE.bend").read_text()
    assert "PB.compile(" in source_claim and "law source_result:" in claim
    assert "def reads_in_bounds(" in source_claim and "def result_shape(" in source_claim
    if shape == (3, 5):
        for entry, mode in (("SOURCE.bend", "--verdict"), ("FLAT_SOURCE.bend", "--check-only"),
                            ("GLUE.bend", "--check-only")):
            result = subprocess.run([prove.bend_binary(), entry, mode], cwd=directory,
                                    capture_output=True, text=True, timeout=60)
            assert result.returncode == 0 and "ALL PROOFS CHECK" in result.stdout, result.stdout + result.stderr


@needs_bend
def test_host_lowering_cannot_change_the_operator(monkeypatch):
    def product(x, y):
        return x * y

    materialize = python_frontend.SourceProgram.materialize

    def wrong(source):
        program = materialize(source)
        d, = program.defs
        program.defs[0] = replace(d, body=core.Add(d.body.a, d.body.b))
        return program

    monkeypatch.setattr(python_frontend.SourceProgram, "materialize", wrong)
    compiled = lm.compile(product, model="test/model", effort="high", verified_source=True)
    with pytest.raises(verify.Rejected, match="source lowering"):
        compiled(lm.ones(2, 3), lm.ones(3))
    assert not compiled.kernels


@needs_bend
def test_wrong_candidate_cannot_reuse_source_proof():
    x = lm.ones(3, 3)
    v = lm.ones(3)
    source = python_frontend.capture(affine, dict(x=x, scale=v, bias=v))
    spec = source.materialize()
    d, = spec.defs
    bad_read = core.Read("arg2", (core.IVar("v0"),))
    wrong = core.Program(spec.inputs, [replace(d, body=core.Neg(core.Add(d.body.a.a, bad_read)))],
                         spec.outputs)
    # All input values here are one. Both readings also stay in bounds.
    # Only the equation distinguishes the wrong row from the right column.
    assert not prove.check(spec, wrong, source=source).ok
    assert not prove.check(wrong, wrong, source=source).ok


@needs_bend
def test_universal_proof_rejects_a_broken_unused_operator(tmp_path):
    # This mutation would pass every check of an addition-only example.
    # It must break the proof for arbitrary source programs.
    library = Path(prove.HERE) / "bend"
    for name in ("SourceKernel.bend", "PythonTensor.bend", "PythonBlock.bend"):
        shutil.copy(library / name, tmp_path)
    lowering = tmp_path / "PythonTensor.bend"
    original = lowering.read_text()
    broken = original.replace("case Times{a,b}: K.Mul{lower(", "case Times{a,b}: K.Add{lower(")
    assert broken != original
    lowering.write_text(broken)
    result = subprocess.run([prove.bend_binary(), "PythonBlock.bend", "--verdict"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert "SOME PROOFS FAIL" in result.stdout + result.stderr and "sound" in result.stdout + result.stderr


def test_no_source_proof_without_bend(monkeypatch):
    monkeypatch.setenv("LEMMA_BEND", "/bin/true")
    compiled = lm.compile(affine, model="test/model", effort="high", verified_source=True)
    with pytest.raises(verify.Rejected, match="source lowering"):
        compiled(lm.ones(2, 3), lm.ones(3), lm.ones(3))
    assert not compiled.kernels


@needs_bend
def test_source_requires_the_independent_verdict(monkeypatch):
    monkeypatch.setattr(prove, "check_generated", lambda *args: (False, "independent check failed"))
    compiled = lm.compile(affine, model="test/model", effort="high", verified_source=True)
    with pytest.raises(verify.Rejected, match="source lowering"):
        compiled(lm.ones(2, 3), lm.ones(3), lm.ones(3))
    assert not compiled.kernels
