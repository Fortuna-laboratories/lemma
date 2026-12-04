"""The CUDA reader proves how the exact launch tree computes the candidate IR."""
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import pytest

import lemma as lm
from lemma import agent_workspace, clang, core, cuda_lower, kernels, prove, verify

from conftest import HAVE_BEND, T

pytestmark = [
    pytest.mark.skipif(not clang.available(), reason="the verified reader uses libclang"),
    pytest.mark.skipif(not HAVE_BEND, reason="the verified reader uses Bend"),
]


def spec(width=4):
    # An index input lives in a separate namespace in the kernel evaluator.
    # The CUDA parameters below also use a different order than these inputs.
    inputs = [core.Input("idx", (width,), "index", width),
              core.Input("x", (width,)), core.Input("y", (width,))]
    i = (core.IVar("i"),)
    x, y = core.Read("x", i), core.Read("y", i)
    rhs = core.Add(core.Mul(core.Neg(y), x), core.Add(x, core.Neg(y)))
    return core.Program(inputs, [core.Def("z", ("i",), (width,), rhs)], ["z"])


PARAMS = "const float* y, float* out, const float* x"
BODY = "out[t] = (-y[t] * x[t]) + (x[t] - y[t]);"
GLOBAL = "blockIdx.x * blockDim.x + threadIdx.x"


def source(body, params=PARAMS, grid=1, block=4):
    return (f"// lemma: launch z grid {grid} block {block}\n"
            f"__global__ void z({params}) {{ {body} }}\n")


def inputs(width):
    return {"x": np.arange(width, dtype=np.float64) + 1,
            "y": np.arange(width, dtype=np.float64) - 2,
            "idx": np.arange(width, dtype=np.int32)}


@pytest.mark.parametrize(("width", "body"), [
    (1, BODY.replace("[t]", "[threadIdx.x]")),
    (4, "int t = threadIdx.x; " + BODY),
    (1024, "unsigned t = threadIdx.x; " + BODY),
])
def test_verified_launch_reads_the_right_buffers_in_every_lane(width, body):
    program, plan = kernels.lift_verified(source(body, block=width), spec(width))
    assert plan.buffers == {"z": width} and not plan.updates
    assert plan.launches == (kernels.Launch("z", 1, width, ("y", "z", "x")),)
    assert program.inputs == spec(width).inputs and program.outputs == ["z"]
    values = inputs(width)
    expected = -values["y"] * values["x"] + (values["x"] - values["y"])
    np.testing.assert_array_equal(core.run(program, values)["z"], expected)


@pytest.mark.parametrize("src", [
    source("out[threadIdx.x] = x[threadIdx.x];", grid=2),
    source("out[threadIdx.x] = x[threadIdx.x];", block=3),
    source("out[0] = x[threadIdx.x];"),
    source("out[threadIdx.x] = x[0];"),
    source("int t = 0; " + BODY),
    source("out[threadIdx.x] = x[blockIdx.x];"),
    source("out[threadIdx.x] = out[threadIdx.x];"),
    source("int t = threadIdx.x; " + BODY + " __syncthreads();"),
    source("int t = threadIdx.x; " + BODY + BODY),
    source("out[threadIdx.x] = x[threadIdx.x];", params="const float* x, float* out, float* z"),
    "// lemma: update z x\n" + source("out[threadIdx.x] = x[threadIdx.x];"),
])
def test_mandatory_verified_mode_refuses_uncovered_cuda(monkeypatch, src):
    monkeypatch.setenv("LEMMA_VERIFIED_CUDA", "1")
    with pytest.raises(clang.Reject):
        kernels.read_candidate(src, spec())


def test_workspace_requires_the_same_verified_reader(monkeypatch):
    monkeypatch.setenv("LEMMA_VERIFIED_CUDA", "1")
    program = spec()
    values = inputs(4)
    first = (values, core.run(program, values))
    src = source("int t = threadIdx.x; " + BODY)
    assert agent_workspace.check_source(program, first, src).startswith("PASS.")
    legacy = ("__global__ void z(float* out, const float* y, const float* x) {\n"
              "    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 4) return;\n"
              + BODY.replace("[t]", "[i]") + "\n}\n")
    with monkeypatch.context() as compatibility:
        compatibility.delenv("LEMMA_VERIFIED_CUDA")
        assert agent_workspace.check_source(program, first, legacy).startswith("PASS.")
    with pytest.raises(clang.Reject):
        agent_workspace.check_source(program, first, legacy)


def test_lift_soundness_and_candidate_equivalence_are_distinct():
    program = spec()
    wrong = source("int t = threadIdx.x; out[t] = x[t] - y[t];")
    candidate, _ = kernels.lift_verified(wrong, program)
    values = inputs(4)
    np.testing.assert_array_equal(core.run(candidate, values)["z"], values["x"] - values["y"])
    assert not prove.check(program, candidate).ok


def test_checked_lowering_rejects_an_incorrectly_materialized_host_program(monkeypatch):
    # Simulate a decoder bug swapping the input to an otherwise correct copy.
    monkeypatch.setattr(cuda_lower, "_decode", lambda node, names, axis: core.Read("y", (axis,)))
    src = source("out[threadIdx.x] = x[threadIdx.x];")
    with pytest.raises(clang.Reject, match="Bend refused"):
        kernels.read_candidate(src, spec())


def test_cached_submission_saves_a_replayable_lowering_proof(monkeypatch):
    monkeypatch.setenv("LEMMA_VERIFIED_CUDA", "1")
    monkeypatch.setenv("LEMMA_STRICT", "1")

    def pointwise(x, y):
        return x - y

    values = inputs(4)
    args = T(values["x"]), T(values["y"])
    reference = lm.compile(pointwise, model="test/model", effort="high", loops=False)
    reference(*args)
    directory = Path(reference.last.dir)
    text = ("// lemma: launch ret grid 2 block 2\n"
            "__global__ void ret(const float* y, float* out, const float* x) {\n"
            "    unsigned t = blockIdx.x * blockDim.x + threadIdx.x; out[t] = x[t] - y[t];\n}\n")
    (directory / "candidate.cu").write_text(text)
    compiled = lm.compile(pointwise, model="test/model", effort="high", loops=False)
    result = compiled(*args)
    assert compiled.status == "verified", compiled.last.detail
    np.testing.assert_array_equal(result.numpy(), values["x"] - values["y"])
    for name, flag in (("CUDA-LOWERING.bend", "--check-only"), ("CUDA-VECTOR.bend", "--verdict")):
        proof = directory / name
        assert hashlib.sha256(text.encode()).hexdigest() in proof.read_text().splitlines()[0]
        checked = subprocess.run([prove.bend_binary(), str(proof), flag], capture_output=True,
                                 text=True, timeout=30)
        log = checked.stdout + checked.stderr
        assert checked.returncode == 0 and "ALL PROOFS CHECK" in log and "SOME PROOFS FAIL" not in log, log

    proof = directory / "CUDA-VECTOR.bend"
    original = proof.read_text()
    assert "H.Minus{" in original
    proof.write_text(original.replace("H.Minus{", "H.Plus{"))
    changed = subprocess.run([prove.bend_binary(), str(proof), "--verdict"], capture_output=True,
                             text=True, timeout=30)
    assert changed.returncode != 0


def test_large_grid_is_proved_without_enumerating_threads():
    width = 2**30
    src = source(f"int t = {GLOBAL}; " + BODY, grid=width // 256, block=256)
    program, plan = kernels.lift_verified(src, spec(width))
    assert plan.buffers == {"z": width} and program.shape_of("z") == (width,)


def test_macro_expanded_parameters_keep_distinct_bindings():
    src = "#define INPUTS const float* x, const float* y\n" + source(
        "out[threadIdx.x] = x[threadIdx.x] - y[threadIdx.x];", params="INPUTS, float* out")
    candidate, _ = kernels.lift_verified(src, spec())
    values = inputs(4)
    np.testing.assert_array_equal(core.run(candidate, values)["z"], values["x"] - values["y"])


def test_switch_to_mandatory_lowering_readmits_cached_executor(monkeypatch):
    def difference(x, y):
        return x - y

    monkeypatch.delenv("LEMMA_VERIFIED_CUDA", raising=False)
    args = T([1., 2.]), T([4., 7.])
    reference = lm.compile(difference, model="test/model", effort="high", loops=False)
    reference(*args)
    directory = Path(reference.last.dir)
    legacy = """__global__ void ret(float* out, const float* x, const float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2) return;
    out[i] = x[i] - y[i];
}
"""
    (directory / "candidate.cu").write_text(legacy)
    compiled = lm.compile(difference, model="test/model", effort="high", loops=False)
    compiled(*args)
    assert compiled.status == "verified"
    monkeypatch.setenv("LEMMA_VERIFIED_CUDA", "1")
    with pytest.raises(verify.Rejected) as refusal:
        compiled(*args)
    assert Path(refusal.value.kernel.dir) == directory
    assert (directory / "candidate.cu").read_text() == legacy


@pytest.mark.parametrize(("grid", "block", "body"), [
    (2, 2, BODY.replace("[t]", f"[{GLOBAL}]")),
    (2, 2, f"int t = {GLOBAL}; " + BODY),
    (129, 8, f"unsigned t = {GLOBAL}; " + BODY),
])
def test_each_block_writes_its_own_output_range(grid, block, body):
    width = grid * block
    src = source(body, grid=grid, block=block)
    program, plan = kernels.lift_verified(src, spec(width))
    assert plan.buffers == {"z": width}
    assert plan.launches == (kernels.Launch("z", grid, block, ("y", "z", "x")),)
    assert plan.lowering_proof
    values = inputs(width)
    expected = -values["y"] * values["x"] + (values["x"] - values["y"])
    np.testing.assert_array_equal(core.run(program, values)["z"], expected)


@pytest.mark.parametrize(("body", "grid", "block"), [
    ("out[threadIdx.x] = x[threadIdx.x];", 2, 2),
    (f"out[threadIdx.x] = x[{GLOBAL}];", 2, 2),
    (f"out[{GLOBAL}] = x[threadIdx.x];", 2, 2),
    ("unsigned t = blockIdx.x * gridDim.x + threadIdx.x; " + BODY, 4, 1),
    (f"unsigned t = {GLOBAL}; " + BODY, 3, 1),   # an unwritten output
    (f"unsigned t = {GLOBAL}; " + BODY, 5, 1),   # a write past the allocation
])
def test_multiblock_indices_and_geometry_are_checked(monkeypatch, body, grid, block):
    monkeypatch.setenv("LEMMA_VERIFIED_CUDA", "1")
    with pytest.raises(clang.Reject):
        kernels.read_candidate(source(body, grid=grid, block=block), spec(4))


def test_launch_parameters_with_abi_changing_attributes_are_refused():
    src = source("out[threadIdx.x] = x[threadIdx.x];",
                 params="const float* const x [[clang::pass_object_size(0)]], float* out")
    with pytest.raises(clang.Reject, match="attribute on parameter"):
        clang.parse(src)
