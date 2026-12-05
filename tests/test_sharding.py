"""Multi-device JAX proved against Lemma: sharding annotations and shard_map.

The ground truth is a Lemma function (tests/sharding_specs.py). Each JAX program in
tests/sharding_cases.py computes one of them on a 2 x 3 mesh of virtual CPU devices, with
some sharding: jit shardings, sharding constraints, explicit sharding, or shard_map with
psum, all_gather, psum_scatter, pmean. The programs are lowered and run in a process of their
own, since the device count is fixed when JAX starts. Here:

* the reading of each one, run by the reference interpreter, gives what XLA gave on the six
  devices (the reader is trusted, so this is checked against XLA itself);
* Lemma's own value is what XLA gave, for the right programs, and is not, for the wrong ones;
* Bend proves the right ones equal to the Lemma function, and refuses the wrong ones.
"""
import inspect
import os
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

import lemma as lm  # noqa: E402
from lemma import compiler, core, stablehlo, verify, xla  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402
from sharding_specs import LOOPS, SPECS  # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")
CASES = Path(__file__).with_name("sharding_cases.py")


# The mesh shapes (data, model) every case is run on: six devices as 2 x 3 (the sizes all
# differ there), and other shapes, with axes of size 1 among them.
MESHES = ["2,3", "4,1", "1,4", "2,2", "3,2", "2,4"]
_RUNS: dict = {}


def lowered(mesh: str, tmp: Path) -> dict:
    """Every case lowered and run by XLA on this mesh, in a process of its own."""
    if mesh not in _RUNS:
        out = tmp / f"cases-{mesh.replace(',', 'x')}.json"
        subprocess.run([sys.executable, str(CASES), str(out)], check=True, timeout=600,
                       env={**os.environ, "LEMMA_MESH": mesh})
        _RUNS[mesh] = json.loads(out.read_text())
    return _RUNS[mesh]


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    return lowered("2,3", tmp_path_factory.mktemp("sharding"))


NAMES = [
    "elementwise/jit_both_axes", "elementwise/shard_map_blocks", "exp_log/rows_over_six", "exp_log/constraint",
    "matmul/jit_rows_and_columns", "matmul/explicit_reshard", "matmul/explicit_out_sharding", "matmul/output_blocks",
    "matmul/contraction_psum", "matmul/contraction_reduce_scatter", "matmul/gathered_weights",
    "matmul/gathered_in_wrong_order", "matmul/fsdp_gather_both_axes", "matmul/missing_psum",
    "matmul/psum_over_wrong_axis", "layer/jit", "layer/hidden_over_model", "layer/relu_before_psum", "mlp/megatron",
    "mlp/megatron_reduce_scatter", "mlp/fsdp", "mlp/jit", "column_sums/data_parallel", "column_sums/both_axes",
    "column_sums/reduce_scatter_six", "softmax/rows", "softmax/jit", "softmax/vocab_parallel", "softmax/vocab_parallel_pmax",
    "softmax/vocab_parallel_local_sum", "silu/blocks", "cross_entropy/data_parallel", "cross_entropy/negated_per_row",
    "cross_entropy/mean_of_local_means_psummed", "sum_loss/data_parallel", "sum_loss/both_axes", "mean_loss/pmean",
    "mean_loss/psum_then_divide", "feature_mean/psum_over_model", "feature_mean/local_mean",
    "variance/psum_over_model", "embedding/ids_over_six", "embedding/table_columns", "attention/queries_over_data",
    "attention/keys_gathered", "attention/context_parallel", "elementwise/ppermute", "layer/some_axes_manual",
    "elementwise/axis_index_blocks", "elementwise/ppermute_there_and_back", "matmul/all_to_all",
    "scan_layer/shard_map_in_scan", "scan_layer/scan_in_shard_map", "matmul/all_gather_returned",
    "matmul/all_to_all_returned", "matmul/all_to_all_two_axes", "elementwise/all_to_all_same_dimension",
    "elementwise/axis_index_rows", "elementwise/ppermute_data_there_and_back", "elementwise/ppermute_data",
    "scan_layer/psum_in_shard_map_in_scan", "scan_layer/psum_in_scan_in_shard_map",
    "column_sums/ring_all_reduce"]

def spec_and_inputs(c):
    """The Lemma function traced at the case's inputs, its inputs by name, and the input
    each JAX argument is."""
    fn = SPECS[c["spec"]]
    arrays = [np.asarray(v, dtype=k) for v, k in zip(c["inputs"], c["kinds"])]
    traced = lm.compile(fn, loops=c["spec"] in LOOPS, model="test/model", effort="high")
    traced(*map(lm.tensor, arrays))
    spec = traced.last.ir
    params = [compiler._ident(p) for p in inspect.signature(fn).parameters]
    assert sorted(params) == sorted(i.name for i in spec.inputs)
    return spec, dict(zip(params, arrays)), params


def test_every_case_is_listed(cases):
    assert sorted(cases) == sorted(NAMES)
    assert {c["spec"] for c in cases.values()} == set(SPECS)


# The programs that compute other numbers than their Lemma function on the 2 x 3 mesh: the
# refused ones, and two whose result is declared the same on every device and is not.
WRONG = {"matmul/missing_psum", "matmul/psum_over_wrong_axis"}
# Not read whatever they compute (none at present).
UNSUPPORTED: set = set()
# Read correctly and right, not proved yet, on the meshes where the axis has several devices:
# - a scan inside a shard_map body carries each device's block, a recurrence over (step,
#   device, column), and Bend pairs a recurrence only with one of the spec's of the same shape
#   (step, column);
# - a psum written as a ring of ppermutes: each device's total is its value plus the values
#   from the devices before it, which is the sum over all devices only after a case split on
#   the device and the blocks merged into one sum.
FALSE_NEGATIVES = {
    "scan_layer/scan_in_shard_map": ("a recurrence over (step, device, column), the spec's over (step, column)", 1),
    "column_sums/ring_all_reduce": ("a sum over the devices in a rotated order on each device", 0),
}


def spec_and_inputs(c):
    """The Lemma function traced at the case's inputs, its inputs by name, and the input
    each JAX argument is."""
    fn = SPECS[c["spec"]]
    arrays = [np.asarray(v, dtype=k) for v, k in zip(c["inputs"], c["kinds"])]
    traced = lm.compile(fn, loops=c["spec"] in LOOPS, model="test/model", effort="high")
    traced(*map(lm.tensor, arrays))
    spec = traced.last.ir
    params = [compiler._ident(p) for p in inspect.signature(fn).parameters]
    assert sorted(params) == sorted(i.name for i in spec.inputs)
    return spec, dict(zip(params, arrays)), params


def test_every_case_is_listed(cases):
    assert sorted(cases) == sorted(NAMES)
    assert {c["spec"] for c in cases.values()} == set(SPECS)


# The programs that compute other numbers than their Lemma function on the 2 x 3 mesh: the
# refused ones, and two whose result is declared the same on every device and is not.
WRONG = {"matmul/missing_psum", "matmul/psum_over_wrong_axis"}
# Not read whatever they compute (none at present).
UNSUPPORTED: set = set()
# Read correctly and right, not proved yet, on a mesh where the axis splits the value: a scan
# inside a shard_map body carries each device's block, a recurrence over (step, device,
# column), and Bend pairs a recurrence only with one of the spec's of the same shape (step,
# column).
FALSE_NEGATIVES = {"scan_layer/scan_in_shard_map": "a recurrence over (step, device, column), the spec's over "
                                                   "(step, column)"}


@needs_bend
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("name", NAMES)
def test_proved_exactly_when_right(tmp_path_factory, mesh, name):
    """On each mesh: the reading gives what XLA computes on the devices; and the program is
    proved equal to its Lemma function exactly when XLA's numbers are Lemma's (the wrong ones
    are refused, by the reader or by Bend). On 2 x 3 the right and wrong ones are the ones
    the cases say."""
    c = lowered(mesh, tmp_path_factory.getbasetemp())[name]
    spec, inputs, params = spec_and_inputs(c)
    want = core.run(spec, inputs)[spec.outputs[0]]
    right = np.allclose(np.asarray(c["result"]), want, rtol=1e-4, atol=1e-5)
    assert right == (c["expect"] != "refused" and name not in WRONG) or mesh != "2,3"
    try:
        program = stablehlo.lift(c["text"], spec, params)
    except stablehlo.Reject:
        assert name in UNSUPPORTED or not right, "a right program is not read"
        return
    # on 2 x 3 they are refused; on a mesh where an axis has one device JAX may write them
    # without the shard_map, and what is read must then be right like the rest
    assert name not in UNSUPPORTED or mesh != "2,3", "read, where it should be refused"
    data = {p: np.asarray(v, dtype=k) for p, v, k in zip(params, c["inputs"], c["kinds"])}
    got = core.run(program, data)[program.outputs[0]]
    np.testing.assert_allclose(got, np.asarray(c["result"], np.float32), rtol=1e-5, atol=1e-5)
    if right and name in FALSE_NEGATIVES and int(mesh.split(",")[FALSE_NEGATIVES[name][1]]) > 1:
        with pytest.raises(verify.Rejected):
            xla._check_text(spec, c["text"], params, name)
        pytest.xfail(FALSE_NEGATIVES[name][0])
    if right:
        xla._check_text(spec, c["text"], params, name)
    else:
        with pytest.raises(verify.Rejected):
            xla._check_text(spec, c["text"], params, name)


def test_annotations_leave_the_math(cases):
    """With jit shardings, with_sharding_constraint and reshard, the module JAX hands XLA is
    the single-device program plus annotations: no collective, no per-device code."""
    for name in ("elementwise/jit_both_axes", "exp_log/constraint", "matmul/jit_rows_and_columns",
                 "matmul/explicit_reshard", "matmul/explicit_out_sharding", "mlp/jit", "softmax/jit"):
        text = cases[name]["text"]
        assert "sdy." in text
        assert "manual_computation" not in text and "all_reduce" not in text


def test_refusals_say_why(cases):
    """A result declared the same on every device that mentions the device: on the reference
    side it is refused when read; as a candidate it is one more output, which Bend refuses."""
    for name in ("matmul/missing_psum", "matmul/psum_over_wrong_axis"):
        with pytest.raises(stablehlo.Reject, match="mentions the device"):
            xla.read_reference(cases[name]["text"])
        c = cases[name]
        spec, _, params = spec_and_inputs(c)
        assert stablehlo.lift(c["text"], spec, params).outputs == ["ret", "ret__on_devices"]
        with pytest.raises(verify.Rejected, match="not proved equal"):
            xla._check_text(spec, c["text"], params, name)


def test_collective_outside_shard_map_is_refused():
    text = """
module @m attributes {mhlo.num_partitions = 2 : i32} {
  sdy.mesh @mesh = <["d"=2]>
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = "stablehlo.all_reduce"(%arg0) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh,
        axes = [#stablehlo.axis_ref<name = "d">]>, use_global_device_ids}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}"""
    with pytest.raises(stablehlo.Reject, match="outside a shard_map body"):
        xla.read_reference(text)


def test_unreduced_sharding_is_refused():
    text = """
module @m {
  sdy.mesh @mesh = <["d"=2]>
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = sdy.sharding_constraint %arg0 <@mesh, [{}], unreduced={"d"}> : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}"""
    with pytest.raises(stablehlo.Reject, match="unreduced"):
        xla.read_reference(text)


@needs_bend
def test_cli_proves_the_scripts_as_run(capsys, monkeypatch):
    """`lemma python one_device.py python megatron.py`: both scripts run unchanged, and the
    shard_map module JAX compiles for megatron.py is proved equal to one_device.py's."""
    from lemma import cli
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    here = Path(__file__).parent.parent / "examples" / "sharding"
    py = sys.executable
    assert cli.main([py, str(here / "one_device.py"), py, str(here / "megatron.py")]) == cli.PROVED
    assert "PROVED  candidate mlp" in capsys.readouterr().out


# -- the review's counterexamples (tests/sharding_regressions.py) ----------------------------

REGRESSIONS = Path(__file__).with_name("sharding_regressions.py")


@pytest.fixture(scope="module")
def regressions(tmp_path_factory):
    out = tmp_path_factory.mktemp("regressions") / "cases.json"
    subprocess.run([sys.executable, str(REGRESSIONS), str(out)], check=True, timeout=600)
    return json.loads(out.read_text())


@pytest.mark.parametrize("name", ["partial_manual_gather", "two_maps_in_a_loop"])
def test_review_readings_give_what_xla_gives(regressions, name):
    """A shard_map over some of the mesh's axes reads its input on the body's own
    coordinates; two shard_maps in a loop do not take each other's coordinates."""
    c = regressions[name]
    program, params = xla.read_reference(c["text"])
    got = core.run(program, dict(zip(params, [np.asarray(v, np.float32) for v in c["inputs"]])))[program.outputs[0]]
    np.testing.assert_allclose(got, np.asarray(c["result"], np.float32))


@needs_bend
@pytest.mark.parametrize("name", ["partial_manual_gather", "partial_manual_identity", "two_maps_in_a_loop"])
def test_review_claims(regressions, name):
    c = regressions[name]
    if "right" in c["references"]:
        xla.prove_texts(c["references"]["right"], c["text"])
    if "wrong" in c["references"]:
        with pytest.raises(verify.Rejected):
            xla.prove_texts(c["references"]["wrong"], c["text"])


def test_a_wrapped_loop_counter_is_refused(regressions):
    with pytest.raises(stablehlo.Reject, match="wraps around"):
        xla.read_reference(regressions["wrapped_counter"]["text"])


_PERMUTE = """
module @f attributes {mhlo.num_partitions = 2 : i32, mhlo.num_replicas = REPLICAS : i32} {
  sdy.mesh @m = <["d"=2]>
  func.func public @main(%arg0: tensor<2xf32>) -> tensor<2xf32> {
    %out = sdy.manual_computation(%arg0) in_shardings=[<@m, [{"d"}]>] out_shardings=[<@m, [{"d"}]>]
        manual_axes={"d"} (%z: tensor<1xf32>) {
      %w = "stablehlo.collective_permute"(%z) <{CHANNELsource_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}>
          : (tensor<1xf32>) -> tensor<1xf32>
      sdy.return %w : tensor<1xf32>
    } : (tensor<2xf32>) -> tensor<2xf32>
    return %out : tensor<2xf32>
  }
}"""


def test_collectives_across_replicas_are_refused():
    channel = "channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, "
    xla.read_reference(_PERMUTE.replace("REPLICAS", "1").replace("CHANNEL", channel))
    with pytest.raises(stablehlo.Reject, match="several replicas"):
        xla.read_reference(_PERMUTE.replace("REPLICAS", "2").replace("CHANNEL", channel))
    with pytest.raises(stablehlo.Reject, match="without a channel"):
        xla.read_reference(_PERMUTE.replace("REPLICAS", "1").replace("CHANNEL", ""))
    with pytest.raises(stablehlo.Reject, match="without a channel"):
        xla.read_reference(_PERMUTE.replace("REPLICAS", "1").replace("CHANNEL", channel.replace("handle = 1", "handle = 0")))


def test_an_unreduced_argument_is_refused():
    text = """
module @m {
  sdy.mesh @mesh = <["d"=2]>
  func.func public @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={"d"}>}) -> tensor<f32> {
    return %arg0 : tensor<f32>
  }
}"""
    with pytest.raises(stablehlo.Reject, match="unreduced"):
        xla.read_reference(text)


def test_a_recurrence_is_not_widened():
    from lemma.core import Def, IVar, Input, Prev, Program, Read, Scan, add, Const
    x = Input("x", (1,))
    spec = Program([x], [Def("out", ("v0",), (1,), Scan(Read("x", (IVar("v0"),)), add(Prev(()), Const(1.0))))],
                   ["out"])
    cand = Program([x], [Def("out", ("v0",), (1,), Read("x", (IVar("v0"),))),
                         Def("out__on_devices", ("r1", "v0"), (2, 1), Read("x", (IVar("v0"),)))],
                   ["out", "out__on_devices"])
    with pytest.raises(stablehlo.Reject, match="recurrence"):
        stablehlo.widen(spec, cand)
