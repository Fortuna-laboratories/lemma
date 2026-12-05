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
from sharding_specs import SPECS  # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")
CASES = Path(__file__).with_name("sharding_cases.py")


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    out = tmp_path_factory.mktemp("sharding") / "cases.json"
    subprocess.run([sys.executable, str(CASES), str(out)], check=True, timeout=600)
    return json.loads(out.read_text())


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
    "layer/loop_in_body", "layer/shard_map_in_loop"]

# True, and read correctly (the reading gives XLA's numbers and Lemma's), but not proved yet:
# gaps in the proof search. Each cause was checked on a small program: the first three are
# refused on one device as well; the others come from splitting the work over devices.
SOFTMAX = "a softmax that does not subtract the maximum, against Lemma's, which does (refused on one device too)"
FALSE_NEGATIVES = {
    "softmax/vocab_parallel": SOFTMAX,
    "attention/context_parallel": SOFTMAX,
    "cross_entropy/negated_per_row": "-(a) summed against -(sum of a) (refused on one device too)",
    "softmax/vocab_parallel_pmax": "a maximum split into maxima over devices (pmax)",
    "column_sums/reduce_scatter_six": "an index in three digits, v // 6 * 6 + v // 2 % 3 * 2 + v % 2, joined back to v",
    "sum_loss/both_axes": "sums over (data, model, row, column) that must be exchanged to give (row, column)",
    "mean_loss/pmean": "a mean of means: 0.5 * sum(0.5 * ...) is not 0.25 * sum(...), Bend's constants are opaque",
    "feature_mean/local_mean": "a mean of means: (1/3) * sum(0.5 * ...) is not (1/6) * sum(...)",
}


def spec_and_inputs(c):
    """The Lemma function traced at the case's inputs, its inputs by name, and the input
    each JAX argument is."""
    fn = SPECS[c["spec"]]
    arrays = [np.asarray(v, dtype=k) for v, k in zip(c["inputs"], c["kinds"])]
    traced = lm.compile(fn, loops=False, model="test/model", effort="high")
    traced(*map(lm.tensor, arrays))
    spec = traced.last.ir
    params = [compiler._ident(p) for p in inspect.signature(fn).parameters]
    assert sorted(params) == sorted(i.name for i in spec.inputs)
    return spec, dict(zip(params, arrays)), params


def test_every_case_is_listed(cases):
    assert sorted(cases) == sorted(NAMES)
    assert {c["spec"] for c in cases.values()} == set(SPECS)


@pytest.mark.parametrize("name", NAMES)
def test_reading_gives_what_xla_gives(cases, name):
    c = cases[name]
    if c["expect"] == "unread":
        with pytest.raises(stablehlo.Reject):
            xla.read_reference(c["text"], c["bounds"])
        return
    program, params = xla.read_reference(c["text"], c["bounds"])
    inputs = {p: np.asarray(v, dtype=k) for p, v, k in zip(params, c["inputs"], c["kinds"])}
    got = core.run(program, inputs)[program.outputs[0]]
    np.testing.assert_allclose(got, np.asarray(c["result"], np.float32), rtol=1e-5, atol=1e-5)


# The programs that compute other numbers than their Lemma function: the refused ones, and
# three the reader does not read.
WRONG = {"matmul/missing_psum", "matmul/psum_over_wrong_axis", "elementwise/ppermute"}


@pytest.mark.parametrize("name", NAMES)
def test_lemma_is_the_ground_truth(cases, name):
    """On six devices XLA gives what the Lemma function gives, for the programs that are
    right, and other numbers for the wrong ones."""
    c = cases[name]
    spec, inputs, _ = spec_and_inputs(c)
    want = core.run(spec, inputs)[spec.outputs[0]]
    right = np.allclose(np.asarray(c["result"]), want, rtol=1e-4, atol=1e-5)
    assert right == (c["expect"] != "refused" and name not in WRONG)


@needs_bend
@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(reason=FALSE_NEGATIVES[n], strict=True))
                                  if n in FALSE_NEGATIVES else n for n in NAMES])
def test_proved_against_lemma(cases, name):
    c = cases[name]
    spec, _, params = spec_and_inputs(c)
    if c["expect"] == "proved":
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
    with pytest.raises(stablehlo.Reject, match="same on every device along mesh axis 'model'"):
        xla.read_reference(cases["matmul/missing_psum"]["text"])
    with pytest.raises(stablehlo.Reject, match="along mesh axis 'model'"):
        xla.read_reference(cases["matmul/psum_over_wrong_axis"]["text"])
    with pytest.raises(stablehlo.Reject, match="collective_permute is not read"):
        xla.read_reference(cases["elementwise/ppermute"]["text"])
    with pytest.raises(stablehlo.Reject, match="some of the mesh's axes"):
        xla.read_reference(cases["layer/some_axes_manual"]["text"])
    with pytest.raises(stablehlo.Reject, match="a loop inside a shard_map body"):
        xla.read_reference(cases["layer/loop_in_body"]["text"])
    with pytest.raises(stablehlo.Reject, match="a shard_map inside a loop"):
        xla.read_reference(cases["layer/shard_map_in_loop"]["text"])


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
