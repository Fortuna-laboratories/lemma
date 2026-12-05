"""Multi-device JAX: sharding annotations and shard_map, read from the StableHLO XLA compiles.

The cases (tests/sharding_cases.py) are lowered and run in a process of their own, on six
virtual CPU devices (a 2 x 3 mesh), since the device count is fixed when JAX starts. Here
each one is read, the reading is run by the reference interpreter and must give what XLA
gave on the six devices, and then it is proved equal to its single-device reference in Bend,
or refused.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from lemma import core, stablehlo, verify, xla  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")
CASES = Path(__file__).with_name("sharding_cases.py")


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    out = tmp_path_factory.mktemp("sharding") / "cases.json"
    subprocess.run([sys.executable, str(CASES), str(out)], check=True, timeout=600)
    return json.loads(out.read_text())


NAMES = ["jit_shardings", "with_sharding_constraint", "explicit_reshard", "megatron_mlp", "psum_contraction",
         "all_gather_weights", "fsdp_two_axes", "reduce_scatter_two_axes", "reduce_scatter_axes_swapped", "pmax",
         "data_parallel_sum", "loss_over_both_axes", "data_parallel_mean", "psum_where_pmean", "embedding_rows", "psum_of_device_windows", "two_results", "missing_psum", "psum_wrong_axis", "ppermute", "some_axes_manual", "loop_in_body",
         "shard_map_in_loop"]


def test_every_case_is_listed(cases):
    assert sorted(cases) == sorted(NAMES)


@pytest.mark.parametrize("name", [n for n in NAMES if n not in ("reduce_scatter_axes_swapped", "psum_where_pmean",
                                                                 "missing_psum", "psum_wrong_axis", "ppermute",
                                                                 "loop_in_body", "shard_map_in_loop")])
def test_cases_compute_their_reference(cases, name):
    """The cases themselves: on six devices XLA gives what the reference gives on one (the
    wrong ones excepted, which give other numbers)."""
    c = cases[name]
    for got, want in zip(c["result"], c["ref_result"], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", ["reduce_scatter_axes_swapped", "psum_where_pmean", "missing_psum",
                                  "psum_wrong_axis"])
def test_wrong_cases_are_wrong(cases, name):
    c = cases[name]
    assert not np.allclose(c["result"][0], c["ref_result"][0], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", NAMES)
def test_reading_gives_what_xla_gives(cases, name):
    c = cases[name]
    if c["expect"] == "unread":
        with pytest.raises(stablehlo.Reject):
            xla.read_reference(c["text"], c["bounds"])
        return
    program, params = xla.read_reference(c["text"], c["bounds"])
    inputs = {p: np.asarray(v, dtype=k) for p, v, k in zip(params, c["inputs"], c["kinds"])}
    got = core.run(program, inputs)
    for name, want in zip(program.outputs, c["result"], strict=True):
        np.testing.assert_allclose(got[name], np.asarray(want, np.float32), rtol=1e-5, atol=1e-5)


# Read correctly (the reading gives XLA's numbers) and true, but not proved yet. Bend has no
# law that splits a maximum into maxima of blocks; it joins an index back from its digits one
# base at a time, where a reduce_scatter over two axes writes three digits at once
# (v // 6 * 6 + v // 2 % 3 * 2 + v % 2); a sum over (data, model, row, column) is the sum over
# (row, column) only after the model and row sums are exchanged; and its constants are
# opaque, so a mean of means (0.5 * sum(0.5 * ...)) is not the mean (0.25 * sum(...)).
FALSE_NEGATIVES = {"pmax": "a maximum split over devices", "reduce_scatter_two_axes": "an index in three digits",
                   "loss_over_both_axes": "sums over devices between local sums",
                   "data_parallel_mean": "0.5 * 0.5 is not 0.25 to Bend"}


@needs_bend
@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(reason=FALSE_NEGATIVES[n], strict=True))
                                  if n in FALSE_NEGATIVES else n for n in NAMES])
def test_proved_equal_to_one_device(cases, name):
    c = cases[name]
    if c["expect"] == "proved":
        xla.prove_texts(c["ref_text"], c["text"], c["bounds"])
    else:
        with pytest.raises(verify.Rejected):
            xla.prove_texts(c["ref_text"], c["text"], c["bounds"])


def test_annotations_leave_the_math(cases):
    """With jit shardings, with_sharding_constraint and reshard, the module JAX hands XLA is
    the single-device program plus annotations: no collective, no per-device code."""
    for name in ("jit_shardings", "with_sharding_constraint", "explicit_reshard"):
        text = cases[name]["text"]
        assert "sdy." in text
        assert "manual_computation" not in text and "all_reduce" not in text


def test_refusals_say_why(cases):
    with pytest.raises(stablehlo.Reject, match="same on every device along mesh axis 'model'"):
        xla.read_reference(cases["missing_psum"]["text"])
    with pytest.raises(stablehlo.Reject, match="along mesh axis 'model'"):
        xla.read_reference(cases["psum_wrong_axis"]["text"])
    with pytest.raises(stablehlo.Reject, match="collective_permute is not read"):
        xla.read_reference(cases["ppermute"]["text"])
    with pytest.raises(stablehlo.Reject, match="some of the mesh's axes"):
        xla.read_reference(cases["some_axes_manual"]["text"])
    with pytest.raises(stablehlo.Reject, match="a loop inside a shard_map body"):
        xla.read_reference(cases["loop_in_body"]["text"])
    with pytest.raises(stablehlo.Reject, match="a shard_map inside a loop"):
        xla.read_reference(cases["shard_map_in_loop"]["text"])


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
