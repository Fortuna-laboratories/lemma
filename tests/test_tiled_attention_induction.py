"""Attention over tiles of keys, a `lax.fori_loop` as FlashAttention runs it, proved against
plain attention by induction on the tile (examples/jax_tiled_attention.py).

The loop carries a running maximum m, sum l and output o. The reader reads them as three
recurrences, l and o reading m (`stablehlo._Reader.loop`). The proof writer finds closed
forms in which each step adds a whole tile (`recur.closed`). Then Bend proves once, by
induction, that each recurrence equals its closed form at every row. The loop's bound is a
constant, so each (keys, block) is its own claim, but the number of tiles does not change
the shape of the proof: the same laws at 4 tiles and at 64, and about the same time.
"""
import time

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

from lemma import core, stablehlo, verify, xla  # noqa: E402
from lemma.core import IConst, IVar, Read  # noqa: E402
from examples import jax_tiled_attention as tiles  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


def prove(keys, block, wrong=None):
    return xla.prove_pair(tiles.plain, tiles.tiled(keys, block, wrong), tiles.inputs(keys))


def run(program, keys, seed=0):
    rng = np.random.default_rng(seed)
    data = {"s": rng.normal(size=(tiles.ROWS, keys)).astype(np.float32),
            "v": rng.normal(size=(keys, tiles.WIDTH)).astype(np.float32)}
    return np.asarray(core.run(program, data)["out"]), data


@needs_bend
@pytest.mark.parametrize("keys,block", [(8, 8), (16, 8), (32, 8), (64, 8), (128, 16), (512, 8), (1024, 16)])
def test_tiled_attention_is_proved_by_induction(keys, block):
    pair = prove(keys, block)
    assert pair.result.ok and pair.result.claim, pair.result.reason
    if keys > block:
        # m, l and o are recurrences in the claim: proved for every row, not tile by tile
        assert pair.result.claim.count("K.Rec{") == 3
        # and nothing in the proof joins the tiles one at a time (the certificate is the
        # proof text: it proves the recurrences' closed forms)
        assert "L.recC_" in pair.result.certificate
        assert "sum_append" not in pair.result.certificate


@needs_bend
def test_the_proof_does_not_grow_with_the_tiles():
    """4 tiles and 64 tiles: the same laws, and a certificate of about the same size."""
    small, large = prove(32, 8), prove(1024, 16)
    assert small.result.ok and large.result.ok
    assert len(large.result.laws) == len(small.result.laws)
    assert len(large.result.certificate) < 1.5 * len(small.result.certificate)


@needs_bend
@pytest.mark.parametrize("wrong", tiles.WRONG)
def test_a_wrong_tiled_attention_is_refused(wrong):
    keys, block = 32, 8
    f = tiles.tiled(keys, block, wrong)
    rng = np.random.default_rng(1)
    s = jnp.asarray(rng.normal(size=(tiles.ROWS, keys)), jnp.float32)
    v = jnp.asarray(rng.normal(size=(keys, tiles.WIDTH)), jnp.float32)
    assert float(jnp.abs(f(s, v) - tiles.plain(s, v)).max()) > 1e-3
    # refused by the proof, not by the reader: the loop is read, and the claim is false
    with pytest.raises(verify.Rejected, match="not proved equal"):
        prove(keys, block, wrong)


def test_the_tiled_loop_is_read_as_the_function_it_runs():
    keys, block = 64, 8
    f = tiles.tiled(keys, block)
    given = core.Program(xla.interface(tiles.inputs(keys)), [], [])
    lowered, params = xla.lower(f, given)
    out = core.Def("out", ("v0", "v1"), (tiles.ROWS, tiles.WIDTH), core.Const(0.0))
    program = stablehlo.lift(lowered.as_text(), core.Program(given.inputs, [out], ["out"]), params)
    assert sum(isinstance(d.body, core.Scan) for d in program.defs) == 3
    got, data = run(program, keys)
    want = np.asarray(f(jnp.asarray(data["s"]), jnp.asarray(data["v"])))
    assert np.abs(got - want).max() < 1e-5


# -- the reader: a value a loop carries may read another, one way ---------------------------


def read(f, inputs):
    given = core.Program(xla.interface(inputs), [], [])
    lowered, params = xla.lower(f, given)
    results = jax.tree_util.tree_leaves(lowered.out_info)
    outs = [core.Def(f"out{k}", tuple(f"v{j}" for j in range(len(r.shape))), tuple(r.shape), core.Const(0.0))
            for k, r in enumerate(results)]
    return stablehlo.lift(lowered.as_text(), core.Program(given.inputs, outs, [d.name for d in outs]), params)


def test_a_carried_value_that_reads_another_one_way_is_read():
    """b reads a; a is listed after b in what the loop carries, so the reader orders them."""
    def f(x):
        def body(t, c):
            b, a = c
            a2 = a * 0.5 + x[t]
            return b + a2 * 2.0, a2
        return lax.fori_loop(0, 5, body, (jnp.zeros(()), jnp.ones(())))[0]

    program = read(f, {"x": ((5,), "real")})
    scans = [d for d in program.defs if isinstance(d.body, core.Scan)]
    assert len(scans) == 2
    x = np.arange(5, dtype=np.float32) / 3
    got = float(np.asarray(core.run(program, {"x": x})["out0"]))
    assert abs(got - float(f(jnp.asarray(x)))) < 1e-5


def test_two_carried_values_that_read_each_other_are_refused():
    def f(x):
        def body(t, c):
            a, b = c
            return a + b * x[t], b + a
        return lax.fori_loop(0, 4, body, (jnp.ones(()), jnp.ones(())))[0]

    with pytest.raises(stablehlo.Reject, match="depend on each other"):
        read(f, {"x": ((4,), "real")})


def test_a_carried_value_read_at_another_iteration_is_refused():
    """The reader reads the body once, for iteration v0: a read of another carried value
    anywhere but its row v0 is refused (a JAX loop cannot write one; the check stands guard)."""
    other = Read("s2", (IConst(0),))
    with pytest.raises(stablehlo.Reject, match="another iteration"):
        stablehlo._previous(other, "s1", {0: "s1", 1: "s2"}, set(), {"s2"})
    assert stablehlo._previous(Read("s2", (IVar("v0"),)), "s1", {0: "s1", 1: "s2"}, set(), {"s2"}) \
        == Read("s2", (IVar("v0"),))
