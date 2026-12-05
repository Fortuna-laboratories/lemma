"""JAX programs sharded over a 2 x 3 mesh of virtual CPU devices, for test_sharding.py.

Run as a script, in a process of its own (XLA_FLAGS must be set before JAX starts):

    python tests/sharding_cases.py OUT.json

For each case it writes the StableHLO JAX hands XLA for the sharded program and for its
single-device reference, the inputs, and what XLA computes on the six devices.

Sizes all differ (batch 4, features 6, hidden 12) so that a device number read as an offset,
or two mesh axes read in the wrong order, gives other numbers.
"""
import json
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=6"
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax, shard_map  # noqa: E402
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P  # noqa: E402

B, D, H, V = 4, 6, 12, 10
MESH = jax.make_mesh((2, 3), ("data", "model"), axis_types=(AxisType.Auto,) * 2)
EXPLICIT = jax.make_mesh((2, 3), ("data", "model"), axis_types=(AxisType.Explicit,) * 2)
rng = np.random.default_rng(0)
x = rng.standard_normal((B, D)).astype(np.float32)
w = rng.standard_normal((D, H)).astype(np.float32)
w2 = rng.standard_normal((H, D)).astype(np.float32)
table = rng.standard_normal((V, D)).astype(np.float32)
ids = np.array([0, 9, 3, 9, 1, 7], np.int32)
SIX = np.concatenate([x, x[:2] * 0.5], 0)          # 6 rows, one for each device


def layer(x, w):
    return jnp.maximum(x @ w, 0.0)


def mlp(x, w, w2):
    return layer(x, w) @ w2


def smap(f, in_specs, out_specs, check=True):
    return shard_map(f, mesh=MESH, in_specs=in_specs, out_specs=out_specs, check_vma=check)


CASES = {}


def case(name, ref, fn, args, expect="proved", explicit=False, bounds=None):
    """`bounds`: the bound of each int32 argument, by position (`arg1`)."""
    CASES[name] = dict(ref=ref, fn=fn, args=args, expect=expect, explicit=explicit, bounds=bounds or {})


# -- sharding annotations: the math is the single-device math --------------------------------

case("jit_shardings", layer, jax.jit(layer, in_shardings=(NamedSharding(MESH, P("data", None)),
                                                            NamedSharding(MESH, P(None, "model")))), (x, w))


def constrained(x, w):
    y = lax.with_sharding_constraint(x @ w, NamedSharding(MESH, P("data", "model")))
    return jnp.maximum(y, 0.0)


case("with_sharding_constraint", layer, constrained, (x, w))


def resharded(x, w):
    return jax.sharding.reshard(layer(x, w), P(None, "model"))


case("explicit_reshard", layer, resharded, (x, w), explicit=True)

# -- shard_map: per-device code and collectives ---------------------------------------------


def megatron(x, w, w2):
    """Tensor parallel MLP: the hidden layer split over 'model' (columns of w, rows of w2),
    one psum; the batch over 'data'."""
    return lax.psum(layer(x, w) @ w2, "model")


case("megatron_mlp", mlp, smap(megatron, (P("data", None), P(None, "model"), P("model", None)), P("data", None)),
     (x, w, w2))


def contraction(x, w):
    return jnp.maximum(lax.psum(x @ w, "model"), 0.0)


case("psum_contraction", layer, smap(contraction, (P("data", "model"), P("model", None)), P("data", None)), (x, w))


def gathered(x, w):
    return layer(x, lax.all_gather(w, "model", axis=1, tiled=True))


case("all_gather_weights", layer, smap(gathered, (P("data", None), P(None, "model")), P("data", None), check=False),
     (x, w))


def fsdp(x, w):
    """The batch over both axes; the weights' rows over both axes, gathered before use."""
    return layer(x, lax.all_gather(w, ("data", "model"), axis=0, tiled=True))


def fsdp_ref(x, w):
    return layer(x, w)


case("fsdp_two_axes", fsdp_ref, smap(fsdp, (P(("data", "model"),), P(("data", "model"), None)),
                                     P(("data", "model"), None), check=False),
     (SIX, w))


def column_sums(x, w):
    return layer(x, w).sum(0)


def scattered(x, w):
    """One row on each device; the sum over all devices is cut into 6 blocks, one each,
    numbered data-major."""
    return lax.psum_scatter(layer(x, w).sum(0), ("data", "model"), scatter_dimension=0, tiled=True)


case("reduce_scatter_two_axes", column_sums, smap(scattered, (P(("data", "model"), None), P()),
                                                  P(("data", "model"))), (SIX, w))
case("reduce_scatter_axes_swapped", column_sums, smap(scattered, (P(("data", "model"), None), P()),
                                                      P(("model", "data"))), (SIX, w), expect="refused")


def column_max(x):
    return x.max(0)


def pmax(x):
    return lax.pmax(x.max(0), "data")


case("pmax", column_max, smap(pmax, (P("data", "model"),), P("model")), (x,))


def mean_loss(x, w):
    return jnp.mean((layer(x, w) ** 2).sum(1), keepdims=True)


def pmean_loss(x, w):
    """Data parallel loss: each device sums its block of the hidden layer, a psum over
    'model' finishes the sum, the mean is over the local batch, then pmean over 'data'."""
    local = lax.psum((layer(x, w) ** 2).sum(1), "model")
    return lax.pmean(jnp.mean(local, keepdims=True), "data")


def sum_loss(x, w):
    return (layer(x, w) ** 2).sum(keepdims=True)


def psum_loss(x, w):
    return lax.psum((layer(x, w) ** 2).sum(keepdims=True), "data")


case("data_parallel_sum", sum_loss, smap(psum_loss, (P("data", None), P()), P()), (x, w))


def psum_loss_two_axes(x, w):
    return lax.psum((layer(x, w) ** 2).sum(keepdims=True), ("data", "model"))


case("loss_over_both_axes", sum_loss, smap(psum_loss_two_axes, (P("data", None), P(None, "model")), P()), (x, w))
case("data_parallel_mean", mean_loss, smap(pmean_loss, (P("data", None), P(None, "model")), P()), (x, w))


def psum_not_pmean(x, w):
    local = lax.psum((layer(x, w) ** 2).sum(1), "model")
    return lax.psum(jnp.mean(local, keepdims=True), "data")


case("psum_where_pmean", mean_loss, smap(psum_not_pmean, (P("data", None), P(None, "model")), P()), (x, w),
     expect="refused")


def embed(table, ids):
    return table[ids]


def embed_sharded(table, ids):
    return table[ids]


case("embedding_rows", embed, smap(embed_sharded, (P(), P(("data", "model"))), P(("data", "model"), None)),
     (table, ids), bounds={"arg1": V})


def window(x, starts):
    """A window of x at a start each device reads from its block of an index input, summed
    over the devices: the start differs from device to device."""
    return x[jnp.arange(6)[:, None], starts[:, None] + jnp.arange(3)].sum(0)


def window_sharded(x, starts):
    piece = lax.dynamic_slice_in_dim(x[0], starts[0], 3)
    return lax.psum(piece, ("data", "model"))


case("psum_of_device_windows", window, smap(window_sharded, (P(("data", "model"), None), P(("data", "model"))), P()),
     (SIX, np.array([0, 3, 1, 2, 3, 0], np.int32)), bounds={"arg1": 4})


def product_and_layer(x, w):
    return x @ w, layer(x, w)


def two_results(x, w):
    """Two results of one shard_map, both after the same psum."""
    y = lax.psum(x @ w, "model")
    return y, jnp.maximum(y, 0.0)


case("two_results", product_and_layer, smap(two_results, (P("data", "model"), P("model", None)),
                                            (P("data", None), P("data", None))), (x, w))


def partial(x, w):
    return layer(x, w)


case("some_axes_manual", layer, shard_map(partial, mesh=MESH, in_specs=(P("data", None), P()), out_specs=P("data", None),
                                          axis_names={"data"}), (x, w), expect="unread")


def looped(x, w):
    return lax.fori_loop(0, 2, lambda i, y: y + layer(x, w), jnp.zeros((B // 2, H), jnp.float32))


case("loop_in_body", lambda x, w: 2 * layer(x, w), smap(looped, (P("data", None), P()), P("data", None), check=False), (x, w),
     expect="unread")


def loop_around(x, w):
    step = smap(lambda x, w: layer(x, w), (P("data", None), P()), P("data", None))
    return lax.fori_loop(0, 2, lambda i, y: y + step(x, w), jnp.zeros((B, H), jnp.float32))


case("shard_map_in_loop", lambda x, w: 2 * layer(x, w), loop_around, (x, w), expect="unread")


def forgot_psum(x, w):
    return jnp.maximum(x @ w, 0.0)


case("missing_psum", layer, smap(forgot_psum, (P("data", "model"), P("model", None)), P("data", None), check=False),
     (x, w), expect="unread")


def psum_wrong_axis(x, w):
    return jnp.maximum(lax.psum(x @ w, "data"), 0.0)


case("psum_wrong_axis", layer, smap(psum_wrong_axis, (P("data", "model"), P("model", None)), P("data", None),
                                    check=False), (x, w), expect="unread")


def rotated(x):
    return lax.ppermute(x, "model", [(j, (j + 1) % 3) for j in range(3)])


case("ppermute", lambda x: x, smap(rotated, (P(None, "model"),), P(None, "model")), (x,), expect="unread")


def main(path):
    out = {}
    for name, c in CASES.items():
        with jax.default_matmul_precision("highest"):
            ref = jax.jit(c["ref"])
            ref_text = ref.lower(*c["args"]).as_text()
            fn = c["fn"] if hasattr(c["fn"], "lower") else jax.jit(c["fn"])
            if c["explicit"]:
                with jax.set_mesh(EXPLICIT):
                    args = [jax.device_put(a, NamedSharding(EXPLICIT, P())) for a in c["args"]]
                    text, result = fn.lower(*args).as_text(), fn(*args)
            else:
                text, result = fn.lower(*c["args"]).as_text(), fn(*c["args"])
        out[name] = dict(text=text, ref_text=ref_text, expect=c["expect"], bounds=c["bounds"],
                         inputs=[np.asarray(a).tolist() for a in c["args"]],
                         kinds=[str(np.asarray(a).dtype) for a in c["args"]],
                         result=[np.asarray(r).tolist() for r in jax.tree_util.tree_leaves(result)],
                         ref_result=[np.asarray(r).tolist() for r in jax.tree_util.tree_leaves(ref(*c["args"]))])
    with open(path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1])
