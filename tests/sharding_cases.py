"""JAX programs sharded over a 2 x 3 mesh of virtual CPU devices, for test_sharding.py.

Run as a script, in a process of its own (XLA_FLAGS must be set before JAX starts):

    python tests/sharding_cases.py OUT.json

Each case names the Lemma function in sharding_specs.py that is its ground truth (it takes
the same arguments in the same order). For each case this writes the StableHLO JAX hands XLA,
the inputs, and what XLA computes on the six devices; it does not import Lemma.

The mesh is 2 x 3 (data, model), or what LEMMA_MESH says ("4,1", "2,4", ...). The sizes
follow from it, and differ from each other at 2 x 3 (batch 4, features 6, hidden 12,
vocabulary 10) so that a device number read as an offset, or two mesh axes read in the wrong
order, gives other numbers.
"""
import json
import os
import sys

A, M = (int(v) for v in os.environ.get("LEMMA_MESH", "2,3").split(","))
N = A * M                                           # devices
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={N}"
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax, shard_map  # noqa: E402
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P  # noqa: E402

B, D, H, V = 2 * A, N, 2 * N, 10
MESH = jax.make_mesh((A, M), ("data", "model"), axis_types=(AxisType.Auto,) * 2)
EXPLICIT = jax.make_mesh((A, M), ("data", "model"), axis_types=(AxisType.Explicit,) * 2)
rng = np.random.default_rng(0)


def real(*shape):
    return rng.standard_normal(shape).astype(np.float32)


x, y = real(B, D), real(B, D)
w, w2 = real(D, H), real(H, D)
SIX = real(N, D)                                    # one row for each device
table = real(V, D)
ids = np.array(([0, 9, 3, 9, 1, 7] * N)[:N], np.int32)
labels = np.array(([0, H - 1, 5 % H, 7 % H] * B)[:B], np.int32)
q, kt, v = real(2 * A, 2), real(2, 2 * M), real(2 * M, 3)

CASES = {}


def case(name, spec, fn, args, expect="proved", explicit=False, bounds=None):
    """`spec`: the Lemma function in sharding_specs.py. `expect`: proved, refused (read, and
    not equal to the spec), or unread. `bounds`: the bound of each int32 argument, by position."""
    CASES[name] = dict(spec=spec, fn=fn, args=args, expect=expect, explicit=explicit, bounds=bounds or {})


def smap(f, in_specs, out_specs, check=True):
    return shard_map(f, mesh=MESH, in_specs=in_specs, out_specs=out_specs, check_vma=check)


def jit(f, *in_specs):
    return jax.jit(f, in_shardings=tuple(NamedSharding(MESH, s) for s in in_specs))


def relu(a):
    return jnp.maximum(a, 0.0)


def layer(x, w):
    return relu(x @ w)


ROWS, COLS, BOTH, ALL = P("data", None), P(None, "model"), P("data", "model"), P(("data", "model"))

# -- elementwise ------------------------------------------------------------------------------

case("elementwise/jit_both_axes", "elementwise", jit(lambda x, y: x * y + x, BOTH, BOTH), (x, y))
case("elementwise/shard_map_blocks", "elementwise", smap(lambda x, y: x * y + x, (BOTH, BOTH), BOTH), (x, y))
case("exp_log/rows_over_six", "exp_log", smap(lambda x: jnp.log(jnp.exp(x) + 1.0), (P(("data", "model"), None),),
                                              P(("data", "model"), None)), (SIX,))
case("exp_log/constraint", "exp_log",
     lambda x: jnp.log(lax.with_sharding_constraint(jnp.exp(x), NamedSharding(MESH, BOTH)) + 1.0), (x,))

# -- matrix products --------------------------------------------------------------------------

case("matmul/jit_rows_and_columns", "matmul", jit(lambda x, w: x @ w, ROWS, COLS), (x, w))
case("matmul/explicit_reshard", "matmul", lambda x, w: jax.sharding.reshard(x @ w, BOTH), (x, w), explicit=True)
case("matmul/explicit_out_sharding", "matmul", lambda x, w: jnp.dot(x, w, out_sharding=P(None, "model")), (x, w),
     explicit=True)
case("matmul/output_blocks", "matmul", smap(lambda x, w: x @ w, (ROWS, COLS), BOTH), (x, w))
case("matmul/contraction_psum", "matmul", smap(lambda x, w: lax.psum(x @ w, "model"), (BOTH, P("model", None)), ROWS),
     (x, w))
case("matmul/contraction_reduce_scatter", "matmul",
     smap(lambda x, w: lax.psum_scatter(x @ w, "model", scatter_dimension=1, tiled=True), (BOTH, P("model", None)),
          BOTH), (x, w))
case("matmul/gathered_weights", "matmul",
     smap(lambda x, w: x @ lax.all_gather(w, "model", axis=1, tiled=True), (ROWS, COLS), ROWS, check=False), (x, w))
case("matmul/gathered_in_wrong_order", "matmul",
     smap(lambda x, w: x @ lax.all_gather(w, "model", axis=0).transpose(1, 2, 0).reshape(D, H),
          (ROWS, COLS), ROWS, check=False), (x, w), expect="refused")
case("matmul/fsdp_gather_both_axes", "matmul",
     smap(lambda x, w: x @ lax.all_gather(w, ("data", "model"), axis=0, tiled=True), (P(("data", "model")), ALL),
          P(("data", "model")), check=False), (SIX, w))
case("matmul/missing_psum", "matmul", smap(lambda x, w: x @ w, (BOTH, P("model", None)), ROWS, check=False), (x, w),
     expect="unread")
case("matmul/psum_over_wrong_axis", "matmul",
     smap(lambda x, w: lax.psum(x @ w, "data"), (BOTH, P("model", None)), ROWS, check=False), (x, w), expect="unread")

# -- layers -----------------------------------------------------------------------------------

case("layer/jit", "layer", jit(layer, ROWS, COLS), (x, w))
case("layer/hidden_over_model", "layer", smap(layer, (ROWS, COLS), BOTH), (x, w))
case("layer/relu_before_psum", "layer",
     smap(lambda x, w: lax.psum(relu(x @ w), "model"), (BOTH, P("model", None)), ROWS), (x, w), expect="refused")


def megatron(x, w, w2):
    return lax.psum(layer(x, w) @ w2, "model")


case("mlp/megatron", "mlp", smap(megatron, (ROWS, COLS, P("model", None)), ROWS), (x, w, w2))
case("mlp/megatron_reduce_scatter", "mlp",
     smap(lambda x, w, w2: lax.psum_scatter(layer(x, w) @ w2, "model", scatter_dimension=1, tiled=True),
          (ROWS, COLS, P("model", None)), BOTH), (x, w, w2))
case("mlp/fsdp", "mlp",
     smap(lambda x, w, w2: layer(x, lax.all_gather(w, "data", axis=0, tiled=True))
          @ lax.all_gather(w2, "data", axis=0, tiled=True), (ROWS, P("data", None), P("data", None)), ROWS,
          check=False), (x, w, w2))
case("mlp/jit", "mlp", jit(lambda x, w, w2: layer(x, w) @ w2, ROWS, COLS, P("model", None)), (x, w, w2))
case("column_sums/data_parallel", "column_sums",
     smap(lambda x, w: lax.psum(layer(x, w).sum(0), "data"), (ROWS, P()), P()), (x, w))
case("column_sums/both_axes", "column_sums",
     smap(lambda x, w: lax.psum(layer(x, w).sum(0), "data"), (ROWS, COLS), P("model")), (x, w))
case("column_sums/reduce_scatter_six", "column_sums",
     smap(lambda x, w: lax.psum_scatter(layer(x, w).sum(0), ("data", "model"), scatter_dimension=0, tiled=True),
          (P(("data", "model"), None), P()), ALL), (SIX, w))

# -- softmax, silu ----------------------------------------------------------------------------

case("softmax/rows", "softmax", smap(lambda x, w: jax.nn.softmax(x @ w), (ROWS, P()), ROWS), (x, w))
case("softmax/jit", "softmax", jit(lambda x, w: jax.nn.softmax(x @ w), ROWS, COLS), (x, w))


def vocab_parallel_softmax(x, w):
    """The columns over 'model': each device exponentiates its block, a psum gives the
    denominator (no maximum is subtracted: the same reals)."""
    e = jnp.exp(x @ w)
    return e / lax.psum(e.sum(-1, keepdims=True), "model")


case("softmax/vocab_parallel", "softmax", smap(vocab_parallel_softmax, (ROWS, COLS), BOTH), (x, w))


def vocab_parallel_softmax_pmax(x, w):
    """The same, with the row maximum subtracted first (a pmax), as jax.nn.softmax does."""
    s = x @ w
    e = jnp.exp(s - lax.pmax(s.max(-1, keepdims=True), "model"))
    return e / lax.psum(e.sum(-1, keepdims=True), "model")


case("softmax/vocab_parallel_pmax", "softmax", smap(vocab_parallel_softmax_pmax, (ROWS, COLS), BOTH), (x, w))
case("softmax/vocab_parallel_local_sum", "softmax",
     smap(lambda x, w: jnp.exp(x @ w) / jnp.exp(x @ w).sum(-1, keepdims=True), (ROWS, COLS), BOTH), (x, w),
     expect="refused")
case("silu/blocks", "silu", smap(lambda x, w: jax.nn.silu(x @ w), (ROWS, COLS), BOTH), (x, w))

# -- losses -----------------------------------------------------------------------------------


def picked(logits, y):
    """log softmax(logits)[y] for each row."""
    return jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], axis=1)[:, 0]


case("cross_entropy/data_parallel", "cross_entropy",
     smap(lambda x, w, y: -lax.psum(picked(x @ w, y).sum(), "data") / float(B), (ROWS, P(), P("data")), P()),
     (x, w, labels), bounds={"arg2": H})
case("cross_entropy/negated_per_row", "cross_entropy",
     smap(lambda x, w, y: lax.psum((-picked(x @ w, y)).sum(), "data") / float(B), (ROWS, P(), P("data")), P()),
     (x, w, labels), bounds={"arg2": H})
case("cross_entropy/mean_of_local_means_psummed", "cross_entropy",
     smap(lambda x, w, y: -lax.psum(picked(x @ w, y).mean(), "data"), (ROWS, P(), P("data")), P()), (x, w, labels),
     expect="refused", bounds={"arg2": H})
case("sum_loss/data_parallel", "sum_loss",
     smap(lambda x, w: lax.psum((layer(x, w) ** 2).sum(), "data"), (ROWS, P()), P()), (x, w))
case("sum_loss/both_axes", "sum_loss",
     smap(lambda x, w: lax.psum((layer(x, w) ** 2).sum(), ("data", "model")), (ROWS, COLS), P()), (x, w))
case("mean_loss/pmean", "mean_loss",
     smap(lambda x, w: lax.pmean((layer(x, w) ** 2).sum(1).mean(), "data"), (ROWS, P()), P()), (x, w))
case("mean_loss/psum_then_divide", "mean_loss",
     smap(lambda x, w: lax.psum((layer(x, w) ** 2).sum(1).sum(), "data") / float(B), (ROWS, P()), P()), (x, w))

# -- means over sharded features --------------------------------------------------------------

case("feature_mean/psum_over_model", "feature_mean",
     smap(lambda x: lax.psum(x.sum(1), "model") / float(D), (BOTH,), P("data")), (x,))
case("feature_mean/local_mean", "feature_mean",
     smap(lambda x: lax.pmean(x.mean(1), "model"), (BOTH,), P("data")), (x,))


def sharded_variance(x):
    mean = lax.psum(x.sum(1, keepdims=True), "model") / float(D)
    c = x - mean
    return lax.psum((c * c).sum(1), "model") / float(D)


case("variance/psum_over_model", "variance", smap(sharded_variance, (BOTH,), P("data")), (x,))

# -- lookups ----------------------------------------------------------------------------------

case("embedding/ids_over_six", "embedding", smap(lambda t, i: t[i], (P(), ALL), P(("data", "model"), None)),
     (table, ids), bounds={"arg1": V})
case("embedding/table_columns", "embedding", smap(lambda t, i: t[i], (COLS, P()), COLS), (table, ids),
     bounds={"arg1": V})

# -- attention --------------------------------------------------------------------------------


def attend(q, kt, v):
    return jax.nn.softmax(q @ kt) @ v


case("attention/queries_over_data", "attention", smap(attend, (ROWS, P(), P()), ROWS), (q, kt, v))
case("attention/keys_gathered", "attention",
     smap(lambda q, kt, v: attend(q, lax.all_gather(kt, "model", axis=1, tiled=True),
                                  lax.all_gather(v, "model", axis=0, tiled=True)),
          (ROWS, COLS, P("model", None)), ROWS, check=False), (q, kt, v))


def context_parallel(q, kt, v):
    """The keys over 'model': each device scores its keys, the denominator and the weighted
    values are psums (no maximum subtracted)."""
    e = jnp.exp(q @ kt)
    return lax.psum(e @ v, "model") / lax.psum(e.sum(-1, keepdims=True), "model")


case("attention/context_parallel", "attention", smap(context_parallel, (ROWS, COLS, P("model", None)), ROWS), (q, kt, v))

# -- device numbers, shifts, all_to_all ------------------------------------------------------


def own_block(x, y):
    """x and y whole on every device; each takes its own block of columns by its number along
    'model' (axis_index), as code that slices by device does."""
    k = lax.axis_index("model") * (D // M)
    xs, ys = (lax.dynamic_slice_in_dim(a, k, D // M, axis=1) for a in (x, y))
    return xs * ys + xs


case("elementwise/axis_index_blocks", "elementwise", smap(own_block, (ROWS, ROWS), BOTH, check=False), (x, y))


def there_and_back(x, y):
    forward = [(j, (j + 1) % M) for j in range(M)]
    back = [(t, s) for s, t in forward]
    return lax.ppermute(lax.ppermute(x * y + x, "model", forward), "model", back)


case("elementwise/ppermute_there_and_back", "elementwise", smap(there_and_back, (BOTH, BOTH), BOTH), (x, y))


def rows_to_columns(x, w):
    """x arrives with its columns over 'model'; all_to_all gives each device whole rows
    instead (as a sequence-parallel layer turns into a head-parallel one)."""
    return lax.all_to_all(x, "model", 0, 1, tiled=True) @ w


case("matmul/all_to_all", "matmul", smap(rows_to_columns, (P(None, "model"), P()), P("model", None)), (SIX, w))

case("matmul/all_gather_returned", "matmul",
     smap(lambda x, w: lax.all_gather(x @ w, "model", axis=1, tiled=True), (ROWS, COLS), ROWS, check=False), (x, w))
case("matmul/all_to_all_returned", "matmul",
     smap(lambda x, w: lax.all_to_all(x @ w, "model", 0, 1, tiled=True), (P(), COLS), P("model", None)), (SIX, w))
case("matmul/all_to_all_two_axes", "matmul",
     smap(lambda x, w: lax.all_to_all(x, ("data", "model"), 0, 1, tiled=True) @ w, (P(None, ("data", "model")), P()),
          P(("data", "model"), None)), (SIX, w))
case("elementwise/all_to_all_same_dimension", "elementwise",
     smap(lambda x, y: lax.all_to_all(x * y + x, "model", 1, 1, tiled=True), (BOTH, BOTH), BOTH),
     (real(B, M * M), real(B, M * M)),
     expect="refused" if M > 1 else "proved")


def own_rows(x, y):
    """Each device takes its own block of rows by its number along 'data'."""
    k = lax.axis_index("data") * (B // A)
    xs, ys = (lax.dynamic_slice_in_dim(a, k, B // A, axis=0) for a in (x, y))
    return xs * ys + xs


case("elementwise/axis_index_rows", "elementwise", smap(own_rows, (P(), P()), ROWS, check=False), (x, y))


def data_there_and_back(x, y):
    forward = [(j, (j + 1) % A) for j in range(A)]
    return lax.ppermute(lax.ppermute(x * y + x, "data", forward), "data", [(t, s) for s, t in forward])


case("elementwise/ppermute_data_there_and_back", "elementwise", smap(data_there_and_back, (BOTH, BOTH), BOTH), (x, y))
case("elementwise/ppermute_data", "elementwise",
     smap(lambda x, y: lax.ppermute(x * y + x, "data", [(j, (j + 1) % A) for j in range(A)]), (BOTH, BOTH), BOTH),
     (x, y), expect="refused" if A > 1 else "proved")
case("elementwise/ppermute", "elementwise",
     smap(lambda x, y: lax.ppermute(x * y + x, "model", [(j, (j + 1) % M) for j in range(M)]), (BOTH, BOTH), BOTH),
     (x, y), expect="refused" if M > 1 else "proved")
case("layer/some_axes_manual", "layer",
     shard_map(layer, mesh=MESH, in_specs=(ROWS, P()), out_specs=ROWS, axis_names={"data"}), (x, w))



def ring_sum(x, w):
    """A psum over 'data' written as a ring: each device passes its partial sum on, A - 1 times,
    and adds what it gets."""
    local = layer(x, w).sum(0)
    total, passing = local, local
    for _ in range(A - 1):
        passing = lax.ppermute(passing, "data", [(j, (j + 1) % A) for j in range(A)])
        total = total + passing
    return total


case("column_sums/ring_all_reduce", "column_sums", smap(ring_sum, (ROWS, P()), P(), check=False), (x, w))


def ring_short(x, w):
    """The ring one pass short: each device misses one other device's sum (wrong where 'data'
    has more than one device)."""
    local = layer(x, w).sum(0)
    total, passing = local, local
    for _ in range(A - 2):
        passing = lax.ppermute(passing, "data", [(j, (j + 1) % A) for j in range(A)])
        total = total + passing
    return total


case("column_sums/ring_one_pass_short", "column_sums", smap(ring_short, (ROWS, P()), P(), check=False), (x, w),
     expect="refused" if A > 1 else "proved")

# -- loops ------------------------------------------------------------------------------------

state = real(H)


def scan_outside(x, w, state):
    """lax.scan over the rows, a shard_map in each step: w's columns and the state over 'model'."""
    step = smap(lambda s, row, w: 0.5 * s + relu(row @ w), (P("model"), P(), COLS), P("model"))
    return lax.scan(lambda s, row: (step(s, row, w),) * 2, state, x)[1]


case("scan_layer/shard_map_in_scan", "scan_layer", scan_outside, (x, w, state))


def scan_inside(x, w, state):
    """The same scan inside one shard_map body."""
    def body(x, w, state):
        return lax.scan(lambda s, row: (0.5 * s + relu(row @ w),) * 2, state, x)[1]
    return smap(body, (P(), COLS, P("model")), P(None, "model"))(x, w, state)


case("scan_layer/scan_in_shard_map", "scan_layer", scan_inside, (x, w, state))


def scan_inside_reversed(x, w, state):
    """The same, each device's block of the state reversed before the scan: wrong."""
    def body(x, w, state):
        return lax.scan(lambda s, row: (0.5 * s + relu(row @ w),) * 2, state[::-1], x)[1]
    return smap(body, (P(), COLS, P("model")), P(None, "model"))(x, w, state)


case("scan_layer/scan_in_shard_map_blocks_reversed", "scan_layer", scan_inside_reversed, (x, w, state),
     expect="refused")


def psum_in_shard_map_in_scan(x, w, state):
    """A contraction split over 'model' with a psum, in a shard_map in each step of a scan."""
    step = smap(lambda s, row, w: 0.5 * s + relu(lax.psum(row @ w, "model")), (P(), P("model"), P("model", None)),
                P())
    return lax.scan(lambda s, row: (step(s, row, w),) * 2, state, x)[1]


case("scan_layer/psum_in_shard_map_in_scan", "scan_layer", psum_in_shard_map_in_scan, (x, w, state))


def psum_in_scan_in_shard_map(x, w, state):
    """The same, the scan inside one shard_map body: its state the same on every device."""
    def body(x, w, state):
        return lax.scan(lambda s, row: (0.5 * s + relu(lax.psum(row @ w, "model")),) * 2, state, x)[1]
    return smap(body, (P(None, "model"), P("model", None), P()), P())(x, w, state)


case("scan_layer/psum_in_scan_in_shard_map", "scan_layer", psum_in_scan_in_shard_map, (x, w, state))


def main(path):
    out = {}
    for name, c in CASES.items():
        with jax.default_matmul_precision("highest"):
            fn = c["fn"] if hasattr(c["fn"], "lower") else jax.jit(c["fn"])
            if c["explicit"]:
                with jax.set_mesh(EXPLICIT):
                    args = [jax.device_put(a, NamedSharding(EXPLICIT, P())) for a in c["args"]]
                    text, result = fn.lower(*args).as_text(), fn(*args)
            else:
                text, result = fn.lower(*c["args"]).as_text(), fn(*c["args"])
        out[name] = dict(spec=c["spec"], text=text, expect=c["expect"], bounds=c["bounds"],
                         inputs=[np.asarray(a).tolist() for a in c["args"]],
                         kinds=[str(np.asarray(a).dtype) for a in c["args"]],
                         result=np.asarray(result).tolist())
    with open(path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1])
