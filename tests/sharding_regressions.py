"""Programs from the review of the multi-device reader (Codex), for test_sharding.py.

Run in a process of its own with four virtual CPU devices:

    python tests/sharding_regressions.py OUT.json

For each program: the StableHLO JAX hands XLA, the input, and what XLA computes.
"""
import json
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402
from jax.sharding import AxisType, PartitionSpec as P  # noqa: E402

PARTIAL = jax.make_mesh((1, 2, 2), ("free", "a", "b"), axis_types=(AxisType.Auto,) * 3)
LINE = jax.make_mesh((2,), ("d",), axis_types=(AxisType.Auto,))

x2 = np.array([3.0, 5.0], np.float32)
square = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)


def gathered(z):
    return lax.all_gather(z, "a", axis=0, tiled=True)


def identity_map(spec):
    return jax.shard_map(lambda z: z, mesh=LINE, in_specs=spec, out_specs=spec)


rows, cols = identity_map(P("d", None)), identity_map(P(None, "d"))

CASES = {
    # the body's coordinate along 'a' read as the one along 'b' (partial manual axes)
    "partial_manual_gather": (jax.shard_map(gathered, mesh=PARTIAL, axis_names={"a", "b"}, in_specs=P("a"),
                                            out_specs=P("b"), check_vma=False), (x2,)),
    "partial_manual_identity": (jax.shard_map(lambda z: z, mesh=PARTIAL, axis_names={"a", "b"}, in_specs=P("a"),
                                              out_specs=P("b"), check_vma=False), (x2,)),
    # two shard_maps in a loop: the second's coordinate taken for the first's
    "two_maps_in_a_loop": (lambda x: lax.fori_loop(0, 1, lambda i, z: cols(rows(z)), x), (square,)),
}

REFERENCES = {
    "partial_manual_gather": {"right": lambda x: jnp.tile(x, 2), "wrong": lambda x: jnp.repeat(x, 2)},
    "partial_manual_identity": {"wrong": lambda x: x},
    "two_maps_in_a_loop": {"right": lambda x: lax.fori_loop(0, 1, lambda i, z: z * 1.0, x)},
}


def main(path):
    out = {}
    with jax.default_matmul_precision("highest"):
        for name, (fn, args) in CASES.items():
            jitted = jax.jit(fn)
            refs = {k: jax.jit(f).lower(*args).as_text() for k, f in REFERENCES[name].items()}
            out[name] = dict(text=jitted.lower(*args).as_text(), result=np.asarray(jitted(*args)).tolist(),
                             inputs=[np.asarray(a).tolist() for a in args], references=refs)
        # a counter that wraps around (2^30 * 4 is 0 in 32 bits): XLA runs the loop once
        def wrapped(x):
            k = lax.mul(jnp.uint32(1 << 30), jnp.uint32(4))
            return lax.while_loop(lambda s: s[0] < jnp.uint32(1), lambda s: (s[0] + jnp.uint32(1), s[1] + 1.0),
                                  (k, x))[1]
        x = np.float32(5.0)
        out["wrapped_counter"] = dict(text=jax.jit(wrapped).lower(x).as_text(),
                                      result=float(jax.jit(wrapped)(x)), inputs=[5.0], references={})
    with open(path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1])
