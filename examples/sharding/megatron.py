"""The same MLP split over a 2 x 3 mesh (six virtual CPU devices; on a machine with six GPUs, drop the two settings below): the batch over "data", the
hidden layer over "model" (columns of w1, rows of w2), one psum, as in Megatron-LM."""
import os

if __name__ == "__main__":
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=6"
    os.environ.setdefault("JAX_PLATFORMS", "cpu")         # the virtual devices are CPU devices

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import AxisType, PartitionSpec as P  # noqa: E402

INPUTS = {"x": (8, 64), "w1": (64, 96), "w2": (96, 64)}
mesh = jax.make_mesh((2, 3), ("data", "model"), axis_types=(AxisType.Auto,) * 2)


def block(x, w1, w2):                      # what one device runs, on its blocks
    return jax.lax.psum(jnp.maximum(x @ w1, 0.0) @ w2, "model")


mlp = jax.shard_map(block, mesh=mesh, in_specs=(P("data", None), P(None, "model"), P("model", None)),
                    out_specs=P("data", None))
mlp.__name__ = "mlp"

if __name__ == "__main__":                 # as a user runs it: python megatron.py
    import numpy as np

    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s, dtype=np.float32) for s in INPUTS.values()]
    print(jax.jit(mlp)(*args).sum())
