"""A two-layer MLP on one device. `lemma python one_device.py python megatron.py` proves the
tensor-parallel version in megatron.py computes the same."""
import jax
import jax.numpy as jnp

INPUTS = {"x": (8, 64), "w1": (64, 96), "w2": (96, 64)}


def mlp(x, w1, w2):
    return jnp.maximum(x @ w1, 0.0) @ w2


if __name__ == "__main__":                 # as a user runs it: python one_device.py
    import numpy as np

    rng = np.random.default_rng(0)
    args = [rng.standard_normal(s, dtype=np.float32) for s in INPUTS.values()]
    print(jax.jit(mlp)(*args).sum())
