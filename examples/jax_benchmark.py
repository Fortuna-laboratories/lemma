"""Device and precision settings shared by the optional jax.jit baselines."""
import sys

import jax


def configure(platform="gpu"):
    device = jax.local_devices(backend=platform)[0]
    if jax.config.jax_disable_jit:
        raise RuntimeError("Enable JIT to run the jax.jit benchmark")
    jax.config.update("jax_default_device", device)
    jax.config.update("jax_default_matmul_precision", "highest")
    print(f"jax.jit, JAX {jax.__version__}, {device.device_kind}, matmul precision=highest",
          file=sys.stderr, flush=True)
    return device
