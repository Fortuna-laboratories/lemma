"""Run the existing Megatron-style MLP as a proved candidate on six virtual CPU devices."""
import os
from pathlib import Path
import tempfile

os.environ.setdefault("JAX_NUM_CPU_DEVICES", "6")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402

import lemma.jax  # noqa: E402
from megatron import mesh  # noqa: E402
from one_device import INPUTS, mlp  # noqa: E402

# Sharding changes the order of FP32 additions.
ROUNDING_TOLERANCE = 1e-4


def main():
    source = Path(__file__).with_name("megatron.py").read_text() + "\ncandidate = mlp\n"
    rng = np.random.default_rng(0)
    args = [rng.standard_normal(shape, dtype=np.float32) for shape in INPUTS.values()]
    with tempfile.TemporaryDirectory() as cache, jax.sharding.set_mesh(mesh):
        os.environ["LEMMA_CACHE"] = cache
        reference = lemma.jax.jit(mlp)
        expected = reference(*args)
        # Seed the specialization exactly where Pi saves a candidate; no model is needed.
        (specialization,) = reference.specs.values()
        specialization.directory.mkdir(parents=True)
        (specialization.directory / "candidate.py").write_text(source)
        verified = lemma.jax.jit(mlp)
        out = verified(*args)
        print(verified.status()[0])
        (specialization,) = verified.specs.values()
        if specialization.run is None or len(out.addressable_shards) != mesh.size:
            raise SystemExit("The proved candidate did not run on the mesh")
        np.testing.assert_allclose(out, expected, rtol=ROUNDING_TOLERANCE, atol=ROUNDING_TOLERANCE)
        print(f"Matched the dense MLP; output has {len(out.addressable_shards)} addressable shards.")


if __name__ == "__main__":
    main()
