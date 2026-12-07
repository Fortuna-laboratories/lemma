"""lemma.jax.jit: jax.jit until a candidate is proved equal to what XLA compiles for the
function; then the proved candidate. pi is not run here: candidates are saved by hand, as pi
would save them, and must be proved before they run."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import lemma.jax  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


def step(params, x):
    return {"y": jnp.exp(x @ params["w"] + params["b"]).sum(-1)}


ARGS = ({"w": np.full((4, 3), 0.1, np.float32), "b": np.zeros(3, np.float32)},
        np.ones((2, 4), np.float32))

GOOD = """import jax.numpy as jnp
def candidate(params_b, params_w, x):
    return (jnp.exp(x @ params_w) * jnp.exp(params_b)).sum(-1)
"""
WRONG = GOOD.replace("jnp.exp(params_b)", "jnp.exp(2.0 * params_b)")


def _saved(tmp_path, monkeypatch, source):
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    f = lemma.jax.jit(step)
    first = f(*ARGS)                                      # jax.jit's, and the reference read
    (s,) = f.specs.values()
    assert s.run is None and "no model" in s.note
    s.directory.mkdir(parents=True)
    (s.directory / "candidate.py").write_text(source)
    return first, lemma.jax.jit(step)


def test_a_proved_candidate_runs(tmp_path, monkeypatch):
    first, g = _saved(tmp_path, monkeypatch, GOOD)
    out = g(*ARGS)
    (s,) = g.specs.values()
    assert s.run is not None and "proved" in s.note
    assert s.params == ["params_b", "params_w", "x"]
    assert list(out) == ["y"]                             # the original pytree
    np.testing.assert_allclose(np.asarray(out["y"]), np.asarray(first["y"]), rtol=1e-5)


def test_an_unproved_candidate_never_runs(tmp_path, monkeypatch):
    first, g = _saved(tmp_path, monkeypatch, WRONG)
    out = g(*ARGS)
    (s,) = g.specs.values()
    assert s.run is None and "not proved" in s.note
    np.testing.assert_array_equal(np.asarray(out["y"]), np.asarray(first["y"]))


def test_unread_functions_stay_jax(tmp_path, monkeypatch):
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    f = lemma.jax.jit(jnp.tanh)
    with pytest.warns(UserWarning, match="not read"):
        f(np.ones(3, np.float32))
    assert "not read" in f.status()[0]


def test_the_seed_is_the_users_function_and_passes(tmp_path, monkeypatch):
    """pi starts from the user's own module, candidate() calling the function over the
    flattened arguments, already proved."""
    import importlib.util
    from lemma import xla
    module = tmp_path / "user_step.py"
    module.write_text("import jax.numpy as jnp\nimport lemma.jax\n\n\n@lemma.jax.jit\n"
                      "def step(params, x):\n    return {'y': jnp.exp(x @ params['w'] + params['b']).sum(-1)}\n")
    spec = importlib.util.spec_from_file_location("user_step", module)
    user = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(user)
    monkeypatch.setenv("LEMMA_CACHE", str(tmp_path))
    user.step(*ARGS)
    (s,) = user.step.specs.values()
    seed = lemma.jax._seed(user.step.fn, s, s.reference)
    assert "def candidate(params_b, params_w, x):" in seed and "lemma" not in seed.split("# Added by Lemma")[0]
    text, params = xla.lower_source(seed, s.reference)
    assert xla._check_text(s.reference, text, params, "seed")[1].claim is not None


# -- the review of PR 19: derivatives and meshes ----------------------------------------------

def test_jit_text_refuses_to_differentiate():
    """jit_text's export shell is the zero function's; its derivative must never be used."""
    from lemma import xla
    square = lambda x: x * x  # noqa: E731
    run = xla.jit_text(jax.jit(square).lower(np.float32(3)).as_text())
    assert float(run(np.float32(3))[0]) == 9.0
    with pytest.raises(TypeError, match="no derivative"):
        jax.grad(lambda x: run(x)[0])(np.float32(3))


def test_installed_candidates_differentiate_as_the_reference(tmp_path, monkeypatch):
    _, g = _saved(tmp_path, monkeypatch, GOOD)
    g(*ARGS)
    (s,) = g.specs.values()
    assert s.run is not None

    def loss(f, params):
        return f(params, ARGS[1])["y"].sum()

    with jax.default_matmul_precision("highest"):
        want = jax.grad(lambda p: loss(jax.jit(step), p))(ARGS[0])
    got = jax.grad(lambda p: loss(g, p))(ARGS[0])
    assert len(g.specs) == 1            # the trace reused the installed candidate, not a new one
    for k in ("w", "b"):
        np.testing.assert_allclose(np.asarray(got[k]), np.asarray(want[k]), rtol=1e-5)
        assert np.abs(np.asarray(got[k])).max() > 0


MESHES = """
import os, sys
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
os.environ["JAX_PLATFORMS"] = "cpu"
import jax, numpy as np
import lemma.jax

def reference(x):
    return x if "a" in jax.sharding.get_abstract_mesh().axis_names else -x

f = lemma.jax.jit(reference)
x = np.float32(3)
out = []
for names in ("a", "b"):
    mesh = jax.make_mesh((2,), (names,), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.sharding.set_mesh(mesh):
        out.append((float(f(x)), float(jax.jit(reference)(x))))
out.append((float(f(x)), float(jax.jit(reference)(x))))      # and with no mesh
print(out, len(f.specs), all("mesh" in n for n in f.status()[:2]))
"""


def test_a_mesh_is_part_of_the_specialization(tmp_path):
    import subprocess
    import sys
    run = subprocess.run([sys.executable, "-c", MESHES], capture_output=True, text=True, timeout=300,
                         env={**__import__("os").environ, "LEMMA_CACHE": str(tmp_path)})
    assert run.returncode == 0, run.stderr[-2000:]
    line = run.stdout.strip().splitlines()[-1]
    assert line == "[(3.0, 3.0), (-3.0, -3.0), (-3.0, -3.0)] 3 True", line


SHARDED_MLP = '''
import sys

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
import numpy as np

import lemma.jax
from lemma import verify, xla
from examples.sharding.one_device import INPUTS, mlp

SOURCE = """
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

@jax.shard_map(in_specs=(P("data", None), P(None, "model"), P("model", None)),
               out_specs=P("data", None), check_vma=False)
def candidate(x, w1, w2):
    partial = jnp.maximum(x @ w1, 0.0) @ w2
    return jax.lax.psum(partial, "model")
"""
CASE = sys.argv[1]
axis_type = AxisType.Explicit if CASE == "explicit_output" else AxisType.Auto
mesh = jax.make_mesh((2, 3), ("data", "model"), axis_types=(axis_type,) * 2)
rng = np.random.default_rng(0)
args = tuple(rng.standard_normal(shape, dtype=np.float32) for shape in INPUTS.values())
tol = 1e-4  # the sharded sum adds FP32 terms in a different order
if CASE == "committed_inputs":
    args = tuple(jax.device_put(a, NamedSharding(mesh, P())) for a in args)

def replicated_mlp(x, w1, w2):
    return jax.sharding.reshard(mlp(x, w1, w2), P())

fn = replicated_mlp if CASE == "explicit_output" else mlp
with jax.sharding.set_mesh(mesh), jax.default_matmul_precision("highest"):
    reference = lemma.jax.jit(fn)
    want = reference(*args)
    (s,) = reference.specs.values()
    assert s.run is None and "no saved candidate" in s.note, s.note
    source = SOURCE
    if CASE == "missing_psum":
        source = source.replace('jax.lax.psum(partial, "model")', 'partial')
    if CASE == "unsharded":
        source = """
import jax.numpy as jnp
def candidate(x, w1, w2):
    return jnp.maximum(x @ w1, 0.0) @ w2
"""
    if CASE == "explicit_output":
        source = source.replace("def candidate(", "def block(") + """
def candidate(x, w1, w2):
    return block(jax.sharding.reshard(x, P("data", None)),
                 jax.sharding.reshard(w1, P(None, "model")),
                 jax.sharding.reshard(w2, P("model", None)))
"""
    s.directory.mkdir(parents=True)
    (s.directory / "candidate.py").write_text(source)
    wrapped = lemma.jax.jit(fn)
    out = wrapped(*args)
    (installed,) = wrapped.specs.values()
    if CASE == "missing_psum":
        assert installed.run is None and "not proved" in installed.note, installed.note
        assert "on_devices" in installed.note, installed.note
    elif CASE == "unsharded":
        assert installed.run is None and "refused" in installed.note, installed.note
        assert "partitions" in installed.note or "declared mesh" in installed.note, installed.note
    else:
        assert installed.run is not None and "proved equal on 6 devices" in installed.note, installed.note
        assert {shard.device for shard in out.addressable_shards} == set(mesh.devices.flat)
        if CASE == "explicit_output":
            assert out.sharding == want.sharding
            assert out.sharding.is_fully_replicated
        elif CASE != "committed_inputs":
            assert len({shard.replica_id for shard in out.addressable_shards}) == 3
    np.testing.assert_allclose(out, want, rtol=tol, atol=tol)

    if CASE == "grad":
        derivative = lambda f: jax.grad(lambda x: f(x, *args[1:]).sum())(args[0])
        np.testing.assert_allclose(derivative(wrapped), derivative(jax.jit(mlp)), rtol=tol, atol=tol)
        assert any(s.run is None and "no concrete mesh" in s.note for s in wrapped.specs.values())
    if CASE in ("wrong_partition_count", "wrong_mesh_topology"):
        proved = xla.prove_source(s.reference, source, numpy=False, mesh=mesh)
        other = jax.make_mesh((1, 2) if CASE == "wrong_partition_count" else (1, 6),
                              ("data", "model"), axis_types=(AxisType.Auto,) * 2)
        try:
            xla.compile_mesh_text(proved.text, other)
        except verify.Rejected as exc:
            reason = "partitions" if CASE == "wrong_partition_count" else "declared mesh"
            assert reason in str(exc), str(exc)
        else:
            raise AssertionError("XLA was allowed to load a candidate for another mesh")

if CASE == "switched_mesh":
    # Same logical mesh, different concrete device order. Neither cache entry may be reused.
    other = Mesh(mesh.devices[::-1], mesh.axis_names, axis_types=mesh.axis_types)
    with jax.sharding.set_mesh(other), jax.default_matmul_precision("highest"):
        changed = wrapped(*args)
    previous, current = wrapped.specs.values()
    assert previous.run is not None and current.run is None
    assert previous.directory != current.directory and "no saved candidate" in current.note
    np.testing.assert_allclose(changed, want, rtol=tol, atol=tol)
'''


@pytest.mark.parametrize("case", ["installed", "missing_psum", "grad", "switched_mesh", "committed_inputs",
                                  "explicit_output", "unsharded", "wrong_partition_count", "wrong_mesh_topology"])
def test_saved_candidate_on_a_mesh(tmp_path, case):
    import os
    import subprocess
    import sys

    env = {**os.environ, "LEMMA_CACHE": str(tmp_path), "LEMMA_STRICT": "1",
           "JAX_NUM_CPU_DEVICES": "6", "JAX_PLATFORMS": "cpu"}
    run = subprocess.run([sys.executable, "-c", SHARDED_MLP, case], env=env,
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr
