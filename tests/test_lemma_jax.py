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
