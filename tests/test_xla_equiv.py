"""Two JAX functions proved equal with no Lemma function on either side (`xla.prove_pair`,
`lemma equiv`).

Both are lowered and read by the same trusted StableHLO reader; the claim Bend derives is
built from the two programs only. examples/jax_attention.py holds a plain and a fast
multi-head attention, wrong variants of the fast one, and a pair of means that differ by one
rounding but are different reals.
"""
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from lemma import cli, verify, xla  # noqa: E402
from examples import jax_attention as attn  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")

INPUTS = {name: (shape, "real") for name, shape in attn.INPUTS.items()}
FLAGS = [f"--input={n}=f32[{','.join(map(str, s))}]" for n, s in attn.INPUTS.items()]
FILE = attn.__file__


def test_fast_attention_is_proved_equal_to_naive():
    pair = xla.prove_pair(attn.naive, attn.fast, INPUTS)
    assert pair.result.ok and pair.result.claim is not None
    assert pair.reference.outputs == pair.candidate.outputs == ["out"]
    # The candidate is read against the reference's program, so it takes none of its names:
    # a shared name would make the gate read it as a claimed intermediate (a cut).
    assert not {d.name for d in pair.reference.defs if d.name != "out"} & {d.name for d in pair.candidate.defs}


@pytest.mark.parametrize("wrong", ["wrong_layout", "wrong_axis", "wrong_scale"])
def test_one_line_wrong_variants_are_refused(wrong):
    with pytest.raises(verify.Rejected, match="not proved equal"):
        xla.prove_pair(attn.naive, getattr(attn, wrong), INPUTS)


@pytest.mark.xfail(strict=True, raises=verify.Rejected, reason="the proof search is not symmetric: naive as the candidate "
                                       "against fast is not found, though the claim is symmetric")
def test_reverse_direction():
    xla.prove_pair(attn.fast, attn.naive, INPUTS)


@pytest.mark.xfail(strict=True, raises=verify.Rejected, reason="false negative: the sum over the head axis is "
                   "not proved to be a Python loop's terms (docs/false-negatives.md)")
def test_per_head_loop():
    xla.prove_pair(attn.naive, attn.per_head_loop, INPUTS)


def test_constants_are_reals():
    x = {"x": ((4, 3), "real")}
    with pytest.raises(verify.Rejected, match="not proved equal"):
        xla.prove_pair(attn.mean_divide, attn.mean_times_third, x)
    # Dividing by a power of two is multiplying by its exact inverse.
    xla.prove_pair(lambda x: x.sum(axis=-1) / 8.0, lambda x: x.sum(axis=-1) * 0.125, x)


def test_index_inputs():
    def ref(table, ids):
        return jnp.exp(table[ids]) * 2.0

    def cand(table, ids):
        return 2.0 * jnp.exp(jnp.take(table, ids, axis=0))

    xla.prove_pair(ref, cand, {"table": ((10, 4), "real"), "ids": ((6,), "index", 10)})


def test_unread_reference():
    with pytest.raises(xla.Unread):
        xla.prove_pair(jnp.tanh, jnp.tanh, {"x": ((4,), "real")})


def test_cli_two_files(capsys):
    """`lemma equiv naive.py fast.py`: one function per file, shapes from INPUTS."""
    from pathlib import Path
    here = Path(FILE).parent / "equiv"
    assert cli.main(["equiv", str(here / "naive.py"), str(here / "fast.py")]) == cli.PROVED
    assert "PROVED" in capsys.readouterr().out
    # A file with several functions must name one.
    assert cli.main(["equiv", FILE, str(here / "fast.py")]) == cli.ERROR
    assert "name one" in capsys.readouterr().err


def test_cli_exit_codes(tmp_path, capsys):
    proved = cli.main(["equiv", f"{FILE}:naive", f"{FILE}:fast", *FLAGS, "--save", str(tmp_path)])
    out = capsys.readouterr().out
    assert proved == cli.PROVED, out
    assert "PROVED" in out and (tmp_path / "CLAIM.bend").is_file() and (tmp_path / "candidate.mlir").is_file()

    refused = cli.main(["equiv", f"{FILE}:naive", f"{FILE}:wrong_axis", *FLAGS])
    out = capsys.readouterr().out
    assert refused == cli.REFUSED and "REFUSED" in out and "the spec" not in out

    script = tmp_path / "t.py"
    script.write_text("import jax.numpy as jnp\ndef a(x):\n    return jnp.tanh(x)\n")
    assert cli.main(["equiv", f"{script}:a", f"{script}:a", "--input", "x=f32[4]"]) == cli.ERROR
    assert cli.main(["equiv", f"{FILE}:naive", f"{FILE}:fast", "--input", "x=f64[4]"]) == cli.ERROR
    assert cli.main(["equiv", f"{FILE}:naive", f"{FILE}:fast", "--input", "ids=i32[4]"]) == cli.ERROR
    capsys.readouterr()


# -- the command form: two runs, unchanged --------------------------------------------------

STEP = """import sys, jax, jax.numpy as jnp
@jax.jit
def step(params, x):
    return {body}
params = {{"w": jnp.ones((4, 3)), "b": jnp.zeros(3)}}
print(step(params, jnp.ones((2, 4))), sys.argv[1:])
"""


def _script(tmp_path, name, body):
    f = tmp_path / name
    f.write_text(STEP.format(body=body))
    return str(f)


def test_split_commands():
    from lemma.capture import split
    assert split(["python", "a.py", "x=1", "--", "--y", "python", "b.py"]) == (
        ["python", "a.py", "x=1", "--", "--y"], ["python", "b.py"])
    assert split(["python a.py x=1", "python b.py"]) == (["python", "a.py", "x=1"], ["python", "b.py"])
    assert split(["uv", "run", "a.py", "uv run b.py"]) == (["uv", "run", "a.py"], ["uv", "run", "b.py"])
    with pytest.raises(ValueError):
        split(["python", "a.py"])


def test_cli_two_commands(tmp_path, monkeypatch, capsys):
    import sys
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")          # two tiny runs
    a = _script(tmp_path, "a.py", 'jnp.exp(x @ params["w"] + params["b"]).sum(-1)')
    b = _script(tmp_path, "b.py", '(jnp.exp(x @ params["w"]) * jnp.exp(params["b"])).sum(-1)')
    wrong = _script(tmp_path, "c.py", '(jnp.exp(x @ params["w"]) * jnp.exp(2.0 * params["b"])).sum(-1)')
    py = sys.executable
    assert cli.main([py, a, "model=naive", "--", "--x", py, b, "model=fast"]) == cli.PROVED
    out = capsys.readouterr().out
    assert "PROVED  candidate step  equals  reference step" in out and "params_w f32[4, 3]" in out
    assert cli.main(["--fn", "step", f"{py} {a}", f"{py} {wrong}"]) == cli.REFUSED
    assert "REFUSED" in capsys.readouterr().out
