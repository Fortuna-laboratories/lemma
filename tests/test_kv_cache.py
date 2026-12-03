"""A KV cache proved from CUDA without unrolling.

`replay` is the uncached definition: the whole layer on every growing prefix. Its loops are
read once for all iterations, so its equations are the same at every length, and they
have sums over the rows seen so far. The CUDA under examples/proposals/kv_cache projects
each token once and lets row t attend to the first t + 1 rows: what a KV cache computes.
The CUDA reader and Bend connect the two, and the claim Bend checks does not mention the
length.

The kernels here are written by hand and stand in for an LLM's reply. Everything runs on
the CPU: the CUDA is read and proved, never launched.
"""
import os
from pathlib import Path
import re

import numpy as np
import pytest

import lemma as lm
from lemma import clang, core, kernels, llm, prove, verify
from examples import transformer
from proposal import supply_agent

SAVED = Path(__file__).parent.parent / "examples" / "proposals" / "kv_cache"
HAVE_BEND = prove.bend_binary() is not None
needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")


def spec_of(n, rng):
    """The equations `lm.compile` reads from `replay` at n tokens, and their inputs' data."""
    layer = transformer.TransformerLayer(16, 8, 32)
    x = lm.tensor(rng.normal(size=(2, n, 16)))
    compiled = lm.compile(transformer.replay, model="test/model", effort="high")
    compiled(x, layer)
    return compiled.last.ir, compiled.last.inputs({"x": x, "layer": layer})


def saved(n):
    if os.environ.get("LEMMA_DEVICE") != "cpu":
        raise RuntimeError("CUDA that no LLM wrote is for CPU tests only: it must not reach a GPU")
    return (SAVED / f"replay_{n}.cu").read_text()


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")          # an accept must derive its claim


@needs_bend
@pytest.mark.parametrize("n", [2, 5, 8])
def test_replay_is_proved_from_prefill_cuda(n, rng, strict):
    spec, inputs = spec_of(n, rng)
    candidate, _ = kernels.lift(saved(n), spec)
    assert len(candidate.defs) == 7                  # one tensor per buffer a launch writes
    assert re.search(r"sum\[v\d+:v\d+ \+ 1\]", candidate.text())
    np.testing.assert_allclose(core.run(candidate, inputs)["ret"], core.run(spec, inputs)["ret"], rtol=1e-5, atol=1e-6)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


@needs_bend
def test_the_claim_does_not_mention_the_length(rng, strict):
    claims = []
    for n in (5, 8):
        spec, _ = spec_of(n, rng)
        candidate, _ = kernels.lift(saved(n), spec)
        claims.append(prove.check(spec, candidate).claim)
    # The two claims differ in one comment, which names the shapes for a reader. What Bend
    # checks is the same text: the sizes in it are those of the layer, and no row count.
    stripped = [re.sub(r"^# real inputs.*\n", "", c, flags=re.M) for c in claims]
    assert claims[0] != claims[1] and stripped[0] == stripped[1]
    sizes = re.search(r"^# sizes, as K.ISize\{id\}: (.*)$", claims[0], re.M)[1]
    assert sorted(int(v) for v in re.findall(r"= (\d+)", sizes)) == [1, 8, 16, 32]
    assert "K.IAdd{K.IVar{" in claims[0]             # a sum whose length is the row it is for


def attend(body):
    """The attention launch of replay_8.cu with another body."""
    return ("// lemma: launch attend grid 1 block 128\n"
            "__global__ void attend(float* mixed, const float* queries, const float* keys, const float* values) {\n"
            "    int i = threadIdx.x;\n    int b = i / 64;\n    int t = (i / 8) % 8;\n    int h = i % 8;\n"
            + body + "}\n\n")


# Other ways to write the attention of replay_8.cu that compute the same rows.
REWRITTEN = {
    "the division by the total is done once, after the loop": attend("""\
    float peak = score(queries, keys, b, t, 0);
    for (int j = 0; j < t; j++) peak = fmaxf(peak, score(queries, keys, b, t, j + 1));
    float total = 0.0f;
    for (int j = 0; j < t + 1; j++) total += expf(score(queries, keys, b, t, j) - peak);
    float s = 0.0f;
    for (int j = 0; j < t + 1; j++) s += expf(score(queries, keys, b, t, j) - peak) * values[(b * 8 + j) * 8 + h];
    mixed[i] = s / total;
"""),
    "the maximum is taken from the second score on": attend("""\
    float peak = score(queries, keys, b, t, 0);
    for (int j = 1; j <= t; j++) peak = fmaxf(peak, score(queries, keys, b, t, j));
    float total = 0.0f;
    for (int j = 0; j <= t; j++) total += expf(score(queries, keys, b, t, j) - peak);
    float s = 0.0f;
    for (int j = 0; j <= t; j++) s += expf(score(queries, keys, b, t, j) - peak) * values[(b * 8 + j) * 8 + h];
    mixed[i] = s / total;
"""),
    "the scores are kept in an array of the thread": attend("""\
    float sc[8];
    for (int j = 0; j < 8; j++) sc[j] = score(queries, keys, b, t, j);
    float peak = sc[0];
    for (int j = 0; j < t; j++) peak = fmaxf(peak, sc[j + 1]);
    float total = 0.0f;
    for (int j = 0; j < t + 1; j++) total += expf(sc[j] - peak);
    float s = 0.0f;
    for (int j = 0; j < t + 1; j++) s += expf(sc[j] - peak) * values[(b * 8 + j) * 8 + h];
    mixed[i] = s / total;
"""),
}


@needs_bend
@pytest.mark.parametrize("what", REWRITTEN)
def test_the_attention_written_another_way_is_proved(what, rng, strict):
    """The saved kernel mirrors the spec term for term. These do not: the proof moves a
    factor out of a sum over the first t + 1 rows."""
    spec, inputs = spec_of(8, rng)
    source = saved(8)
    start, end = source.index("// Row t of the attention"), source.index("// lemma: launch residual")
    candidate, _ = kernels.lift(source[:start] + REWRITTEN[what] + source[end:], spec)
    np.testing.assert_allclose(core.run(candidate, inputs)["ret"], core.run(spec, inputs)["ret"], rtol=1e-5, atol=1e-6)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


@needs_bend
@pytest.mark.parametrize("n", [1, 2, 3, 12])
def test_one_text_that_names_its_size_is_proved_at_every_length_tried(n, rng, strict):
    """replay_n.cu takes the number of tokens as `int n`. It is read with n the number of the
    call at hand, and proved there, like a text with that number written in it."""
    spec, inputs = spec_of(n, rng)
    candidate, plan = kernels.lift(saved("n"), spec)
    assert [(launch.kernel, launch.grid) for launch in plan.launches][:2] == [("project", n), ("attend", n)]
    assert plan.launches[1].args[-1] == n                    # what the launcher passes for `int n`
    np.testing.assert_allclose(core.run(candidate, inputs)["ret"], core.run(spec, inputs)["ret"], rtol=1e-5, atol=1e-6)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


@needs_bend
def test_a_text_written_at_one_length_runs_at_another_without_the_llm(rng, monkeypatch, strict):
    """An agent submits replay_n.cu at 8 tokens. At 5 tokens the saved text is found, read
    with n = 5 and proved: no session, and the loops of the function are not run. A text
    for another shape that does not fit is not a rejected candidate: the call goes on as
    if there were none."""
    from lemma.control_compile import ControlKernel

    layer = transformer.TransformerLayer(16, 8, 32)
    compiled = lm.compile(transformer.replay, model="test/model", effort="high")
    monkeypatch.setenv("LEMMA_LLM", "1")
    supply_agent(monkeypatch, lambda _: saved("n"))
    compiled(lm.tensor(rng.normal(size=(2, 8, 16))), layer)
    assert compiled.status == "verified", compiled.last.detail
    written = Path(compiled.last.dir)

    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setattr(llm, "_run_pi", lambda *a, **k: pytest.fail("the LLM was asked"))
    loops_ran = []
    real = ControlKernel.run
    monkeypatch.setattr(ControlKernel, "run", lambda self, bound: loops_ran.append(1) or real(self, bound))
    x = lm.tensor(rng.normal(size=(2, 5, 16)))
    rows = compiled(x, layer)
    here = Path(compiled.last.dir)
    assert compiled.status == "verified" and here != written and not loops_ran
    assert (here / "candidate.cu").read_text() == (written / "candidate.cu").read_text() == saved("n")
    assert "names its sizes and is read at this shape" in (here / "report.txt").read_text()
    assert len(rows) == 5
    for end, row in enumerate(rows, 1):
        np.testing.assert_allclose(row.numpy(), layer(x[:, :end])[-1].numpy(), rtol=1e-5, atol=1e-6)

    # the same text does not fit a layer of another width: there it is no candidate at all
    wide = transformer.TransformerLayer(24, 8, 32)
    compiled(lm.tensor(rng.normal(size=(2, 5, 24))), wide)
    assert compiled.status == "reference" and loops_ran
    assert "is not used at this shape" in (Path(compiled.last.dir) / "report.txt").read_text()


WRONG = {
    "the total is one term short":
        ("for (int j = 0; j < t + 1; j++) total +=", "for (int j = 0; j < t; j++) total +="),
    "the mix is one term short":
        ("for (int j = 0; j < t + 1; j++)\n        s +=", "for (int j = 0; j < t; j++)\n        s +="),
    "every row instead of the prefix":
        ("for (int j = 0; j < t + 1; j++) total +=", "for (int j = 0; j < 8; j++) total +="),
    "the value of the wrong row":
        ("values[(b * 8 + j) * 8 + h]", "values[(b * 8 + t) * 8 + h]"),
    "the peak misses the last score":
        ("fmaxf(peak, score(queries, keys, b, t, j + 1))", "fmaxf(peak, score(queries, keys, b, t, j))"),
    "the rows come out batch first":
        ("int t = i / 32;\n    int b = (i / 16) % 2;", "int b = i / 128;\n    int t = (i / 16) % 8;"),
}


@needs_bend
@pytest.mark.parametrize("what", WRONG)
def test_a_wrong_cache_is_refused(what, rng, strict):
    spec, _ = spec_of(8, rng)
    old, new = WRONG[what]
    source = saved(8)
    assert source.count(old) == 1
    candidate, _ = kernels.lift(source.replace(old, new), spec)
    result = prove.check(spec, candidate)
    assert not result.ok and result.claim is None


def test_a_row_past_the_prefix_is_out_of_bounds(rng):
    spec, _ = spec_of(8, rng)
    source = saved(8).replace("for (int j = 0; j < t + 1; j++) total +=", "for (int j = 0; j < t + 2; j++) total +=")
    with pytest.raises(clang.Reject, match="past the end"):
        kernels.lift(source, spec)


@needs_bend
def test_compile_accepts_the_cache_for_replay(rng, monkeypatch, strict):
    """The whole route: the function keeps its loops, an agent submits the CUDA, and the
    gate that admits it is the one every flat function goes through."""
    layer = transformer.TransformerLayer(16, 8, 32)
    x = lm.tensor(rng.normal(size=(2, 8, 16)))
    monkeypatch.setenv("LEMMA_LLM", "1")
    supply_agent(monkeypatch, lambda _: saved(8))
    compiled = lm.compile(transformer.replay, model="test/model", effort="high")
    rows = compiled(x, layer)
    assert compiled.status == "verified", compiled.last.detail
    assert len(compiled.last.ir.defs) < 50 and compiled.last.rows == 8
    assert (Path(compiled.last.dir) / "candidate.cu").read_text() == saved(8)
    assert "K.IAdd{K.IVar{" in (Path(compiled.last.dir) / "CLAIM.bend").read_text()
    for end, row in enumerate(rows, 1):
        np.testing.assert_allclose(row.numpy(), layer(x[:, :end])[-1].numpy(), rtol=1e-5, atol=1e-6)
    # Later calls run what was proved: here its equations on the CPU, one buffer of rows that
    # is handed back as the tuple the function returns.
    y = lm.tensor(rng.normal(size=(2, 8, 16)))
    again = compiled(y, layer)
    assert compiled.last.executor is not None and type(again) is tuple and len(again) == 8
    for end, row in enumerate(again, 1):
        assert row.shape == (2, 16)
        np.testing.assert_allclose(row.numpy(), layer(y[:, :end])[-1].numpy(), rtol=1e-5, atol=1e-6)
    # five tokens are other equations: the saved text for eight is not reused for them
    monkeypatch.setenv("LEMMA_LLM", "0")
    compiled(lm.tensor(rng.normal(size=(2, 5, 16))), layer)
    assert compiled.status == "reference"
