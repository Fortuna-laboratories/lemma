"""A KV cache proved from CUDA without unrolling.

`replay` is the uncached definition: the whole layer on every growing prefix. Its loops are
read once for all iterations, so its equations are the same at every length, and they
have sums over the rows seen so far. The CUDA under examples/proposals/kv_cache projects
each token once and lets row t attend to the first t + 1 rows: what a KV cache computes.
The CUDA reader and Bend connect the two. The claim bounds the output row by the token
count for that call.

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


def saved(n, capacity=None):
    """A hand-written kernel of examples/proposals/kv_cache: replay at n tokens (or "n" for
    the text that names its length), or another function with its size."""
    if os.environ.get("LEMMA_DEVICE") != "cpu":
        raise RuntimeError("CUDA that no LLM wrote is for CPU tests only: it must not reach a GPU")
    name = f"replay_{n}.cu" if capacity is None else f"{n}_{capacity}.cu"
    return (SAVED / name).read_text()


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
def test_the_programs_in_the_claim_do_not_mention_the_length(rng, strict):
    for n in (5, 8):
        spec, _ = spec_of(n, rng)
        candidate, _ = kernels.lift(saved(n), spec)
        claim = prove.check(spec, candidate).claim
        # The programs hold the sizes of the layer and no row count. The row count enters the
        # claim only where it says that an output index is inside its axis.
        sizes = re.search(r"^# sizes, as K.ISize\{id\}: (.*)$", claim, re.M)[1]
        ids = {int(v): int(k) for k, v in re.findall(r"(\d+)n = (\d+)", sizes)}
        assert sorted(ids) == sorted({1, 2, 8, 16, 32, n})      # 2 sequences: an output axis too
        system = claim[claim.index("def system()"):claim.index("law same0")]
        if n not in (1, 2, 8, 16, 32):
            assert f"K.ISize{{{ids[n]}n}}" not in system
        assert f"Nat.is_lt(v0, n({ids[n]}n))" in claim
        assert "K.IAdd{K.IVar{" in claim                 # a sum whose length is the row it is for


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


# -- decode: one arriving token against a cache, its row written in place ----------------------


def decode_spec(rng, position=3):
    """The equations of `decode_at` for 2 sequences and a cache of 8 rows, and inputs for them."""
    layer = transformer.TransformerLayer(16, 8, 32)
    step = lm.compile(transformer.decode_at, loops=False, model="test/model", effort="high")
    step(lm.tensor(rng.normal(size=(2, 16))), lm.zeros(8, 2, 8), lm.zeros(8, 2, 8), lm.tensor([position]), layer)
    spec = step.last.ir
    inputs = {i.name: (np.array([position]) if i.kind == "index" else rng.normal(size=i.shape)) for i in spec.inputs}
    return spec, inputs


def test_a_decode_step_with_a_cache_gives_the_rows_of_replay(rng):
    """Token by token through a cache of fixed capacity, `decode_at` computes what `replay`
    computes by running the whole layer on every prefix. The position is data: one function,
    one set of equations, at every position."""
    layer = transformer.TransformerLayer(16, 8, 32)
    x = lm.tensor(rng.normal(size=(2, 6, 16)))
    want = transformer.replay(x, layer)
    step = lm.compile(transformer.decode_at, loops=False, model="test/model", effort="high")
    keys, values = lm.zeros(8, 2, 8), lm.zeros(8, 2, 8)
    kernels_used = set()
    for t in range(6):
        out, keys, values = step(x[:, t], keys, values, lm.tensor([t]), layer)
        kernels_used.add(id(step.last))
        np.testing.assert_allclose(out.numpy(), want[t].numpy(), rtol=1e-9, atol=1e-11)
    assert len(kernels_used) == 1
    text = step.last.ir.text()
    assert "input position: index[1] < 8" in text
    assert "select(v0 == position[0]" in text and "sum[v2:position[0] + 1]" in text and "max[v2:position[0]]" in text
    with pytest.raises(IndexError, match="position"):
        step(x[:, 0], keys, values, lm.tensor([8]), layer)


def test_the_cache_that_goes_into_a_decode_step_is_spent(rng):
    """A compiled function that returns an argument with one row replaced takes that
    argument's storage, on every device and with or without CUDA: the row may then be
    written in place, and no program works on one device and reads a changed cache on
    another. Eagerly the argument is left alone."""
    layer = transformer.TransformerLayer(16, 8, 32)
    token = lm.tensor(rng.normal(size=(2, 16)))
    keys, values, position = lm.zeros(8, 2, 8), lm.zeros(8, 2, 8), lm.tensor([0])
    eager = transformer.decode_at(token, keys, values, position, layer)
    assert keys.numpy().sum() == 0 and eager[1].numpy()[0].any()         # eagerly: a new tensor, the old one as it was
    step = lm.compile(transformer.decode_at, loops=False, model="test/model", effort="high")
    assert step(token, keys, values, position, layer)[1].numpy()[0].any()
    assert step.last.taken == ("keys", "values")
    # the default, which keeps loops where there are any, reads this function the same way
    plain = lm.compile(transformer.decode_at, model="test/model", effort="high")
    k2, v2 = lm.zeros(8, 2, 8), lm.zeros(8, 2, 8)
    plain(token, k2, v2, position, layer)
    assert type(plain.last).__name__ == "Kernel" and plain.last.taken == ("keys", "values")
    with pytest.raises(RuntimeError, match="passed to decode_at"):
        k2.numpy()
    for spent in (keys, values):
        with pytest.raises(RuntimeError, match="passed to decode_at.*Use the tensor that call returned"):
            spent.numpy()
        with pytest.raises(RuntimeError, match="passed to decode_at"):
            spent + 1.0
    with pytest.raises(RuntimeError, match="passed to decode_at"):
        step(token, keys, lm.zeros(8, 2, 8), lm.tensor([1]), layer)
    out, keys, values = step(token, eager[1], eager[2], lm.tensor([1]), layer)     # the returned cache goes on
    assert keys.numpy()[1].any() and not keys.numpy()[2:].any()


@needs_bend
def test_compile_accepts_a_decode_step_that_stores_its_row_in_place(rng, monkeypatch, strict):
    """The whole route on the CPU: an agent submits the kernel with its update lines, the
    reader and Bend admit it, and six tokens through the cache give the rows of replay."""
    layer = transformer.TransformerLayer(16, 8, 32)
    x = lm.tensor(rng.normal(size=(2, 6, 16)))
    want = transformer.replay(x, layer)
    monkeypatch.setenv("LEMMA_LLM", "1")
    supply_agent(monkeypatch, lambda _: saved("decode_at", 8))
    step = lm.compile(transformer.decode_at, loops=False, model="test/model", effort="high")
    keys, values = lm.zeros(8, 2, 8), lm.zeros(8, 2, 8)
    for t in range(6):
        out, keys, values = step(x[:, t], keys, values, lm.tensor([t]), layer)
        assert step.status == "verified", step.last.detail
        np.testing.assert_allclose(out.numpy(), want[t].numpy(), rtol=1e-5, atol=1e-6)
    assert step.last.candidate is not None and "select(v0 == position[0]" in step.last.candidate.text()
    assert not keys.numpy()[6:].any() and keys.numpy()[:6].any()


@needs_bend
def test_a_cache_row_stored_in_place_is_read_and_proved(rng, strict):
    spec, inputs = decode_spec(rng)
    candidate, plan = kernels.lift(saved("decode_at", 8), spec)
    assert plan.updates == {"ret1": "keys", "ret2": "values"} and "keys" not in plan.buffers
    # the cache after the step: the stored row where the row index is the position, the input elsewhere
    assert core.print_def(candidate.get("ret1")).startswith("def ret1[v0:8, v1:2, v2:8] = select(v0 == position[0], sum[")
    assert core.print_def(candidate.get("ret1")).endswith(", keys[v0, v1, v2])")
    # the attention launch runs after the store: it reads the updated cache
    assert "ret1[v2, v0, v3]" in core.print_def(candidate.get("mixed"))
    for position in (0, 3, 7):
        at = {**inputs, "position": np.array([position])}
        want, got = core.run(spec, at), core.run(candidate, at)
        for name in spec.outputs:
            np.testing.assert_allclose(got[name], want[name], rtol=1e-5, atol=1e-6)
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


APPEND = "    keys[(p * 2 + b) * 8 + h] = k;\n"

NOT_AN_UPDATE = {
    "no update line for the buffer that is stored": (
        ("// lemma: update ret1 keys\n", ""), "an input is read through a const pointer"),
    "the storing launch reads the cache": (
        (APPEND, APPEND + "    query[i] = q + keys[h];\n"), "reads nothing from it"),
    "the storing launch reads the cache before the store": (
        ("    query[i] = q;\n", "    query[i] = q + keys[h];\n"), "reads nothing from it"),
    "a row that is not the position": (
        (APPEND, "    keys[(3 * 2 + b) * 8 + h] = k;\n"), "the index is the row"),
    "half of the row": (
        (APPEND, "    if (i < 8) keys[(p * 2 + b) * 8 + h] = k;\n"), "several threads|every element of the row|skips or repeats"),
    "the row after the position": (
        (APPEND, "    keys[((p + 1) * 2 + b) * 8 + h] = k;\n"), "every element of the row once"),
    "two stores into the cache": (
        ("    ret0[i] = res[i] + s;\n}", "    ret0[i] = res[i] + s;\n}\n// lemma: launch again grid 1 block 16\n"
         "__global__ void again(float* keys, const int* position) {\n    int p = position[0];\n"
         "    keys[p * 16 + threadIdx.x] = 0.0f;\n}"), "one store, and it has one already"),
    "the output of an update as a buffer of its own": (
        ("    ret0[i] = res[i] + s;\n}", "    ret0[i] = res[i] + s;\n}\n// lemma: launch again grid 1 block 128\n"
         "__global__ void again(float* ret1) {\n    ret1[threadIdx.x] = 0.0f;\n}"),
        "ret1 is keys updated in place, and is passed as keys"),
    "an update of something that is not an input": (
        ("// lemma: update ret1 keys", "// lemma: update ret1 query"), "a real input of the same shape"),
    "an output named twice": (
        ("// lemma: update ret2 values", "// lemma: update ret1 values"), "already in an update line"),
}


@pytest.mark.parametrize("what", NOT_AN_UPDATE)
def test_what_is_not_one_row_stored_in_place_is_refused_by_the_reader(what, rng):
    spec, _ = decode_spec(rng)
    (old, new), why = NOT_AN_UPDATE[what]
    source = saved("decode_at", 8)
    assert source.count(old) == 1, what
    with pytest.raises(clang.Reject, match=why):
        kernels.lift(source.replace(old, new), spec)


WRONG_DECODE = {
    "the attention misses the row just stored":
        ("for (int j = 0; j <= p; j++) {", "for (int j = 0; j < p; j++) {"),
    "the key goes where the value belongs":
        ("    keys[(p * 2 + b) * 8 + h] = k;\n    values[(p * 2 + b) * 8 + h] = v;",
         "    keys[(p * 2 + b) * 8 + h] = v;\n    values[(p * 2 + b) * 8 + h] = k;"),
    "the value of another sequence":
        ("values[(j * 2 + b) * 8 + h];", "values[(j * 2 + 1 - b) * 8 + h];"),
}


@needs_bend
@pytest.mark.parametrize("what", WRONG_DECODE)
def test_a_wrong_decode_step_is_refused(what, rng, strict):
    spec, _ = decode_spec(rng)
    old, new = WRONG_DECODE[what]
    source = saved("decode_at", 8)
    assert source.count(old) == 1, what
    try:
        candidate, _ = kernels.lift(source.replace(old, new), spec)
    except clang.Reject:
        return                      # the reader may refuse it before the proof does
    result = prove.check(spec, candidate)
    assert not result.ok and result.claim is None


@needs_bend
def test_attention_before_the_store_reads_the_old_cache_and_is_not_proved(rng, strict):
    """A launch before the storing one reads the input, not the updated cache: the row at
    the position still holds what it held, and the equations say so."""
    spec, _ = decode_spec(rng)
    source = saved("decode_at", 8)
    start, end = source.index("__device__ float score"), source.index("// lemma: launch residual")
    attend = source[start:end]
    head, tail = source[:start], source[end:]
    first = head.index("// lemma: launch append")
    # attend first (with a query it cannot have yet: give it the stored one from a launch of its own)
    early = (head[:first] + "// lemma: launch ask grid 1 block 16\n"
             "__global__ void ask(float* query, const float* token, const float* layer_q_weight) {\n"
             "    int i = threadIdx.x;\n    int b = i / 8;\n    int h = i % 8;\n    float ss = 0.0f;\n"
             "    for (int d = 0; d < 16; d++) ss += token[b * 16 + d] * token[b * 16 + d];\n"
             "    float r = sqrtf(ss * 0.0625f + 1e-5f);\n    float q = 0.0f;\n"
             "    for (int d = 0; d < 16; d++) q += layer_q_weight[h * 16 + d] * (token[b * 16 + d] / r);\n"
             "    query[i] = q;\n}\n\n" + attend + head[first:].replace("    query[i] = q;\n", "").replace(
                 "float* keys, float* values, float* query,", "float* keys, float* values,") + tail)
    candidate, _ = kernels.lift(early, spec)
    assert "keys[v2, v0, v3]" in core.print_def(candidate.get("mixed"))        # the input, as it came in
    assert not prove.check(spec, candidate).ok


def test_an_updated_input_is_updated_in_place_only_where_it_is_alone():
    """Two tensors can hold one allocation on the device (`Tensor.assign`). A row stored
    through one of them would show through the other, so the launcher updates an input
    where it lies only if no other input of the call lies in the same bytes; otherwise it
    works on a copy and the input stays as it was."""
    from lemma.gpu import _alone

    updated = {"keys": 128, "values": 128}
    assert _alone(updated, {"keys": (1000, 1512), "values": (2000, 2512), "w": (3000, 3064)}) == {"keys", "values"}
    assert _alone(updated, {"values": (2000, 2512)}) == {"values"}                     # keys comes from the host
    assert _alone(updated, {"keys": (1000, 1512), "values": (1000, 1512)}) == set()    # the same tensor twice
    assert _alone(updated, {"keys": (1000, 1512), "values": (2000, 2512), "w": (1500, 1600)}) == {"values"}
    assert _alone(updated, {"keys": (1000, 1512), "values": (1512, 2024)}) == {"keys", "values"}   # side by side
    assert _alone(updated, {"w": (0, 64)}) == set()


def test_the_gpu_updates_the_cache_in_place_as_it_was_read(rng, monkeypatch):
    """The reader says: the row at the position is stored, every other row keeps what the
    input held, and the output is the input's own memory. The launcher has to make that
    true. A hand-written kernel straight through `GpuProgram`, as the other tests of the
    reader against hardware are: nothing here goes through `lm.compile`."""
    from lemma import gpu

    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    spec, inputs = decode_spec(rng)
    inputs = {n: (a if a.dtype.kind in "iu" else a.astype(np.float32)) for n, a in inputs.items()}
    source = (SAVED / "decode_at_8.cu").read_text()
    candidate, plan = kernels.lift(source, spec)
    program = gpu.GpuProgram(source, candidate, plan=plan)
    close = dict(rtol=2e-4, atol=2e-5)

    # host in, host out: the arrays passed in are not written, the rows not stored come back as they went in
    for position in (0, 3, 7):
        at = {**inputs, "position": np.array([position])}
        before = at["keys"].copy()
        got, want = program(at), core.run(candidate, at)
        for name in spec.outputs:
            np.testing.assert_allclose(got[name].reshape(want[name].shape), want[name], **close)
        np.testing.assert_array_equal(at["keys"], before)
        kept = np.delete(got["ret1"].reshape(8, 2, 8), position, axis=0)
        np.testing.assert_array_equal(kept, np.delete(before, position, axis=0))

    # on the device: six tokens through one cache, each step writing its row where the last one left the cache
    for direct in (True, False):
        if not direct:
            program.direct = None
        assert (program.direct is not None) == direct
        tokens = rng.normal(size=(6, 2, 16)).astype(np.float32)
        keys = values = np.zeros((8, 2, 8), dtype=np.float32)
        host_keys, host_values = keys.copy(), values.copy()
        first = None
        for t in range(6):
            at = {**inputs, "token": tokens[t], "position": np.array([t])}
            want = core.run(candidate, {**at, "keys": host_keys, "values": host_values})
            out = program.resident({**at, "keys": keys, "values": values})
            np.testing.assert_allclose(out["ret0"].download((2, 16), np.float32), want["ret0"], **close)
            if t == 0:
                first = out["ret1"]
            else:
                # the same memory as the cache that went in, whose handle is now spent
                assert (out["ret1"].alloc is keys.alloc and out["ret1"].offset == keys.offset
                        and out["ret1"].alloc is first.alloc)
                with pytest.raises(gpu.Consumed, match="updated in place"):
                    keys.ptr
                with pytest.raises(gpu.Consumed):
                    keys.download((8, 2, 8), np.float32)
            keys, values = out["ret1"], out["ret2"]
            host_keys, host_values = want["ret1"], want["ret2"]
        np.testing.assert_allclose(keys.download((8, 2, 8), np.float32), host_keys, **close)
        np.testing.assert_allclose(values.download((8, 2, 8), np.float32), host_values, **close)
        assert not host_keys[6:].any() and host_keys[:6].any()          # six rows filled, two as they came
