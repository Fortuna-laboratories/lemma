"""CUDA whose loop carries a float from one iteration to the next.

`float s = 0.0f; for (t...) { s += x[...]; out[...] = s; }` is read as a recurrence
(`core.Scan`): a tensor with a row for every iteration and one more, whose row t is what
`s` held on entry to iteration t. These tests pin that reading against the interpreter,
prove a cumulative sum written that way equal to sums over the first t + 1 rows, and
refuse the loops the rule does not cover and the kernels that compute something else.

The kernels here are written by hand, so they are read and proved on the CPU only.
"""
import os
from pathlib import Path

import numpy as np
import pytest

import lemma as lm
from lemma import clang, core, kernels, llm, prove
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read, Sum
from proposal import supply_agent

needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
T, C, J, B = IVar("t"), IVar("c"), IVar("j"), IVar("b")
N, K = 6, 3


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")          # an accept must derive its claim


def cumsum_spec(n=N, k=K) -> Program:
    """ret[t, c] = x[0, c] + ... + x[t, c]"""
    x = Input("x", (n, k))
    return Program([x], [Def("ret", ("t", "c"), (n, k), Sum("j", IBin("+", T, IConst(1)), Read("x", (J, C))))],
                   ["ret"])


def kernel(body: str, n=N, k=K, head="") -> str:
    return (f"{head}// lemma: launch cumsum grid 1 block {k}\n"
            "__global__ void cumsum(float* ret, const float* x) {\n"
            "    int c = threadIdx.x;\n"
            f"{body}"
            "}\n")


CARRIED = """\
    float s = 0.0f;
    for (int t = 0; t < 6; t++) {
        s += x[t * 3 + c];
        ret[t * 3 + c] = s;
    }
"""


def run(candidate, spec, rng):
    inputs = {i.name: rng.normal(size=i.shape) for i in spec.inputs}
    want, got = core.run(spec, inputs), core.run(candidate, inputs)
    return max(float(np.abs(want[o] - got[o]).max()) for o in spec.outputs)


# -- the reading ----------------------------------------------------------------------------------

def test_a_carried_float_is_read_as_a_recurrence(rng):
    spec = cumsum_spec()
    candidate, plan = kernels.lift(kernel(CARRIED), spec)
    text = candidate.text()
    # seven rows for six iterations: row 0 is what s held before the loop
    assert "def s[v0:7, v1:3] = recur(row 0: 0.0; row v0 + 1: prev[v1] + x[v0, v1])" in text
    assert "def ret[v0:6, v1:3] = s[v0, v1] + x[v0, v1]" in text
    assert run(candidate, spec, rng) < 1e-5
    assert [launch.kernel for launch in plan.launches] == ["cumsum"]


def test_a_store_before_the_update_reads_the_row_on_entry(rng):
    """`out[t] = s; s += x[t];` stores what s held on entry: the sum of the rows before t."""
    before = CARRIED.replace("        s += x[t * 3 + c];\n        ret[t * 3 + c] = s;\n",
                             "        ret[t * 3 + c] = s;\n        s += x[t * 3 + c];\n")
    candidate, _ = kernels.lift(kernel(before), cumsum_spec())
    assert "def ret[v0:6, v1:3] = s[v0, v1]\n" in candidate.text()
    x = rng.normal(size=(N, K))
    got = core.run(candidate, {"x": x})["ret"]
    np.testing.assert_allclose(got, np.cumsum(x, axis=0) - x, rtol=1e-5, atol=1e-5)


def test_after_the_loop_the_float_is_the_last_row(rng):
    """The total after the loop, used by a second loop: row n of the recurrence."""
    body = CARRIED + """\
    for (int t = 0; t < 6; t++) {
        mean[t * 3 + c] = x[t * 3 + c] - s / 6.0f;
    }
"""
    x = Input("x", (N, K))
    spec = Program([x], [Def("ret", ("t", "c"), (N, K), Sum("j", IBin("+", T, IConst(1)), Read("x", (J, C)))),
                         Def("mean", ("t", "c"), (N, K), core.Add(Read("x", (T, C)), core.Neg(core.Mul(
                             Sum("j", N, Read("x", (J, C))), core.Fn("recip", core.Const(6.0))))))],
                   ["ret", "mean"])
    text = ("// lemma: launch cumsum grid 1 block 3\n"
            "__global__ void cumsum(float* ret, float* mean, const float* x) {\n    int c = threadIdx.x;\n" + body + "}\n")
    candidate, _ = kernels.lift(text, spec)
    assert "s[6, v1]" in candidate.text()
    assert run(candidate, spec, rng) < 1e-5


def test_a_running_filter_is_a_recurrence_too(rng):
    """s = 0.5 * s + x[t]: not a sum, still one row from the row before."""
    body = """\
    float s = state[c];
    for (int t = 0; t < 6; t++) {
        s = 0.5f * s + x[t * 3 + c];
        ret[t * 3 + c] = s;
    }
"""
    x, state = Input("x", (N, K)), Input("state", (K,))
    spec = Program([x, state], [Def("ret", ("t", "c"), (N, K), Read("x", (T, C)))], ["ret"])     # only its interface is used
    text = ("// lemma: launch smooth grid 1 block 3\n"
            "__global__ void smooth(float* ret, const float* x, const float* state) {\n    int c = threadIdx.x;\n"
            + body + "}\n")
    candidate, _ = kernels.lift(text, spec)
    assert "recur(row 0: state[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in candidate.text()
    xs, st = rng.normal(size=(N, K)), rng.normal(size=(K,))
    got = core.run(candidate, {"x": xs, "state": st})["ret"]
    s, want = st.copy(), []
    for t in range(N):
        s = 0.5 * s + xs[t]
        want.append(s.copy())
    np.testing.assert_allclose(got, np.array(want), rtol=1e-5, atol=1e-5)


def test_threads_told_apart_by_two_digits_of_their_position(rng):
    """One thread per (sequence, channel), the row in the middle of the store's index: the
    position is taken apart inside the loop, and the recurrence is over both digits."""
    n, k, b = 5, 3, 2
    x = Input("x", (b, n, k))
    spec = Program([x], [Def("ret", ("b", "t", "c"), (b, n, k),
                             Sum("j", IBin("+", T, IConst(1)), Read("x", (B, J, C))))], ["ret"])
    text = ("// lemma: launch cumsum grid 1 block 6\n"
            "__global__ void cumsum(float* ret, const float* x) {\n"
            "    int i = threadIdx.x;\n    int b = i / 3;\n    int c = i % 3;\n"
            "    float s = 0.0f;\n"
            "    for (int t = 0; t < 5; t++) {\n"
            "        s += x[(b * 5 + t) * 3 + c];\n"
            "        ret[(b * 5 + t) * 3 + c] = s;\n"
            "    }\n}\n")
    candidate, _ = kernels.lift(text, spec)
    assert "def s[v0:6, v1:2, v2:3] = recur(row 0: 0.0; row v0 + 1: prev[v1, v2] + x[v1, v0, v2])" in candidate.text()
    assert run(candidate, spec, rng) < 1e-5


def test_a_loop_around_the_loop_gives_the_recurrence_one_more_axis(rng):
    """A total that starts again for each half of the rows: the float is declared inside the
    outer loop, whose counter tells the executions apart like the thread does."""
    body = """\
    for (int h = 0; h < 2; h++) {
        float s = 0.0f;
        for (int t = 0; t < 3; t++) {
            s += x[(h * 3 + t) * 3 + c];
            ret[(h * 3 + t) * 3 + c] = s;
        }
    }
"""
    candidate, _ = kernels.lift(kernel(body), cumsum_spec())
    text = candidate.text()
    assert "def s[v0:4, v1:3, v2:2] = recur(row 0: 0.0; row v0 + 1: prev[v1, v2] + x[v0 + v2 * 3, v1])" in text
    assert "def ret[v0:6, v1:3] = s[v0 % 3, v1, v0 // 3] + x[v0, v1]" in text
    x = rng.normal(size=(N, K))
    want = np.concatenate([np.cumsum(x[:3], axis=0), np.cumsum(x[3:], axis=0)])
    np.testing.assert_allclose(core.run(candidate, {"x": x})["ret"], want, rtol=1e-5, atol=1e-5)


def test_a_loop_that_starts_later_counts_its_iterations_from_zero(rng):
    """for (t = 2; t < 6; t++): four iterations, five rows, and row k is on entry to t = 2 + k."""
    body = """\
    float s = 1.0f;
    for (int t = 2; t < 6; t++) {
        s = s * 0.5f + x[t * 3 + c];
        ret[(t - 2) * 3 + c] = s;
    }
"""
    x = Input("x", (N, K))
    spec = Program([x], [Def("ret", ("t", "c"), (4, K), Read("x", (T, C)))], ["ret"])      # only its interface is used
    candidate, _ = kernels.lift(kernel(body), spec)
    assert "def s[v0:5, v1:3] = recur(row 0: 1.0; row v0 + 1: prev[v1] * 0.5 + x[v0 + 2, v1])" in candidate.text()
    xs = rng.normal(size=(N, K))
    s, want = np.ones(K), []
    for t in range(2, 6):
        s = s * 0.5 + xs[t]
        want.append(s.copy())
    np.testing.assert_allclose(core.run(candidate, {"x": xs})["ret"], np.array(want), rtol=1e-5, atol=1e-5)


def test_a_function_called_in_the_loop_is_read_in_place(rng):
    head = "__device__ float mix(float a, float b) { return 0.5f * a + b; }\n"
    body = CARRIED.replace("s += x[t * 3 + c];", "s = mix(s, x[t * 3 + c]);")
    candidate, _ = kernels.lift(kernel(body, head=head), cumsum_spec())
    assert "recur(row 0: 0.0; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in candidate.text()
    # one that stores, called from the loop: the store is the loop's, at the thread's place
    head = "__device__ void put(float* out, int at, float v) { out[at] = v; }\n"
    body = CARRIED.replace("ret[t * 3 + c] = s;", "put(ret, t * 3 + c, s);")
    candidate, _ = kernels.lift(kernel(body, head=head), cumsum_spec())
    assert "def ret[v0:6, v1:3] = s[v0, v1] + x[v0, v1]" in candidate.text()
    assert run(candidate, cumsum_spec(), rng) < 1e-5


def test_one_iteration_is_executed_as_it_stands(rng):
    spec = cumsum_spec(n=1)
    one = CARRIED.replace("t < 6", "t < 1")
    candidate, _ = kernels.lift(kernel(one, n=1), spec)
    assert "recur" not in candidate.text()
    assert run(candidate, spec, rng) < 1e-6


# -- what the rule does not cover is refused ------------------------------------------------------

NOT_READ = {
    "the bound is set by the thread": (
        ("t < 6", "t < c + 4"), "runs between constants|strides from the thread"),
    "an integer changes in the body": (
        ("    float s = 0.0f;\n", "    float s = 0.0f;\n    int at = 0;\n"),
        ("        ret[t * 3 + c] = s;\n", "        ret[at * 3 + c] = s;\n        at += 1;\n"),
        "the integer at is changed inside a loop"),
    "the float is assigned under a condition on the thread": (
        ("        s += x[t * 3 + c];\n", "        if (c < 2) { s += x[t * 3 + c]; }\n"),
        "assigned inside a loop around stores, or under a condition on the thread"),
    "the float is assigned under a condition on the iteration": (
        ("        s += x[t * 3 + c];\n", "        if (t < 3) { s += x[t * 3 + c]; }\n"),
        "assigned inside a loop around stores, or under a condition on the thread"),
    "two floats whose updates read each other": (
        ("    float s = 0.0f;\n", "    float s = 0.0f;\n    float u = 0.0f;\n"),
        ("        ret[t * 3 + c] = s;\n", "        u = u + s;\n        s = s + u;\n        ret[t * 3 + c] = u;\n"),
        "read each other"),
    "a thread's own array is written in the body": (
        ("    float s = 0.0f;\n", "    float s = 0.0f;\n    float a[2];\n    a[0] = 0.0f;\n    a[1] = 0.0f;\n"),
        ("        ret[t * 3 + c] = s;\n", "        a[0] = s;\n        ret[t * 3 + c] = s + a[1];\n"),
        "a thread's own array is written in straight-line code"),
    "the loop reads the memory it stores": (
        ("        s += x[t * 3 + c];\n", "        s += x[t * 3 + c] + ret[c];\n"),
        "not one tensor written before the last barrier"),
    "a pointer moves in the body": (
        ("    float s = 0.0f;\n", "    float s = 0.0f;\n    const float* p = x;\n"),
        ("        s += x[t * 3 + c];\n", "        s += p[c];\n        p = p + 3;\n"),
        "the pointer p is changed inside a loop or a branch"),
    "the float accumulates in a sum inside the loop": (
        ("        s += x[t * 3 + c];\n", "        for (int j = 0; j < 3; j++) { s += x[t * 3 + j]; }\n"),
        "accumulates across a loop around stores"),
    "the float is declared outside a loop around this one": (
        ("    float s = 0.0f;\n    for (int t = 0; t < 6; t++) {\n        s += x[t * 3 + c];\n        ret[t * 3 + c] = s;\n    }\n",
         "    float s = 0.0f;\n    for (int h = 0; h < 2; h++) {\n        for (int t = 0; t < 3; t++) {\n"
         "            s += x[(h * 3 + t) * 3 + c];\n            ret[(h * 3 + t) * 3 + c] = s;\n        }\n    }\n"),
        "not inside another such loop"),
}


@pytest.mark.parametrize("what", NOT_READ)
def test_a_loop_the_rule_does_not_cover_is_refused(what):
    *edits, why = NOT_READ[what]
    body = CARRIED
    for old, new in edits:
        assert body.count(old) == 1, what
        body = body.replace(old, new)
    with pytest.raises(clang.Reject, match=why):
        kernels.lift(kernel(body), cumsum_spec())


def test_a_barrier_in_the_loop_is_not_this_rule():
    body = ("    __shared__ float tile[3];\n    float s = 0.0f;\n"
            "    for (int t = 0; t < 6; t++) {\n        s = 0.5f * s + x[t * 3 + c];\n        tile[c] = s;\n"
            "        __syncthreads();\n    }\n    ret[c] = s;\n")
    with pytest.raises(clang.Reject):
        kernels.lift(kernel(body), cumsum_spec())


# -- proved, and wrong ones refused ---------------------------------------------------------------

@needs_bend
@pytest.mark.parametrize("n", [2, 3, 6, 40])
def test_a_cumulative_sum_with_a_carried_float_is_proved(n, rng, strict):
    spec = cumsum_spec(n=n)
    candidate, _ = kernels.lift(kernel(CARRIED.replace("t < 6", f"t < {n}"), n=n), spec)
    assert run(candidate, spec, rng) < 1e-4
    r = prove.check(spec, candidate)
    assert r.ok and r.claim, r.reason
    assert "K.Rec{" in r.claim


WRONG = {
    "it starts from one": ("float s = 0.0f;", "float s = 1.0f;"),
    "it adds the row after": ("s += x[t * 3 + c];", "s += x[(t + 1) * 3 + c];"),
    "it adds another channel": ("s += x[t * 3 + c];", "s += x[t * 3 + (c + 1) % 3];"),
    "it adds each row twice": ("s += x[t * 3 + c];", "s += x[t * 3 + c] + x[t * 3 + c];"),
    "it halves what it carries": ("s += x[t * 3 + c];", "s = 0.5f * s + x[t * 3 + c];"),
    "it stores before the update": (
        "        s += x[t * 3 + c];\n        ret[t * 3 + c] = s;\n",
        "        ret[t * 3 + c] = s;\n        s += x[t * 3 + c];\n"),
}


@needs_bend
@pytest.mark.parametrize("what", WRONG)
def test_a_wrong_cumulative_sum_is_refused(what, rng, strict):
    old, new = WRONG[what]
    assert CARRIED.count(old) == 1
    spec = cumsum_spec(n=5) if what == "it adds the row after" else cumsum_spec()
    body = CARRIED.replace(old, new)
    if what == "it adds the row after":
        body = body.replace("t < 6", "t < 5")       # so that every load is in bounds: x has six rows
        spec = Program([Input("x", (6, K))], [Def("ret", ("t", "c"), (5, K),
                       Sum("j", IBin("+", T, IConst(1)), Read("x", (J, C))))], ["ret"])
    try:
        candidate, _ = kernels.lift(kernel(body), spec)
    except clang.Reject:
        return                                      # refused by the reader: also a refusal
    assert run(candidate, spec, rng) > 1e-3
    r = prove.check(spec, candidate)
    assert not r.ok and r.claim is None


@needs_bend
def test_a_refused_carried_loop_is_explained_with_its_recurrence(rng, strict):
    """What the LLM reads after a refusal names the equation that failed and shows the
    recurrence its CUDA was read as, not the IR's own objects."""
    from lemma import verify
    spec = cumsum_spec()
    candidate, _ = kernels.lift(kernel(CARRIED.replace("float s = 0.0f;", "float s = 1.0f;")), spec)
    r = prove.check(spec, candidate)
    assert not r.ok
    said = verify._explain(spec, candidate, r)
    assert said and "Scan(" not in said and "Prev(" not in said
    assert "Your CUDA, as read back:" in said and "where  def " in said and "recur(row 0:" in said


# -- through lm.compile ---------------------------------------------------------------------------

SAVED = Path(__file__).parent.parent / "examples" / "proposals" / "recurrence"


def saved(name: str) -> str:
    """A hand-written kernel of examples/proposals/recurrence, standing in for the reply of an LLM."""
    if os.environ.get("LEMMA_DEVICE") != "cpu":
        raise RuntimeError("CUDA that no LLM wrote is for CPU tests only: it must not reach a GPU")
    return (SAVED / name).read_text()


@needs_bend
def test_compile_proves_a_carried_total_against_the_sums_the_function_writes(rng, monkeypatch, strict):
    """`running.cumsum` writes every total as its own sum over the rows so far. An agent
    submits CUDA that carries the total instead, with the number of rows as a size. It is
    proved at the length of the call, and the same text again at every other length."""
    from examples import running

    compiled = lm.compile(running.cumsum, model="test/model", effort="high")
    monkeypatch.setenv("LEMMA_LLM", "1")
    supply_agent(monkeypatch, lambda _: saved("cumsum_n.cu"))
    x = rng.normal(size=(6, 3))
    rows = compiled(lm.tensor(x))
    assert compiled.status == "verified", compiled.last.detail
    assert "sum[v2:v0 + 1]" in compiled.last.ir.text()                  # the function: a sum for every row
    assert "recur(row 0: 0.0; row v0 + 1: prev[v1] + x[v0, v1])" in compiled.last.candidate.text()
    np.testing.assert_allclose(np.stack([r.numpy() for r in rows]), np.cumsum(x, axis=0), rtol=1e-5, atol=1e-6)

    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setattr(llm, "_run_pi", lambda *a, **k: pytest.fail("the LLM was asked"))
    for n in (1, 2, 3, 40):
        x = rng.normal(size=(n, 3))
        rows = compiled(lm.tensor(x))
        assert compiled.status == "verified", (n, compiled.last.detail)
        assert len(rows) == n
        np.testing.assert_allclose(np.stack([r.numpy() for r in rows]), np.cumsum(x, axis=0), rtol=1e-5, atol=1e-6)


@needs_bend
def test_compile_proves_a_carried_state_against_the_loop_the_function_writes(rng, monkeypatch, strict):
    """`running.smooth` carries its state through a Python loop, which is read as a
    recurrence. An agent submits CUDA that carries it in a float. The two recurrences are
    proved equal row for row, at the length of the call and then at every other length,
    where one iteration carries nothing on either side."""
    from examples import running

    compiled = lm.compile(running.smooth, model="test/model", effort="high")
    monkeypatch.setenv("LEMMA_LLM", "1")
    supply_agent(monkeypatch, lambda _: saved("smooth_n.cu"))

    def check(n):
        x, state = rng.normal(size=(n, 3)), rng.normal(size=(3,))
        rows = compiled(lm.tensor(x), lm.tensor(state))
        assert compiled.status == "verified", (n, compiled.last.detail)
        s, want = state.copy(), []
        for t in range(n):
            s = 0.5 * s + x[t]
            want.append(s.copy())
        np.testing.assert_allclose(np.stack([r.numpy() for r in rows]), np.array(want), rtol=1e-5, atol=1e-6)

    check(4)
    assert "recur(row 0: state[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in compiled.last.ir.text()
    assert "def s[v0:5, v1:3] = recur(row 0: state[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in compiled.last.candidate.text()
    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setattr(llm, "_run_pi", lambda *a, **k: pytest.fail("the LLM was asked"))
    for n in (1, 2, 3, 40):
        check(n)


SMOOTH_WRONG = {
    "it keeps a quarter": ("s = 0.5f * s + x[t * 3 + c];", "s = 0.25f * s + x[t * 3 + c];"),
    "it starts from zero": ("float s = state[c];", "float s = 0.0f;"),
    "it stores before the update": (
        "        s = 0.5f * s + x[t * 3 + c];\n        ret[t * 3 + c] = s;\n",
        "        ret[t * 3 + c] = s;\n        s = 0.5f * s + x[t * 3 + c];\n"),
    "it filters the next row": ("s = 0.5f * s + x[t * 3 + c];", "s = 0.5f * s + x[((t + 1) % n) * 3 + c];"),
}


@needs_bend
@pytest.mark.parametrize("what", SMOOTH_WRONG)
def test_a_wrong_running_filter_is_refused(what, rng, monkeypatch, strict):
    from examples import running

    old, new = SMOOTH_WRONG[what]
    text = saved("smooth_n.cu")
    assert text.count(old) == 1
    compiled = lm.compile(running.smooth, model="test/model", effort="high")
    x, state = lm.tensor(rng.normal(size=(5, 3))), lm.tensor(rng.normal(size=(3,)))
    compiled(x, state)                      # with no CUDA: the loops, and the equations read from them
    spec = compiled.last.ir
    candidate, _ = kernels.lift(text.replace(old, new), spec)
    inputs = compiled.last.inputs({"x": x, "state": state})
    assert not np.allclose(core.run(candidate, inputs)["ret"], core.run(spec, inputs)["ret"], atol=1e-4)
    r = prove.check(spec, candidate)
    assert not r.ok and r.claim is None


# -- other launches -------------------------------------------------------------------------------

LAUNCHES = {
    "several blocks": (8, """\
// lemma: launch cumsum grid 2 block 4
__global__ void cumsum(float* ret, const float* x) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0.0f;
    for (int t = 0; t < 6; t++) {
        s += x[t * 8 + c];
        ret[t * 8 + c] = s;
    }
}
"""),
    "threads past the last channel return first": (5, """\
// lemma: launch cumsum grid 1 block 8
__global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    if (c >= 5) return;
    float s = 0.0f;
    for (int t = 0; t < 6; t++) {
        s += x[t * 5 + c];
        ret[t * 5 + c] = s;
    }
}
"""),
    "the loop is under a condition on the thread": (5, """\
// lemma: launch cumsum grid 1 block 8
__global__ void cumsum(float* ret, const float* x) {
    int c = threadIdx.x;
    if (c < 5) {
        float s = 0.0f;
        for (int t = 0; t < 6; t++) {
            s += x[t * 5 + c];
            ret[t * 5 + c] = s;
        }
    }
}
"""),
    "one thread for each sequence and channel, in several blocks": (None, """\
// lemma: launch cumsum grid 2 block 6
__global__ void cumsum(float* ret, const float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = i / 4;
    int c = i % 4;
    float s = 0.0f;
    for (int t = 0; t < 5; t++) {
        s += x[(b * 5 + t) * 4 + c];
        ret[(t * 3 + b) * 4 + c] = s;
    }
}
"""),
}


@needs_bend
@pytest.mark.parametrize("what", LAUNCHES)
def test_a_carried_total_is_read_and_proved_in_other_launches(what, rng, strict):
    k, text = LAUNCHES[what]
    if k is None:
        # x[b, t, c] for 3 sequences of 5 rows and 4 channels; the totals with the row first
        x = Input("x", (3, 5, 4))
        spec = Program([x], [Def("ret", ("t", "b", "c"), (5, 3, 4),
                                 Sum("j", IBin("+", T, IConst(1)), Read("x", (B, J, C))))], ["ret"])
    else:
        spec = cumsum_spec(k=k)
    candidate, _ = kernels.lift(text, spec)
    assert "recur(row 0: 0.0;" in candidate.text()
    assert run(candidate, spec, rng) < 1e-5
    r = prove.check(spec, candidate)
    assert r.ok and r.claim, r.reason


@needs_bend
@pytest.mark.parametrize("n", [65, 100, 1000])
def test_a_long_carried_total_is_proved_without_the_value_of_its_length(n, rng, strict):
    """Above 64 the claim does not state what the length is: the proof does not use it."""
    spec = cumsum_spec(n=n)
    candidate, _ = kernels.lift(kernel(CARRIED.replace("t < 6", f"t < {n}"), n=n), spec)
    r = prove.check(spec, candidate)
    assert r.ok and r.claim, r.reason
    assert f"lit_{n}" not in r.claim and "lit_1:" in r.claim


def test_a_value_carried_through_shared_memory_is_not_this_rule():
    """The same total kept in `__shared__` memory: read and written with no barrier between."""
    body = ("    __shared__ float acc[3];\n    acc[c] = 0.0f;\n"
            "    for (int t = 0; t < 6; t++) {\n        acc[c] = acc[c] + x[t * 3 + c];\n        ret[t * 3 + c] = acc[c];\n    }\n")
    with pytest.raises(clang.Reject):
        kernels.lift(kernel(body), cumsum_spec())


def test_a_loop_that_carries_a_float_and_stores_nothing_is_read_as_before(rng):
    """Short, it is executed iteration by iteration, as it was."""
    x = Input("x", (N, K))
    spec = Program([x], [Def("ret", ("c",), (K,), Read("x", (IConst(0), C)))], ["ret"])     # only its interface is used
    fold = ("    float s = 0.0f;\n    for (int t = 0; t < 6; t++) {\n        s = 0.5f * s + x[t * 3 + c];\n    }\n"
            "    ret[c] = s;\n")
    candidate, _ = kernels.lift(kernel(fold), spec)
    assert "recur" not in candidate.text()
    xs = rng.normal(size=(N, K))
    s = np.zeros(K)
    for t in range(N):
        s = 0.5 * s + xs[t]
    np.testing.assert_allclose(core.run(candidate, {"x": xs})["ret"], s, rtol=1e-5, atol=1e-5)
    # Long, it is read as a recurrence, of which the float holds the last row.
    long = Program([Input("x", (100, K))], spec.defs, ["ret"])
    candidate, _ = kernels.lift(kernel(fold.replace("t < 6", "t < 100")), long)
    assert "recur(" in candidate.text()
    xs = rng.normal(size=(100, K))
    s = np.zeros(K)
    for t in range(100):
        s = 0.5 * s + xs[t]
    np.testing.assert_allclose(core.run(candidate, {"x": xs})["ret"], s, rtol=1e-5, atol=1e-5)


def test_a_float_carried_beside_another_may_read_it_one_way(rng):
    """A running sum may read a running value the same loop carries, defined before it."""
    body = ("    float s = 0.0f;\n    float u = 0.0f;\n    for (int t = 0; t < 6; t++) {\n"
            "        s += x[t * 3 + c];\n        u = 0.5f * u + s;\n        ret[t * 3 + c] = u;\n    }\n")
    candidate, _ = kernels.lift(kernel(body), cumsum_spec())
    assert candidate.text().count("recur(") == 2
    xs = rng.normal(size=(N, K))
    s, u, want = np.zeros(K), np.zeros(K), []
    for t in range(N):
        s = s + xs[t]
        u = 0.5 * u + s
        want.append(u.copy())
    np.testing.assert_allclose(core.run(candidate, {"x": xs})["ret"], np.array(want), rtol=1e-5, atol=1e-5)


# -- on the GPU ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, n", [("cumsum_n.cu", 7), ("smooth_n.cu", 9)])
def test_the_gpu_runs_a_carried_loop_as_it_was_read(name, n, monkeypatch, rng):
    """The CUDA runs as it is written, so the launcher has nothing new to do for a
    recurrence. Still: what the device computes is what the reader's equations give. The
    hand-written text goes straight to the launcher, never through `lm.compile`."""
    from lemma import gpu

    if not gpu.available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("LEMMA_DTYPE", "float32")
    text = (SAVED / name).read_text()
    x = Input("x", (n, K))
    inputs = [x] if name.startswith("cumsum") else [x, Input("state", (K,))]
    spec = Program(inputs, [Def("ret", ("t", "c"), (n, K), Read("x", (T, C)))], ["ret"])      # only its interface is used
    candidate, plan = kernels.lift(text, spec)
    assert "recur(" in candidate.text() and plan.launches[0].args[-1] == n
    data = {i.name: rng.normal(size=i.shape).astype(np.float32) for i in inputs}
    if name.startswith("cumsum"):
        want = np.cumsum(data["x"], axis=0)
    else:
        s, rows = data["state"].copy(), []
        for t in range(n):
            s = np.float32(0.5) * s + data["x"][t]
            rows.append(s.copy())
        want = np.array(rows)
    program = gpu.GpuProgram(text, candidate, plan=plan)
    np.testing.assert_allclose(program(data)["ret"].reshape(n, K), want, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(program.resident(data)["ret"].download((n, K), np.float32), want, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(core.run(candidate, data)["ret"], want, rtol=2e-5, atol=2e-6)
