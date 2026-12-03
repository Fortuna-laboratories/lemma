"""The laws of the structured gate, for row loops.

An accept means Bend derived `loop_claim.claim(spec, cand)`: the two programs,
as `bend/Loop.bend` data, return the same rows for every input length. Each test
pins one law. Pairs outside the fragment go to the symbolic evaluator, which
derives no claim; the last tests pin what that route must refuse.
"""
import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from proposal import supply_rewrite
import lemma as lm
from examples import rolling_sum
from lemma import control, control_frontend, loop_claim, nn, prove, relational, structured_proposal
from lemma.source import Unsupported
from conftest import HAVE_BEND, close

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")
BEND = Path(prove.HERE) / "bend"
PROPOSAL = json.loads((Path(__file__).parents[1] / "examples/proposals/rolling_sum_loop.json").read_text())


def reference():
    return control_frontend.capture(rolling_sum.replay, {"x": lm.zeros(1, 5, 3)}, ()).program


def proposal(**changes):
    data = json.loads(json.dumps(PROPOSAL))
    for key, (old, new) in changes.items():
        if key == "hint":
            data["invariant"]["total"]["value"] = new
        else:
            assert old in data["body"]
            data["body"] = data["body"].replace(old, new)
    return structured_proposal.decode(reference(), json.dumps(data))


def program(text):
    shell = control.Program((control.Function("f", ("x",), ()),))
    body = tuple(map(structured_proposal.Reader(shell).stmt, ast.parse(text).body))
    return control.Program((control.Function("f", ("x",), body),))


DEFECTS = {
    "update": dict(body=("total - x[:, j - 3]", "total + x[:, j - 3]")),
    "initial": dict(body=("x[:, :3].sum(1)", "x[:, :2].sum(1)")),
    "range": dict(body=("range(3, x.shape[1])", "range(3, x.shape[1] - 1)")),
    "late": dict(body=("+ x[:, j]", "+ x[:, j - 1]")),
}


# -- the claim ---------------------------------------------------------------------------------

def test_the_claim_is_a_function_of_the_two_programs():
    spec = reference()
    cand, hints = proposal()
    c = loop_claim.claim(spec, cand)
    assert "L.Push{0n, L.Win{L.Down{3n}, 3n}, L.Stop{}}" in c.text      # the reference body, node for node
    assert "L.Add{L.Sub{L.Get{0n}, L.Row{L.Down{3n}}}, L.Row{L.Up{0n}}}" in c.text
    assert "L.run(~V, ~add, ~neg, ~zero, ~row, progA(), n) == L.run(~V, ~add, ~neg, ~zero, ~row, progB(), n)" in c.text
    assert "for +n: Nat" in c.text
    assert loop_claim.claim(spec, cand).text == c.text
    # A different candidate is a different claim.
    assert loop_claim.claim(spec, proposal(**DEFECTS["update"])[0]).text != c.text


@needs_bend
def test_an_accept_is_bends_derivation_of_the_claim(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec = reference()
    cand, hints = proposal()
    r = prove.check(spec, cand, invariant=hints)
    assert r.ok and r.claim == loop_claim.claim(spec, cand).text and r.laws == ["same"]
    replay = prove.check(spec, cand, proof=r.certificate, invariant=hints)
    assert replay.ok and replay.claim == r.claim
    # Hints are not part of the statement: a wrong or missing one changes the search, never the claim.
    for other in ({"align": ["end", "j"], "invariant": hints["invariant"]},
                  {**hints, "align": {"reference": {"loop": "end", "peel": 0}, "candidate": {"loop": "j", "peel": 0}}}):
        again = prove.check(spec, cand, invariant=other)
        assert again.ok and again.claim == r.claim
    wrong, _ = proposal(hint=(None, "x[:, i:i+2].sum(1)"))
    assert not prove.check(spec, wrong, invariant=_).ok           # no derivation, and strict refuses the rest


@needs_bend
@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_an_inequivalent_candidate_cannot_derive_the_claim(defect, monkeypatch):
    spec = reference()
    good, hints = proposal()
    proof = prove.check(spec, good, invariant=hints).certificate
    cand, bad_hints = proposal(**DEFECTS[defect])
    x = lm.tensor(np.arange(1.0, 13.0).reshape(1, 6, 2))
    want, got = (control.run(control.lower(p), (x,), {}) for p in (spec, cand))
    assert len(want) != len(got) or any(not np.allclose(a.numpy(), b.numpy()) for a, b in zip(want, got))
    # The proof of the good pair does not prove this one: the claim is another statement.
    replay = prove.check(spec, cand, proof=proof, invariant=bad_hints)
    assert not replay.ok and replay.claim is None and replay.reason == "bend rejected the derivation of the claim"
    r = prove.check(spec, cand, invariant=bad_hints)
    assert not r.ok and r.claim is None


@needs_bend
@pytest.mark.parametrize("tamper", ["open goal", "unsafe", "no proof", "short case", "foreign import"])
def test_a_proof_that_does_not_prove_is_refused(tamper):
    spec = reference()
    cand, hints = proposal()
    proof = prove.check(spec, cand, invariant=hints).certificate
    broken = {
        "open goal": proof.replace("def exit", "def stray() -> Nat:\n  ?TODO\n\ndef exit", 1),
        "unsafe": proof.replace("def exit", "@unsafe def spin(x: Nat) -> Empty:\n  spin(x)\n\ndef exit", 1),
        "no proof": proof[:proof.index("def C.same")],
        "short case": proof.replace("    case 2n: {==}\n", "", 1),
        "foreign import": proof.replace("import Base\n", "import Base\nimport ./Other.bend as O\n", 1),
    }[tamper]
    assert broken != proof
    r = prove.check(spec, cand, proof=broken, invariant=hints)
    assert not r.ok and r.claim is None


@needs_bend
def test_the_induction_law_and_the_lemmas_are_proved_once():
    loop = (BEND / "Loop.bend").read_text()
    assert "law align:" in loop and "def align(" in loop and "@unsafe" not in loop and "?" not in loop.split("# The law.")[1]
    ok, text = prove._bend(BEND, "LoopLemmas.bend", 60)     # imports Loop.bend
    assert ok, text


# -- the printer: faithful, or refused ---------------------------------------------------------

ROWV = (3, 10, 200, 4000, 50000, 600000, 7, 80, 900)
SEMANTICS = """import Base
import ./Loop.bend as L
import ./PROGS.bend as C

def rowv(i: Nat) -> U32:
  match i:
{rows}
    case {last}n+rest: 0

def neg32(x: U32) -> U32:
  (0 - x : U32)

def add32(x: U32, y: U32) -> U32:
  (x + y : U32)

def out(p: L.Prog, +n: Nat) -> L.Hist<U32>:
  L.run(~U32, ~add32, ~neg32, ~0, ~rowv, p, n)

def main() -> List<L.Hist<U32>>:
  [{runs}]
"""
EXERCISE = """out = []
head = x[:, :2].sum(1)
tail = x[:, 1:4].sum(1)
if x.shape[1] >= 2:
    out.append(head - x[:, 1])
    head = head + x[:, 0:2].sum(1)
else:
    out.append(tail - head)
for j in range(1, x.shape[1] - 1):
    out.append(x[:, j - 1:j + 2].sum(1) + head - x[:, j + 1])
    head = -x[:, j] - tail
return tuple(out)
"""
WINDOWS = """out = []
for i in range(x.shape[1] - 3 + 1):
    out.append(x[:, i:i+3].sum(1))
return tuple(out)
"""
RUNNING = """rows = []
total = x[:, :2].sum(1)
for j in range(1 + x.shape[1] - 3):
    total = total + x[:, j+2]
    rows.append(total)
    total = total - x[:, j]
return tuple(rows)
"""
PEELED = """out = []
if x.shape[1] > 0:
    out.append(x[:, 0])
for j in range(1, x.shape[1]):
    out.append(x[:, j])
return tuple(out)
"""


def _elements(text):
    """Split Bend's printed list of histories at the top level."""
    text = text.strip()
    assert text.startswith("[") and text.endswith("]"), text
    depth, start, out = 0, 1, []
    for i, ch in enumerate(text[1:-1], 1):
        depth += ch == "{"
        depth -= ch == "}"
        if ch == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    return out + [text[start:-1]]


@needs_bend
def test_the_printed_programs_mean_what_the_interpreter_computes(tmp_path):
    """Run Loop.run on a concrete model (integers mod 2^32) and the reference interpreter on the
    same rows, for every length 0..5. This is the check on the printer and on Loop.bend's definitions."""
    spec = reference()
    pairs = [(spec, proposal()[0]), (program(EXERCISE), program(PEELED)), (program(WINDOWS), program(RUNNING))]
    for k, (a, b) in enumerate(pairs):
        directory = tmp_path / str(k)
        directory.mkdir()
        shutil.copy(BEND / "Loop.bend", directory)
        claim = loop_claim.claim(a, b).text
        (directory / "PROGS.bend").write_text(claim[:claim.index("law same:")])
        runs = ", ".join(f"out(C.prog{side}(), {n}n)" for side in "AB" for n in range(6))
        rows = "\n".join(f"    case {i}n: {v}" for i, v in enumerate(ROWV))
        (directory / "RUN.bend").write_text(SEMANTICS.format(rows=rows, last=len(ROWV), runs=runs))
        result = subprocess.run([prove.bend_binary(), "RUN.bend"], cwd=directory, capture_output=True, text=True, timeout=120)
        printed = _elements(result.stdout.strip().splitlines()[-1])
        assert len(printed) == 12, result.stdout + result.stderr
        for i, (side, n) in enumerate((p, n) for p in (a, b) for n in range(6)):
            x = lm.tensor(np.array(ROWV[:n], dtype=float).reshape(1, n, 1))
            want = [int(round(t.numpy().item())) % 2 ** 32 for t in control.run(control.lower(side), (x,), {})]
            assert [int(v) for v in re.findall(r"\d+", printed[i])] == want, (k, i, printed[i], want)


def _random_program(rng):
    """A program from a grammar wider than the fragment: most positions are unchecked guesses."""
    lo = int(rng.choice([0, 0, 1, 2, 3]))
    end = str(rng.choice(["x.shape[1]", "x.shape[1]", "x.shape[1] - 1", "x.shape[1] - 2", "x.shape[1] + 1",
                          "x.shape[1] - 3 + 1", "1 + x.shape[1] - 2"]))
    tensors = []

    def position(inside):
        if inside and rng.random() < 0.75:
            c = int(rng.integers(0, 4))
            return str(rng.choice(["j", f"j + {c}", f"j - {c}", f"{c} + j"]))
        return str(int(rng.integers(0, 4)))

    def atom(inside):
        kind = rng.random()
        if kind < 0.2 and tensors:
            return str(rng.choice(tensors))
        if kind < 0.6:
            return f"x[:, {position(inside)}]"
        if inside and rng.random() < 0.7:
            def end():
                c = int(rng.integers(-3, 4))
                return "j" if c == 0 and rng.random() < 0.5 else f"j + {c}" if c >= 0 else f"j - {-c}"
            return f"x[:, {end()}:{end()}].sum(1)"
        a, b = int(rng.integers(0, 4)), int(rng.integers(0, 5))
        return f"x[:, {a}:{b}].sum(1)" if rng.random() < 0.8 else f"x[:, :{b}].sum(1)"

    def expr(inside):
        e = atom(inside)
        for _ in range(int(rng.integers(0, 3))):
            e = f"{e} {rng.choice(['+', '-'])} {atom(inside)}"
        return f"-({e})" if rng.random() < 0.15 else e

    def statement(inside, indent):
        if rng.random() < 0.55:
            return [f"{indent}out.append({expr(inside)})"]
        name = str(rng.choice(["s", "t"]))
        line = f"{indent}{name} = {expr(inside)}"
        if name not in tensors:
            tensors.append(name)
        return [line]

    lines = ["out = []"]
    for _ in range(int(rng.integers(0, 3))):
        if rng.random() < 0.5:
            op, k = str(rng.choice([">", ">=", "<", "<=", "==", "!="])), int(rng.integers(0, 4))
            lines.append(f"if x.shape[1] {op} {k}:")
            lines += statement(False, "    ")
            if rng.random() < 0.6:
                lines.append("else:")
                lines += statement(False, "    ")
        else:
            lines += statement(False, "")
    lines.append(f"for j in range({lo}, {end}):" if lo or rng.random() < 0.5 else f"for j in range({end}):")
    for _ in range(int(rng.integers(1, 4))):
        lines += statement(True, "    ")
    lines.append("return tuple(out)")
    return "\n".join(lines) + "\n"


def _values(p, n):
    x = lm.tensor(np.array(ROWV[:n], dtype=float).reshape(1, n, 1))
    return [int(round(t.numpy().item())) % 2 ** 32 for t in control.run(control.lower(p), (x,), {})]


@needs_bend
def test_whatever_the_printer_accepts_runs_and_means_the_same(tmp_path):
    """The printer is trusted, so test it by generation. Of 8000 random programs, every one it
    prints must run in the reference interpreter for every length 0..8 without raising, and a
    sample must compute in Loop.run exactly what the interpreter computes."""
    rng = np.random.default_rng(20261202)
    accepted, refused = [], 0
    for _ in range(8000):
        try:
            p = program(_random_program(rng))
        except SyntaxError:
            continue
        try:
            loop_claim.read(p)
        except Unsupported:
            refused += 1
            continue
        accepted.append((p, [_values(p, n) for n in range(9)]))       # raises here: a printer hole
    assert len(accepted) >= 150 and refused >= 150, (len(accepted), refused)
    # Accepting must not be explained by never looping, never branching, or never clamping.
    printed = [loop_claim.claim(p, p).text for p, _ in accepted]
    for node in ("L.If{", "L.Clamp{", "L.Win{L.Down{", "L.Win{L.Up{", "L.Win{L.At{", "L.Row{L.At{", "L.Get{", "L.Neg{"):
        assert sum(node in text for text in printed) >= 5, node
    assert sum(any(v for v in values) for _, values in accepted) >= 100

    sample = list(range(0, len(accepted), max(1, len(accepted) // 60)))[:60]
    shutil.copy(BEND / "Loop.bend", tmp_path)
    progs = ["import Base", "import ./Loop.bend as L", ""]
    for i in sample:
        text = printed[i][printed[i].index("def preA"):printed[i].index("# candidate")]
        progs.append(re.sub(r"\b(pre|body|prog)A\b", lambda m: f"{m[1]}{i}", text))
    (tmp_path / "PROGS.bend").write_text("\n".join(progs))
    runs = ", ".join(f"out(C.prog{i}(), {n}n)" for i in sample for n in range(9))
    rows = "\n".join(f"    case {i}n: {v}" for i, v in enumerate(ROWV))
    (tmp_path / "RUN.bend").write_text(SEMANTICS.format(rows=rows, last=len(ROWV), runs=runs))
    result = subprocess.run([prove.bend_binary(), "RUN.bend"], cwd=tmp_path, capture_output=True, text=True, timeout=300)
    out = _elements(result.stdout.strip().splitlines()[-1])
    assert len(out) == 9 * len(sample), result.stdout[-2000:] + result.stderr[-2000:]
    for k, (i, n) in enumerate((i, n) for i in sample for n in range(9)):
        assert [int(v) for v in re.findall(r"\d+", out[k])] == accepted[i][1][n], (i, n, printed[i])


@pytest.mark.parametrize("body", [
    "out = []\nfor j in range(x.shape[1]):\n    out.append(x[:, j + 1])\nreturn tuple(out)",          # past the end
    "out = []\nfor j in range(x.shape[1]):\n    out.append(x[:, j - 1])\nreturn tuple(out)",          # wraps in Python
    "out = []\nfor j in range(x.shape[1] + 1):\n    out.append(x[:, j])\nreturn tuple(out)",          # raises on the last
    "out = []\nout.append(x[:, 0])\nfor j in range(x.shape[1]):\n    out.append(x[:, j])\nreturn tuple(out)",   # N may be 0
    "out = []\nif x.shape[1] > 1:\n    out.append(x[:, 2])\nfor j in range(x.shape[1]):\n    out.append(x[:, j])\nreturn tuple(out)",
    "out = []\nfor j in range(x.shape[1]):\n    out.append(x[:, j:j + 2].sum(1))\nreturn tuple(out)",  # window clamps at the end
    "out = []\nfor j in range(x.shape[1]):\n    out.append(t)\n    t = x[:, j]\nreturn tuple(out)",     # read before assignment
    "out = []\nif x.shape[1] > 0:\n    t = x[:, 0]\nfor j in range(x.shape[1]):\n    out.append(t)\nreturn tuple(out)",
    "p = []\nq = p\nfor j in range(x.shape[1]):\n    p.append(x[:, j])\nreturn tuple(q)",              # a second name for a list
    "p = []\nq = []\nfor j in range(x.shape[1]):\n    p.append(x[:, j])\n    q = p\nreturn tuple(q)",
    "p = []\nfor j in range(x.shape[1]):\n    p.append(x[:, j])\n    p = []\nreturn tuple(p)",          # history rebound
    "p = []\nfor j in range(x.shape[1]):\n    p.append(x[:, j])\nreturn (*p, *p)",                    # not `tuple(history)`
    "p = []\nfor j in range(x.shape[1]):\n    p.append(x[:, j])\nreturn tuple(p[:0])",
    "p = []\nfor j in range(x.shape[1]):\n    p.append(x[:, j] + j)\nreturn tuple(p)",                # an integer is not a tensor
    "p = []\nfor j in range(x.shape[1]):\n    p.append(x[:, j].sum(1))\nreturn tuple(p)",             # another shape
    "p = []\nfor j in range(x.shape[1]):\n    p.append(x[:, :, j])\nreturn tuple(p)",
    "p = []\nfor j in range(x.shape[1]):\n    j = 0\n    p.append(x[:, j])\nreturn tuple(p)",          # the loop variable rebound
    "p = []\nfor j in range(x.shape[1]):\n    x = x\n    p.append(x[:, j])\nreturn tuple(p)",
    "p = []\nfor j in range(x.shape[1]):\n    for k in range(1):\n        p.append(x[:, j])\nreturn tuple(p)",
])
def test_what_the_language_cannot_mean_is_refused(body):
    good = program(PEELED)
    with pytest.raises(Unsupported):
        loop_claim.claim(good, program(body))
    with pytest.raises(Unsupported):
        loop_claim.claim(program(body), good)


def test_calls_captures_and_true_for_one_are_refused():
    good = program(PEELED)
    fn = good.functions[0]
    loop = fn.body[-2]
    row = loop.body[0].value.args[1]
    one = control.Expr("literal", arg=1)

    def with_row(e):
        push = control.Bind("out", control.Expr("append", (control.Expr("local", arg="out"), e)))
        return control.Program((control.Function("f", ("x",), (*fn.body[:-2], control.Fold(loop.target, loop.iterable, (push,), ()),
                                                              fn.body[-1])), fn))

    loop_claim.claim(good, with_row(row))
    for e in (control.Expr("call", (row,), 1),                                   # a helper
              control.Expr("add", (row, control.Expr("capture", arg="w"))),       # a captured tensor
              control.Expr("linear", (row, control.Expr("capture", arg="w"))),
              control.Expr("add", (row, row), "kw"),
              control.Expr("index", (control.Expr("local", arg="x"),             # x[:, True]: True == 1 in Python
                                     control.Expr("pack", (loop_claim._FULL, control.Expr("literal", arg=True))))),
              control.Expr("sum", (control.Expr("index", (control.Expr("local", arg="x"), control.Expr("pack", (
                  loop_claim._FULL, control.Expr("slice", (control.Expr("literal", arg=0), one, loop_claim._NONE)))))),
                  control.Expr("literal", arg=True)), ())):
        with pytest.raises(Unsupported):
            loop_claim.claim(good, with_row(e))
    with pytest.raises(Unsupported):                                             # different entry parameters
        loop_claim.claim(good, control.Program((control.Function("f", ("x", "y"), fn.body),)))


@needs_bend
def test_a_range_end_with_several_offsets_and_a_carried_total(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    a, b = program(WINDOWS), program(RUNNING)
    hints = {"align": ["i", "j"], "invariant": {"total": {"value": "x[:, i:i+2].sum(1)"}, "rows": {"history": "out"}}}
    r = prove.check(a, b, invariant=hints)
    assert r.ok and r.claim == loop_claim.claim(a, b).text and "L.Prog{preA(), 0n, 1n, 3n, bodyA(), 0n}" in r.claim
    # One row too many: a different claim, which the same hints cannot derive.
    assert not prove.check(a, program(RUNNING.replace("- 3", "- 2")), invariant=hints).ok


# -- through the compiler ----------------------------------------------------------------------

@needs_bend
def test_rolling_sum_compiles_under_strict(monkeypatch, rng):
    supply_rewrite(monkeypatch, lambda ir: json.dumps(PROPOSAL))
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    monkeypatch.setenv("LEMMA_LLM", "1")
    monkeypatch.setenv("LEMMA_STRICT", "1")
    compiled = lm.compile(rolling_sum.replay, model="test/model", effort="high")
    for n in (0, 1, 2, 3, 4, 11):
        x = lm.tensor(rng.normal(size=(2, n, 3)))
        got = compiled(x)
        assert compiled.last.relational_candidate is not None and compiled.status == "verified", compiled.last.detail
        for a, b in zip(got, rolling_sum.replay(x), strict=True):
            close(a, b.numpy())
    directory = Path(compiled.last.dir)
    candidate, _ = structured_proposal.decode(compiled.spec, json.dumps(PROPOSAL))
    assert (directory / "CLAIM.bend").read_text() == loop_claim.claim(compiled.spec, candidate).text
    # The saved files replay on their own.
    result = subprocess.run([prove.bend_binary(), "Equivalence.bend", "--check-only"], cwd=directory,
                            capture_output=True, text=True, timeout=120)
    assert "ALL PROOFS CHECK" in result.stdout, result.stdout + result.stderr


# -- the route that derives no claim -----------------------------------------------------------

def observe(rows):
    for row in rows:
        return row.sum(-1, keepdim=True)
    return sum((), rows)


def hold(rows):
    for row in rows:
        return row
    return sum((), (rows,))


def peek(box):
    for row in box[0]:
        return row.sum(-1, keepdim=True)
    return sum((), box[0])


def bad(rows):
    for row in rows:
        keep = row
    return rows[0].sum(-1, keepdim=True)


def pair(a, rows):
    return (a + a, bad(rows))


def aliasing(x):
    p = []
    q = []
    out = []
    view = observe(p)
    for i in range(x.shape[1]):
        p.append(x[:, i])
        q.append(x[:, i] + x[:, i])
        out.append(observe(view))
    return (*out, *p, *q)


def container(x):
    p = []
    q = []
    out = []
    view = hold(p)
    for i in range(x.shape[1]):
        p.append(x[:, i])
        q.append(x[:, i] + x[:, i])
        out.append(peek(view))
    return (*out, *p, *q)


def partial(x):
    p = []
    out = []
    for i in range(x.shape[1]):
        p.append(x[:, i])
        out.append(pair(x[:, i], p)[0])
    return (*out, *p)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(4, 3)

    def apply(self, row):
        return self.w(row)


def shaped(x, layer):
    out = []
    for i in range(x.shape[1]):
        out.append(layer.apply(x[:, i]))
    return tuple(out)


def _outcome(p, args, cells):
    try:
        return [t.numpy().tolist() for t in control.run(control.lower(p), args, cells)]
    except Exception as e:      # the candidate may raise where the reference returns
        return type(e).__name__


COUNTEREXAMPLES = {
    # a helper returns its list argument: two aliases, modelled by their contents, look equal
    "alias": (aliasing, "p = []\nq = []\nout = []\nview = observe(q)\nfor i in range(x.shape[1]):\n"
              "    p.append(x[:, i])\n    q.append(x[:, i] + x[:, i])\n    out.append(observe(view))\n"
              "return (*out, *p, *q)\n", {n: {"history": n} for n in ("p", "q", "out")}, [[[2.0]]]),
    # a helper returns a new tuple that holds its list argument
    "container": (container, "p = []\nq = []\nout = []\nview = hold(q)\nfor i in range(x.shape[1]):\n"
                  "    p.append(x[:, i])\n    q.append(x[:, i] + x[:, i])\n    out.append(peek(view))\n"
                  "return (*out, *p, *q)\n", {n: {"history": n} for n in ("p", "q", "out")}, [[[2.0]]]),
    # a helper that raises on an empty list, its failure dropped by projecting the other component
    "partial": (partial, "p = []\nout = []\nfor i in range(x.shape[1]):\n    out.append(pair(x[:, i], p)[0])\n"
                "    p.append(x[:, i])\nreturn (*out, *p)\n", {"p": {"history": "p"}, "out": {"history": "out"}},
                [[[2.0], [3.0]]]),
    # an ill-shaped operation whose result is dropped
    "shape": (shaped, "out = []\njunk = []\nfor i in range(x.shape[1]):\n    y = apply(x[:, i])\n    out.append(y)\n"
              "    junk.append(apply(y))\nreturn (*out, *junk[:0])\n",
              {"out": {"history": "out"}, "junk": {"map": "apply(apply(row))"}}, [[[1.0, 2.0, 3.0, 4.0]]]),
}


@needs_bend
@pytest.mark.parametrize("name", sorted(COUNTEREXAMPLES))
def test_known_inequivalent_pairs_are_refused_by_default(name, monkeypatch):
    """Four pairs the symbolic evaluator used to accept. Each has different outputs, or a candidate
    that raises where the reference returns. None is a row loop, so none can derive a claim."""
    from lemma import compiler

    monkeypatch.delenv("LEMMA_STRICT", raising=False)
    fn, body, invariant, data = COUNTEREXAMPLES[name]
    x = lm.tensor(data)
    bound = {"x": x, "layer": Layer()} if name == "shape" else {"x": x}
    found = compiler.discover(fn, bound)[0] if name == "shape" else ()
    spec, cells = control_frontend.capture(fn, bound, found).program, dict(found)
    cand, hints = structured_proposal.decode(spec, json.dumps({"body": body, "align": ["i", "i"], "invariant": invariant}))
    args = tuple(bound.values())
    assert _outcome(spec, args, cells) != _outcome(cand, args, cells)
    with pytest.raises(Unsupported):
        loop_claim.claim(spec, cand)
    r = prove.check(spec, cand, invariant=hints)
    assert not r.ok and r.claim is None, r.reason


@pytest.mark.parametrize(("body", "why"), [
    ("out = []\nfor j in range(x.shape[1]):\n    t = x[:, j] + x[:, j]\n    out.append(x[:, j])\nreturn tuple(out)", "never reads"),
    ("out = []\nfor j in range(x.shape[1]):\n    out.append((x[:, j], x[:, j] + x[:, j])[0])\nreturn tuple(out)", "drops the rest"),
    ("out = []\njunk = []\nfor j in range(x.shape[1]):\n    out.append(x[:, j])\n    junk.append(x[:, j])\nreturn tuple(out)",
     "never returns"),
    ("out = []\njunk = []\nfor j in range(x.shape[1]):\n    out.append(x[:, j])\n    junk.append(x[:, j])\nreturn (*out, *junk[:0])",
     "never returns"),
])
def test_the_legacy_screen_refuses_every_dropped_value(body, why):
    assert why in relational.screen(program(body))
    assert relational.screen(program(PEELED)) is None
    cache = "c = []\nout = []\nfor j in range(x.shape[1]):\n    c.append(x[:, j])\n    out.append(c[-1])\nreturn tuple(out)"
    assert relational.screen(program(cache)) is None             # every row is read as the newest one
