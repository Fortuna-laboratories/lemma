"""bend/Grad.bend: the reverse rules, proved once for every expression.

`reverse` says that pushing a seed down any expression by the rules of
`grad.adjoints` gives the seed times the expression's derivative; `scatter`
is the rule of `grad._contribution` for one axis. Here Bend checks the file,
and refuses it when any one rule of `back` is written wrong.
"""
import shutil
from pathlib import Path

import pytest

from lemma import prove

from conftest import HAVE_BEND

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="needs Bend")

BEND = Path(prove.HERE) / "bend"
LIBRARIES = ("Prelude.bend", "Kernel.bend", "Lemmas.bend", "GradLemmas.bend")
MODEL = "~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~half, ~look, ~dlook, ~h"
VALUE = "K.eval(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, ~look, {}, env)"


def checks(tmp_path, text) -> bool:
    for name in LIBRARIES:
        shutil.copy(BEND / name, tmp_path)
    (tmp_path / "Grad.bend").write_text(text)
    ok, _ = prove._bend(str(tmp_path), "Grad.bend", 300)
    return ok


def test_the_reverse_rules_are_proved(tmp_path):
    text = (BEND / "Grad.bend").read_text()
    assert "law reverse:" in text and "law scatter:" in text
    assert checks(tmp_path, text)


WRONG = {
    "a read keeps its seed": ("mul(seed, h(id,", "mul(neg(seed), h(id,"),
    "a sum passes the seed to both terms":
        (f"case K.Add{{a, b}}: add(back({MODEL}, a, seed, env)", f"case K.Add{{a, b}}: add(back({MODEL}, a, neg(seed), env)"),
    "a product scales the seed by the other factor":
        (f"add(back({MODEL}, a, mul(seed, {VALUE.format('b')}), env)", f"add(back({MODEL}, a, mul(seed, {VALUE.format('a')}), env)"),
    "a negation negates the seed": (f"back({MODEL}, a, neg(seed), env)", f"back({MODEL}, a, seed, env)"),
    "a function scales the seed by its slope":
        (f"mul(seed, slope(~R, ~mul, ~neg, ~fn, ~c, ~half, code, {VALUE.format('a')}))", "seed"),
    "a reduction adds up its terms": (f"~(+v => back({MODEL}, body, seed, v <> env))", f"~(+v => back({MODEL}, body, neg(seed), v <> env))"),
    "a choice sends the seed to the branch taken": ("seed, c(0n))", "c(0n), seed)"),
}


@pytest.mark.parametrize("rule", WRONG)
def test_a_wrong_reverse_rule_does_not_check(tmp_path, rule):
    text = (BEND / "Grad.bend").read_text()
    start, end = text.index("def back("), text.index("law mul_swap:")
    before, after = WRONG[rule]
    assert before in text[start:end]
    assert not checks(tmp_path, text[:start] + text[start:end].replace(before, after, 1) + text[end:])


def test_grad_py_computes_what_the_theorem_is_about():
    """On sample expressions using every node and table row, the seeds `grad.adjoints` hands
    to the reads and the derivative `gradcheck._tangent` builds are, by computation alone,
    `back` and `tangent` of Grad.bend."""
    from lemma import gradproof

    result = gradproof.conforms()
    assert result.ok, result.output
    assert result.certificate.count("{==}") == 2 * len(gradproof.samples())


@pytest.mark.parametrize("kind", ["add", "mul", "neg", "fn", "sum", "select"])
def test_a_python_rule_that_differs_from_the_theorem_is_caught(monkeypatch, kind):
    from lemma import grad, gradproof
    from test_gradproof import mutant

    monkeypatch.setattr(grad, "adjoints", mutant(kind))
    assert not gradproof.conforms().ok


@pytest.mark.parametrize("name", ["exp", "log", "recip", "sqrt", "relu"])
def test_a_python_table_row_that_differs_from_the_theorem_is_caught(monkeypatch, name):
    from lemma import core, grad, gradproof

    table = grad._dfn
    monkeypatch.setattr(grad, "_dfn", lambda n, x: core.Fn("exp", core.Neg(x)) if n == name else table(n, x))
    assert not gradproof.conforms().ok
