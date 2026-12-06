"""The flat gate's laws.

An accept means Bend derived `prove.claim(spec, cand)`: the two programs, as
Kernel.bend data, compute the same outputs. These tests pin that the claim
depends on the programs alone, that nothing is accepted without it, and that
the unsound accepts found by auditing the previous gate are refused.
"""
import shutil
import subprocess

import numpy as np
import pytest

from lemma import control, control_frontend, core, glue, pointwise, prove, structured_proposal
from lemma.core import (Add, Const, Def, Fn, IBin, IConst, Input, IVar, Max, Mul, Neg, Program, Read, Select,
                        Sum)

needs_bend = pytest.mark.skipif(prove.bend_binary() is None, reason="bend is not installed")
I, J = IVar("i"), IVar("j")


def program(*defs, inputs=(Input("x", (3, 4)),), outputs=("y",)):
    return Program(list(inputs), list(defs), list(outputs))


def row_sum(body):
    return Sum("j", 4, body)


X = Read("x", (I, J))
SPEC = program(Def("s", ("i",), (3,), row_sum(X)),
               Def("y", ("i",), (3,), Add(Read("s", (I,)), row_sum(Mul(X, Const(2.0))))))
# The private tensor inlined, and a product commuted under the sum.
CAND = program(Def("y", ("i",), (3,), Add(row_sum(X), row_sum(Mul(Const(2.0), X)))))
# One term dropped.
WRONG = program(Def("y", ("i",), (3,), row_sum(Mul(Const(2.0), X))))


def same_outputs(a, b, **inputs):
    ra, rb = core.run(a, inputs), core.run(b, inputs)
    return all(np.allclose(ra[n], rb[n]) for n in a.outputs)


# -- Kernel.bend ----------------------------------------------------------------------------------

@needs_bend
def test_the_kernel_laws_are_proved(tmp_path):
    """Extensionality, prefix independence and the DAG theorem hold for every program."""
    for name in ("Prelude.bend", "Kernel.bend"):
        shutil.copy(f"{prove.HERE}/bend/{name}", tmp_path)
    r = subprocess.run([prove.bend_binary(), "Kernel.bend", "--check-only"], cwd=tmp_path, capture_output=True,
                       text=True, timeout=120)
    assert "ALL PROOFS CHECK" in r.stdout and "SOME PROOFS FAIL" not in r.stdout + r.stderr
    kernel = (tmp_path / "Kernel.bend").read_text()
    for law in ("law ext:", "law climb:", "law solves:"):
        assert law in kernel
    assert "?" not in "\n".join(line.split("#")[0] for line in kernel.splitlines()) and "@unsafe" not in kernel


# -- the claim ------------------------------------------------------------------------------------

def test_the_claim_is_the_two_programs_and_nothing_else():
    c = prove.claim(SPEC, CAND)
    # the spec's two definitions, then the candidate's one, newest first
    assert c.place == {"S": {"s": 2, "y": 1}, "C": {"y": 0}}
    assert c.text.count("K.Def{") == 3 and c.names == ["same0"]
    assert "K.value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, system(), 1n, [v0]) == " \
           "K.value(~R, ~add, ~mul, ~neg, ~fn, ~c, ~t, ~ix, ~io, ~n, system(), 0n, [v0])" in c.text
    # it imports the kernel only: no proof, lemma or obligation can reach into it
    imports = [line for line in c.text.splitlines() if line.startswith("import")]
    assert imports == ["import Base", "import ./Kernel.bend as K"]
    assert prove.claim(SPEC, CAND).text == c.text


@needs_bend
def test_an_accept_is_a_derivation_of_the_claim():
    r = prove.check(SPEC, CAND)
    assert r.ok and r.claim == prove.claim(SPEC, CAND).text
    assert same_outputs(SPEC, CAND, x=np.arange(12.0).reshape(3, 4))
    # every way of proving it establishes the same statement
    replay = prove.check(SPEC, CAND, r.certificate)
    assert replay.ok and replay.claim == r.claim
    verbatim = prove.check(SPEC, SPEC)
    assert verbatim.ok and verbatim.laws == [] and verbatim.claim == prove.claim(SPEC, SPEC).text


@needs_bend
@pytest.mark.parametrize("reference_blocks", [False, True], ids=["old-proof", "new-proof"])
@pytest.mark.parametrize("overlay", [False, True], ids=["stock", "overlay"])
def test_replay_of_a_flattened_block_sum(reference_blocks, overlay, tmp_path, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    inputs = [Input("x", (4,))]
    block, lane, k = IVar("block"), IVar("lane"), IVar("k")
    position = IBin("+", IBin("*", block, IConst(2)), lane)
    blocked = Sum("block", 2, Sum("lane", 2, Read("x", (position,))))
    value = Read("x", (k,))
    spec = program(Def("y", (), (), blocked), inputs=inputs)
    cand = program(Def("y", (), (), Sum("k", 4, value)), inputs=inputs)
    wrong = program(Def("y", (), (), Sum("k", 4, Mul(value, value))), inputs=inputs)

    laws = prove._laws(spec, cand, reference_blocks=reference_blocks)
    assert ("dm_2" in laws.params) == reference_blocks
    original = prove._symbolic(spec, cand, laws, False, None, 60)
    assert original.ok and original.certificate, original.reason
    if overlay:
        monkeypatch.setenv("LEMMA_PROVER_DIR", str(tmp_path))

    replay = prove.check(spec, cand, proof=original.certificate)
    assert replay.ok and replay.claim == prove.claim(spec, cand).text, replay.reason
    assert "dm_2" in replay.claim
    assert not prove.check(spec, wrong, proof=original.certificate).ok


@needs_bend
def test_a_wrong_candidate_is_refused_whatever_the_derivation_says(monkeypatch):
    assert not prove.check(SPEC, WRONG).ok
    # A proof of the right obligations, for the wrong program.
    good = prove.check(SPEC, CAND)
    assert not prove.check(SPEC, WRONG, good.certificate).ok
    # Even if the untrusted derivation simply asserts the claim, Bend has to agree.
    params = ", ".join([a for a, _ in prove.PRE + prove.claim(SPEC, WRONG).hyps] + ["v0", "in_v0"])
    forged = ("import Base\nimport ./Kernel.bend as K\nimport ./LAWS.bend as L\nimport ./PROOF.bend as Pf\n"
              f"import ./CLAIM.bend as C\n\ndef C.same0({params}):\n  {{==}}\n")
    monkeypatch.setattr(glue, "flat", lambda *a, **k: forged)
    r = prove.check(SPEC, SPEC)
    assert r.ok                                     # true claims still go through by computation
    r = prove.check(SPEC, WRONG, good.certificate)
    assert not r.ok


@needs_bend
def test_a_derivation_that_leaves_the_claim_open_is_refused(monkeypatch):
    """G2 rests on this Bend behaviour: a law nobody proves fails the whole check."""
    silent = ("import Base\nimport ./Kernel.bend as K\nimport ./LAWS.bend as L\nimport ./PROOF.bend as Pf\n"
              "import ./CLAIM.bend as C\n")
    monkeypatch.setattr(glue, "flat", lambda *a, **k: silent)
    for cand in (SPEC, CAND):
        r = prove.check(SPEC, cand)
        assert not r.ok and r.claim is None


@needs_bend
def test_no_accept_without_bend(monkeypatch):
    for fake in ("/bin/true", "/bin/false"):        # exit status alone is not a verdict
        monkeypatch.setenv("LEMMA_BEND", fake)
        assert not prove.check(SPEC, SPEC).ok
        assert not prove.check(SPEC, CAND).ok


# -- a real tensor has as many axes as it needs ------------------------------------------------------

def five_axes(tile=2, by=2):
    """y[i, j, c] = x[i, c] * w[j], directly and through a private tensor with five axes: the
    digits of i and of j, and c between them, as a tile in a two-dimensional grid of tiles has."""
    i, j, c = IVar("i"), IVar("j"), IVar("c")
    a, b, d, e = IVar("a"), IVar("b"), IVar("d"), IVar("e")
    inputs = (Input("x", (4, 3)), Input("w", (4,)))
    spec = program(Def("y", ("i", "j", "c"), (4, 4, 3), Mul(Read("x", (i, c)), Read("w", (j,)))), inputs=inputs)
    row, col = IBin("+", IBin("*", a, IConst(tile)), d), IBin("+", IBin("*", b, IConst(tile)), e)
    five = Def("five", ("a", "b", "c", "d", "e"), (2, 2, 3, 2, 2), Mul(Read("x", (row, c)), Read("w", (col,))))
    y = Def("y", ("i", "j", "c"), (4, 4, 3),
            Read("five", (IBin("//", i, IConst(by)), IBin("//", j, IConst(by)), c,
                          IBin("%", i, IConst(by)), IBin("%", j, IConst(by)))))
    return spec, program(five, y, inputs=inputs)


@needs_bend
def test_a_private_tensor_with_five_axes_derives_its_claim(monkeypatch):
    """A definition is read at a list of indices, one for each axis, so it may have any number of
    them."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, cand = five_axes()
    assert same_outputs(spec, cand, x=np.arange(12.0).reshape(4, 3), w=np.arange(4.0) + 1)
    stated = prove.claim(spec, cand)
    assert "K.ICons{" in stated.text and "[v0, v1, v2])" in stated.text
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    # the same five axes holding other elements are no proof
    wrong_spec, wrong = five_axes(tile=1)
    assert not same_outputs(wrong_spec, wrong, x=np.arange(12.0).reshape(4, 3), w=np.arange(4.0) + 1)
    assert not prove.check(wrong_spec, wrong).ok


FIVE = ("a", "b", "c", "d", "e")


def wide(read=FIVE, out=FIVE):
    """Five axes from end to end: s = x * w[e] and y = s + x, for an input x, a private s and an
    output y of five axes each. The candidate commutes both and keeps s under its name. It reads
    x's axes in the order `read` and names y's axes in the order `out`."""
    shape = (2, 2, 3, 2, 2)
    inputs = (Input("x", shape), Input("w", (2,)))
    at = tuple(IVar(v) for v in FIVE)
    x, w = Read("x", at), Read("w", (IVar("e"),))
    spec = program(Def("s", FIVE, shape, Mul(x, w)), Def("y", FIVE, shape, Add(Read("s", at), x)), inputs=inputs)
    mine = Read("x", tuple(IVar(v) for v in read))
    cand = program(Def("s", FIVE, shape, Mul(w, mine)), Def("y", out, shape, Add(mine, Read("s", at))),
                   inputs=inputs)
    return spec, cand


WIDE_DATA = {"x": np.arange(48.0).reshape(2, 2, 3, 2, 2), "w": np.array([3.0, 5.0])}


@needs_bend
def test_an_input_and_an_output_with_five_axes_derive_their_claim(monkeypatch):
    """An input is read at a list of indices too, and so is what the obligations name: inputs,
    outputs and the private tensors a proof is cut at."""
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, cand = wide()
    assert same_outputs(spec, cand, **WIDE_DATA)
    stated = prove.claim(spec, cand)
    five = "K.ICons{K.IVar{0n}, K.ICons{K.IVar{1n}, K.ICons{K.IVar{2n}, K.ICons{K.IVar{3n}, K.ICons{K.IVar{4n}, K.INil{}}}}}}"
    assert f"K.Input{{0n, {five}}}" in stated.text and "[v0, v1, v2, v3, v4])" in stated.text
    result = prove.check(spec, cand)
    assert result.ok and result.claim, result.reason
    # and with the private tensor as a cut: the obligations then name s itself, at five indices
    flat = prove._proof_programs(spec, cand)
    obligations = prove._laws(*flat, cuts=True)
    assert "eq_s" in obligations.names and "add(t(2n, [v0, v1, v2, v3, v4]), " in obligations.text
    cut = prove.strict(prove._symbolic(*flat, obligations, True, None, 120))
    assert cut.ok and cut.claim, cut.reason


@needs_bend
@pytest.mark.parametrize("wrong", [{"read": ("b", "a", "c", "d", "e")}, {"out": ("b", "a", "c", "d", "e")},
                                   {"read": ("a", "b", "c", "e", "d")}])
def test_five_axes_in_another_order_are_refused(wrong):
    """Two axes of the same length exchanged, in the read of the input or in the output."""
    spec, cand = wide(**wrong)
    assert not same_outputs(spec, cand, **WIDE_DATA)
    assert not prove.check(spec, cand).ok
    flat = prove._proof_programs(spec, cand)
    assert not prove._symbolic(*flat, prove._laws(*flat, cuts=True), True, None, 120).ok


# -- what the claim cannot say is refused ----------------------------------------------------------

def unary(body, *, inputs=(Input("a", (3,)), Input("b", (3,)))):
    return program(Def("y", ("i",), (3,), body), inputs=inputs)


A, B = Read("a", (I,)), Read("b", (I,))
REFUSED = {
    # found by auditing the previous gate: each was accepted with different reference outputs
    "a negative literal is not a size": unary(Select(IBin("+", I, IConst(-1)), IConst(0), A, B)),
    "True is not the number 1": unary(Read("a", (IBin("+", I, IConst(True)),))),
    "an unbound index variable": unary(Read("a", (IVar("v0"),))),
    "a read with too few indices": program(Def("y", ("i",), (3,), Read("x", (I,)))),
    "a definition read with too few indices": program(Def("s", ("i", "j"), (3, 4), X),
                                                      Def("y", ("i",), (3,), Read("s", (I,)))),
    "a definition read with too many indices": program(Def("s", ("i",), (3,), row_sum(X)),
                                                       Def("y", ("i",), (3,), Read("s", (I, I)))),
    "an input with five axes read with four indices": program(Def("y", ("i",), (3,), Read("x", (I, I, I, I))),
                                                              inputs=(Input("x", (3, 3, 3, 3, 3)),)),
    "an index input with three axes": program(Def("y", ("i",), (3,), Read("a", (core.IRead("k", (I, I, I)),))),
                                              inputs=(Input("a", (3,)), Input("k", (3, 3, 3), "index", 3))),
    "a maximum over nothing": unary(Max("j", 0, A, B)),
    "a sum over a negative range": unary(Sum("j", -1, A)),
    "a constant that is not a real number": unary(Mul(A, Const(float("nan")))),
    "a literal too large for index arithmetic": unary(Read("a", (IBin("%", I, IConst(2 ** 40)),))),
    "a read past the end, even one that cancels": unary(Add(A, Mul(Const(0.0), Read("a", (IBin("+", I, IConst(5)),))))),
    "a read past the end in a branch not taken": unary(Select(I, I, A, Read("a", (IBin("+", I, IConst(5)),)))),
    "a read past the end in dead code": program(Def("dead", ("i",), (3,), Read("a", (IBin("+", I, IConst(5)),))),
                                                Def("y", ("i",), (3,), A), inputs=(Input("a", (3,)),)),
    "an index that can overflow": unary(Read("a", (IBin("%", IBin("*", IBin("*", IBin("+", I, IConst(1)),
                                                 IConst(2 ** 30)), IBin("*", IConst(2 ** 30), IConst(2 ** 30))),
                                                 IConst(3)),))),
    "division by an index that may be zero": unary(Read("a", (IBin("//", I, I),))),
    "a name that is not an identifier": program(Def("y", ("i",), (3,), Read("a\nlaw", (I,))),
                                                inputs=(Input("a\nlaw", (3,)),)),
    "an opaque random stream": unary(Add(A, core.Rand(0, I))),
}


@pytest.mark.parametrize("why", REFUSED)
def test_programs_outside_the_kernel_are_refused(why):
    p = REFUSED[why]
    with pytest.raises(prove.Unsupported):
        prove.claim(p, p)
    r = prove.check(p, p)                           # not even against itself
    assert not r.ok and r.reason.startswith("unsupported")
    # and no proof text can select a route that skips the check
    for mark in (pointwise.MARK, prove._CUTS_MARK, "import Base\nimport ./LAWS.bend as L\n"):
        assert prove.check(p, p, mark).reason.startswith("unsupported")


def test_index_inputs_hold_natural_numbers():
    """The model reads index tensors as natural numbers, so the reference does too."""
    k = Input("k", (3,), "index")
    p = program(Def("y", ("i",), (3,), Read("a", (core.IRead("k", (I,)),))), inputs=(Input("a", (3,)), k))
    with pytest.raises(IndexError):
        core.run(p, {"a": np.zeros(3), "k": np.array([0, -1, 2])})


# -- accepts that are not derivations --------------------------------------------------------------

@needs_bend
def test_strict_mode_refuses_translated_claims(monkeypatch):
    def body(x):
        return unary(x, inputs=(Input("a", (3,)),))

    # 1 * exp(a) / exp(a) = 1: proved one element at a time, on Python's evaluation of both programs
    spec = body(Mul(Fn("exp", A), Fn("recip", Fn("exp", A))))
    cand = body(Const(1.0))
    monkeypatch.delenv("LEMMA_STRICT", raising=False)
    r = prove.check(spec, cand)
    assert r.ok and r.claim is None                 # the fixed-shape route does not derive the claim
    monkeypatch.setenv("LEMMA_STRICT", "1")
    strict = prove.check(spec, cand)
    assert not strict.ok and strict.reason.startswith("LEMMA_STRICT")
    assert prove.check(SPEC, CAND).ok               # derivations are unaffected


def observe(rows):
    for row in rows:
        return row.sum(-1, keepdim=True)
    return sum((), rows)


def aliasing_reference(x):
    p = []
    q = []
    out = []
    view = observe(p)
    for i in range(x.shape[1]):
        p.append(x[:, i])
        q.append(x[:, i] + x[:, i])
        out.append(observe(view))
    return (*out, *p, *q)


@needs_bend
def test_strict_mode_refuses_the_known_unsound_structured_accept(monkeypatch):
    """The relational route modelled a helper's list argument by its contents, so an alias to `p`
    and an alias to `q` looked the same, and it accepted this pair although the outputs differ.
    It is refused in both modes now: the evaluator no longer takes such a helper's result for a
    fresh value, and the pair is no row loop, so it has no claim (tests/test_loop_claim.py)."""
    import json
    from lemma import tensor

    x = tensor([[[2.0]]])
    spec = control_frontend.capture(aliasing_reference, {"x": x}, ()).program
    source = ("p = []\nq = []\nout = []\nview = observe(q)\nfor i in range(x.shape[1]):\n"
              "    p.append(x[:, i])\n    q.append(x[:, i] + x[:, i])\n    out.append(observe(view))\n"
              "return (*out, *p, *q)\n")
    candidate, invariant = structured_proposal.decode(spec, json.dumps({
        "body": source, "align": ["i", "i"], "invariant": {n: {"history": n} for n in ("p", "q", "out")}}))
    values = [tuple(r.numpy().item() for r in control.run(control.lower(p), (x,), {})) for p in (spec, candidate)]
    assert values[0] != values[1]
    monkeypatch.delenv("LEMMA_STRICT", raising=False)
    assert not prove.check(spec, candidate, invariant=invariant).ok
    monkeypatch.setenv("LEMMA_STRICT", "1")
    r = prove.check(spec, candidate, invariant=invariant)
    assert not r.ok


# -- the claim holds inside the outputs -----------------------------------------------------------

def test_each_output_index_is_stated_below_its_own_axis():
    """The premise on every index names that axis's size, not another's."""
    x = Input("x", (3, 5))
    spec = program(Def("y", ("i", "j"), (3, 5), Mul(Read("x", (I, J)), Const(2.0))), inputs=(x,))
    claim = prove.claim(spec, spec)
    em = prove._Emitter(spec, spec)
    for v, size in (("v0", 3), ("v1", 5)):
        assert f"for +in_{v}: {{Nat.is_lt({v}, n({em.sid[size]}n)) == True{{}} : Bool}}" in claim.text
    assert claim.inside["same0"] == em.inside(["v0", "v1"], (3, 5))


@needs_bend
def test_a_candidate_wrong_only_at_the_last_element_is_refused():
    x = Input("x", (3, 5))
    body = Mul(Read("x", (I, J)), Const(2.0))
    spec = program(Def("y", ("i", "j"), (3, 5), body), inputs=(x,))
    last = Select(I, IConst(2), Select(J, IConst(4), Const(0.0), body), body)
    wrong = program(Def("y", ("i", "j"), (3, 5), last), inputs=(x,))
    assert not prove.check(spec, wrong).ok
    # and a remainder that is a no-op everywhere inside the output is accepted
    wrapped = program(Def("y", ("i", "j"), (3, 5), Mul(Read("x", (I, IBin("%", J, IConst(5)))), Const(2.0))),
                      inputs=(x,))
    r = prove.check(spec, wrapped)
    assert r.ok and r.claim, r.reason
    # one that is not a no-op is refused
    short = program(Def("y", ("i", "j"), (3, 5), Mul(Read("x", (I, IBin("%", J, IConst(3)))), Const(2.0))),
                    inputs=(x,))
    assert not prove.check(spec, short).ok


def test_an_accept_needs_a_derivation_that_imports_the_claim_and_proves_its_laws(monkeypatch):
    """Bend checks the entry file and its imports only. A derivation that left the claim out
    would pass with nothing checked, so trusted code looks for the import and for a
    definition of every law (found by an outside review, 2026-12-04)."""
    from lemma import core, glue, prove
    from lemma.core import Def, IVar, Input, Program, Read
    x = Input("x", (3,))
    p = Program([x], [Def("y", ("i",), (3,), core.Add(Read("x", (IVar("i"),)), Read("x", (IVar("i"),))))], ["y"])
    assert prove.check(p, p).ok
    real = glue.flat
    monkeypatch.setattr(glue, "flat", lambda *a, **k: "import Base\n\ndef nothing() -> Nat:\n  0n\n")
    r = prove.check(p, p)
    assert not r.ok and r.claim is None and "import the claim" in r.reason
    monkeypatch.setattr(glue, "flat", lambda *a, **k: real(*a, **k).replace("def C.", "def D."))
    r = prove.check(p, p)
    assert not r.ok and r.claim is None
