"""Sums over ranks, as the multi-GPU reader is to read CUDA (docs/multi-gpu.md), at the size
of Llama-3-8B's MLP (4096 -> 14336 -> 4096, 4 rows).

The reader does not exist yet: the candidates here are written by hand in the form it will
give them. Rank u's column-parallel product uses its rows of w_up, its row-parallel product
its columns of w_down, and an all-reduce adds the partials. Memory a launch writes has the
rank as its leading axis where its value depends on the rank; the all-reduce's result does
not. Bend derives the claim for the right ones and refuses the wrong ones, which read on
every rank something other than the spec's output (`stablehlo.widen` states the spec's
output on every rank)."""
import pytest

from lemma import prove, stablehlo
from lemma.core import Const, Def, Fn, IBin, IConst, Input, IVar, Mul, Program, Read, Sum, normalize, subst

from conftest import HAVE_BEND

T, D, F = 4, 4096, 14336

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


def I(x):
    return IVar(x) if isinstance(x, str) else IConst(x) if isinstance(x, int) else x


def add(*xs):
    out = I(xs[0])
    for x in xs[1:]:
        out = IBin("+", out, I(x))
    return out


def times(a, b):
    return IBin("*", I(a), I(b))


INPUTS = [Input("z", (T, D)), Input("w_up", (F, D)), Input("w_down", (D, F))]
SPEC = Program(INPUTS, [
    Def("h", ("t", "k"), (T, F),
        Fn("relu", Sum("i", D, Mul(Read("z", (I("t"), I("i"))), Read("w_up", (I("k"), I("i"))))))),
    Def("y", ("t", "n"), (T, D), Sum("k", F, Mul(Read("h", (I("t"), I("k"))), Read("w_down", (I("n"), I("k"))))))],
    ["y"])


def candidate(ranks: int, lanes: int | None = None, wrong: str | None = None) -> Program:
    b = F // ranks
    defs = [Def("h", ("u0", "t", "k"), (ranks, T, b),       # rank u: hidden features b*u .. b*u + b - 1
                Fn("relu", Sum("i", D, Mul(Read("z", (I("t"), I("i"))),
                                           Read("w_up", (add(times("u0", b), "k"), I("i")))))))]
    if lanes is None:
        defs.append(Def("part", ("u0", "t", "n"), (ranks, T, D),
                        Sum("k", b, Mul(Read("h", (I("u0"), I("t"), I("k"))),
                                        Read("w_down", (I("n"), add(times("u0", b), "k")))))))
    else:                                                    # lane r adds a contiguous chunk of the rank's block
        per = b // lanes
        k = add(times("r", per), "c")
        defs.append(Def("lanes", ("u0", "t", "n", "r"), (ranks, T, D, lanes),
                        Sum("c", per, Mul(Read("h", (I("u0"), I("t"), k)),
                                          Read("w_down", (I("n"), add(times("u0", b), k)))))))
        defs.append(Def("part", ("u0", "t", "n"), (ranks, T, D),
                        Sum("r", lanes, Read("lanes", (I("u0"), I("t"), I("n"), I("r"))))))
    own = Read("part", (I("u0"), I("t"), I("n")))
    if wrong is None:                                        # all_reduce y part tp
        defs.append(Def("y", ("t", "n"), (T, D), Sum("v", ranks, Read("part", (I("v"), I("t"), I("n"))))))
        return normalize(Program(INPUTS, defs, ["y"]))
    # every rank holds y, and its value depends on the rank: y is rank 0's, and every rank's
    # copy is one more output that the claim covers
    body = {"no all-reduce": own, "partial times the rank count": Mul(Const(float(ranks)), own)}[wrong]
    defs.append(Def("y" + stablehlo.ON_DEVICES, ("u0", "t", "n"), (ranks, T, D), body))
    defs.append(Def("y", ("t", "n"), (T, D), subst(body, {"u0": IConst(0)})))
    return normalize(Program(INPUTS, defs, ["y", "y" + stablehlo.ON_DEVICES]))


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")


@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("lanes", [
    pytest.param(None, id="one sum per rank"),
    # A false negative: with h an input (the spec's own tensor, read at u*b + per*r + c), these
    # lanes prove; with h a rank's private block, inlined, Bend rejects the proof. Cuts over
    # ranks (h[u, t, k] is the spec's h[t, b*u + k]) are meant to close it (docs/multi-gpu.md).
    pytest.param(112, id="lanes of contiguous chunks", marks=pytest.mark.xfail(
        strict=True, reason="lanes over a rank's private block: no cut over ranks yet"))])
def test_partials_summed_over_ranks_are_the_product(ranks, lanes):
    cand = candidate(ranks, lanes)
    result = prove.check(stablehlo.widen(SPEC, cand), cand)
    assert result.ok and result.claim is not None, result.reason


@pytest.mark.parametrize("wrong", ["no all-reduce", "partial times the rank count"])
def test_a_wrong_reduction_is_refused(wrong):
    cand = candidate(2, wrong=wrong)
    result = prove.check(stablehlo.widen(SPEC, cand), cand)
    assert not result.ok
