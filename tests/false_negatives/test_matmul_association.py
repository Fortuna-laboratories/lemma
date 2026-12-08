"""Prove (a @ b) @ c against a @ (b @ c)."""

import pytest

from lemma import core, prove


pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")


def product_pair(i, j, k, l, *, transposed=False):
    a, b, c = core.Input("a", (i, j)), core.Input("b", (j, k)), core.Input("c", (k, l))
    row, col, s = core.IVar("row"), core.IVar("col"), core.IVar("s")

    def read(name, *idx):
        return core.Read(name, idx)

    # (a @ b) @ c: the product of a and b first
    ab = core.Def("ab", ("row", "col"), (i, k), core.Sum("s", j, core.Mul(read("a", row, s), read("b", s, col))))
    left = core.Def("ret", ("row", "col"), (i, l),
                    core.Sum("s", k, core.Mul(read("ab", row, s), read("c", s, col))))
    # a @ (b @ c), or a @ (b.T @ c) when transposed
    b_at = (lambda r, q: read("b", q, r)) if transposed else (lambda r, q: read("b", r, q))
    bc = core.Def("bc", ("row", "col"), (j, l), core.Sum("s", k, core.Mul(b_at(row, s), read("c", s, col))))
    right = core.Def("ret", ("row", "col"), (i, l),
                     core.Sum("s", j, core.Mul(read("a", row, s), read("bc", s, col))))
    return core.Program([a, b, c], [ab, left], ["ret"]), core.Program([a, b, c], [bc, right], ["ret"])


@pytest.mark.parametrize("sizes", [(2, 2, 2, 2), (2, 3, 4, 5), (4, 8, 6, 5)], ids=str)
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_association_is_proved(sizes, reverse, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = product_pair(*sizes)
    if reverse:
        spec, candidate = candidate, spec
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


def test_a_transposed_factor_is_refused(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    result = prove.check(*product_pair(3, 3, 3, 3, transposed=True))
    assert not result.ok and result.claim is None
