"""Prove attention computed over tiles of keys, as FlashAttention does, against plain attention.

Each tile raises a running maximum, and the running sum and output are rescaled by
exp(old max - new max) before the tile's terms are added; one division comes at the end.
From three tiles on, the first tiles are joined into one sum before the next, smaller tile
meets it, so the proof joins sums of different sizes laid end to end (`normal.blocks`,
`Lem.sum_append`). The same holds for plain sums.
"""
import pytest

from lemma import core, prove
from lemma.core import Add, Def, Fn, IBin, IConst, IVar, Input, Max, Mul, Neg, Program, Read, Sum

pytestmark = pytest.mark.skipif(prove.bend_binary() is None, reason="needs Bend")

i, j, c = IVar("i"), IVar("j"), IVar("c")


def at(offset):
    return j if offset == 0 else IBin("+", j, IConst(offset))


def plain_sums(sizes, start=0):
    """x . w over 6 positions, against the same sum in pieces of the given sizes from `start`."""
    inputs = [Input("x", (8,), "real"), Input("w", (8,), "real")]

    def term(k):
        return Mul(Read("x", (k,)), Read("w", (k,)))

    spec = Program(inputs, [Def("ret", (), (), Sum("j", 6, term(j)))], ["ret"])
    pieces, offset = [], start
    for n in sizes:
        pieces.append(Sum("j", n, term(at(offset))))
        offset += n
    body = pieces[0]
    for p in pieces[1:]:
        body = Add(body, p)
    # as programs arrive from JAX: a piece of one term is that term (core.normalize)
    return core.normalize(spec), core.normalize(Program(inputs, [Def("ret", (), (), body)], ["ret"]))


def attention(keys, block, *, rescale_output=True):
    """Softmax of scores s[i, j] over the keys, times values v[j, c]: plainly, and in tiles of
    `block` keys, the last one shorter where `block` does not divide `keys`."""
    rows, width = 2, 3
    inputs = [Input("s", (rows, keys), "real"), Input("v", (keys, width), "real")]

    def s(k):
        return Read("s", (i, k))

    def minus(a, b):
        return Add(a, Neg(b))

    def row(name):
        return Read(name, (i,))

    plain = [
        Def("m", ("i",), (rows,), Max("j", keys, s(j), s(IConst(0)))),
        Def("e", ("i", "j"), (rows, keys), Fn("exp", minus(s(j), row("m")))),
        Def("l", ("i",), (rows,), Sum("j", keys, Read("e", (i, j)))),
        Def("ret", ("i", "c"), (rows, width),
            Mul(Sum("j", keys, Mul(Read("e", (i, j)), Read("v", (j, c)))), Fn("recip", row("l")))),
    ]

    tiled = []
    for t, offset in enumerate(range(0, keys, block)):
        n = min(block, keys - offset)      # the last tile may be shorter
        tile_max = Max("j", n, s(at(offset)), s(IConst(offset)))
        new = f"m{t}"
        if t == 0:
            tiled.append(Def(new, ("i",), (rows,), tile_max))
        else:
            tiled.append(Def(new, ("i",), (rows,), Max("j", 1, tile_max, row(f"m{t - 1}"))))
        e = Fn("exp", minus(s(at(offset)), row(new)))
        tile_sum = Sum("j", n, e)
        tile_out = Sum("j", n, Mul(e, Read("v", (at(offset), c))))
        if t == 0:
            tiled.append(Def("l0", ("i",), (rows,), tile_sum))
            tiled.append(Def("o0", ("i", "c"), (rows, width), tile_out))
            continue
        scale = Fn("exp", minus(row(f"m{t - 1}"), row(new)))
        old_out = Read(f"o{t - 1}", (i, c))
        tiled.append(Def(f"l{t}", ("i",), (rows,), Add(Mul(row(f"l{t - 1}"), scale), tile_sum)))
        tiled.append(Def(f"o{t}", ("i", "c"), (rows, width),
                         Add(Mul(old_out, scale) if rescale_output else old_out, tile_out)))
    last = t
    tiled.append(Def("ret", ("i", "c"), (rows, width),
                     Mul(Read(f"o{last}", (i, c)), Fn("recip", row(f"l{last}")))))
    return (core.normalize(Program(inputs, plain, ["ret"])),
            core.normalize(Program(inputs, tiled, ["ret"])))


@pytest.mark.parametrize("sizes", [(4, 2), (2, 4), (2, 2, 2), (3, 1, 2), (1, 5), (5, 1)], ids=str)
def test_sums_in_pieces_are_proved(sizes, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    result = prove.check(*plain_sums(sizes))
    assert result.ok and result.claim, result.reason


def test_a_one_term_piece_that_overlaps_is_refused(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, _ = plain_sums((5, 1))
    term = Mul(Read("x", (IConst(4),)), Read("w", (IConst(4),)))
    pieces = Add(Sum("j", 5, Mul(Read("x", (j,)), Read("w", (j,)))), term)
    result = prove.check(spec, Program(spec.inputs, [Def("ret", (), (), pieces)], ["ret"]))
    assert not result.ok and result.claim is None


def test_pieces_with_a_gap_are_refused(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, _ = plain_sums((4, 2))
    pieces = Add(Sum("j", 4, Mul(Read("x", (j,)), Read("w", (j,)))),
                 Sum("j", 2, Mul(Read("x", (at(5),)), Read("w", (at(5),)))))
    gapped = Program(spec.inputs, [Def("ret", (), (), pieces)], ["ret"])
    result = prove.check(spec, gapped)
    assert not result.ok and result.claim is None


@pytest.mark.parametrize("keys,block", [(4, 2), (6, 2), (8, 2), (12, 4), (10, 4), (9, 4)], ids=str)
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_tiled_attention_is_proved(keys, block, reverse, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    spec, candidate = attention(keys, block)
    if reverse:
        spec, candidate = candidate, spec
    result = prove.check(spec, candidate)
    assert result.ok and result.claim, result.reason


def test_an_output_not_rescaled_is_refused(monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    result = prove.check(*attention(6, 2, rescale_output=False))
    assert not result.ok and result.claim is None
