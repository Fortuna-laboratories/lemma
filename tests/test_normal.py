"""normal.py: equations proved by bringing both sides to one normal form.

Each pair below is the same function spelled two ways, as a fused or
parallel kernel spells it. The gate must derive the claim for the equal pairs
(checked under LEMMA_STRICT) and refuse the near misses.
"""
import pytest

from lemma import core, prove
from lemma.core import Add, Def, Fn, IBin, IConst, IVar, Input, Mul, Program, Read, Sum
from conftest import HAVE_BEND

pytestmark = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


def plus(a, b):
    return IBin("+", a, b)


def times(a, n):
    return IBin("*", a, IConst(n))


def check(spec, cand, monkeypatch):
    monkeypatch.setenv("LEMMA_STRICT", "1")
    return prove.check(core.normalize(spec), core.normalize(cand))


def mlp(start_at_bias: bool, wrong: bool = False):
    """relu(b + sum x * w) feeding a second sum, with each accumulator started at 0 or at its bias."""
    i, j, k = IVar("i"), IVar("j"), IVar("k")
    inputs = [Input("x", (8,)), Input("w", (8, 4)), Input("b", (4,)), Input("v", (4, 3)), Input("c", (3,))]
    inner = Mul(Read("x", (k,)), Read("w", (k, j)))
    outer = Mul(Read("h", (j,)), Read("v", (j, i)))
    bias = Read("c" if not wrong else "b", (i,)) if not wrong else Read("c", (IConst(0),))
    if start_at_bias:
        h = Fn("relu", Sum("k", 8, inner, Read("b", (j,))))
        ret = Sum("j", 4, outer, bias)
    else:
        h = Fn("relu", Add(Sum("k", 8, inner), Read("b", (j,))))
        ret = Add(Sum("j", 4, outer), bias)
    return Program(inputs, [Def("h", ("j",), (4,), h), Def("ret", ("i",), (3,), ret)], ["ret"])


def test_an_accumulator_started_at_the_bias_below_the_top(monkeypatch):
    result = check(mlp(False), mlp(True), monkeypatch)
    assert result.ok and result.claim, result.reason
    assert not check(mlp(False), mlp(True, wrong=True), monkeypatch).ok


def dot(blocks: int | None, length: int = 4, stride: int | None = None, shift: int = 0):
    """sum over k < 12 of a[k] * b[k, i], whole or as `blocks` partial sums of `length` terms."""
    i, k, c, r = IVar("i"), IVar("k"), IVar("c"), IVar("r")
    inputs = [Input("a", (12,)), Input("b", (12, 5))]
    if blocks is None:
        return Program(inputs, [Def("ret", ("i",), (5,), Sum("k", 12, Mul(Read("a", (k,)), Read("b", (k, i)))))],
                       ["ret"])
    position = plus(times(c, length if stride is None else stride), r)
    if shift:
        position = plus(position, IConst(shift))
    part = Def("part", ("i", "c"), (5, blocks), Sum("r", length, Mul(Read("a", (position,)), Read("b", (position, i)))))
    ret = Def("ret", ("i",), (5,), Sum("c", blocks, Read("part", (i, c))))
    return Program(inputs, [part, ret], ["ret"])


def test_a_sum_taken_in_blocks_is_the_whole_sum(monkeypatch):
    result = check(dot(None), dot(3), monkeypatch)
    assert result.ok and result.claim, result.reason
    assert "sum_split" in result.certificate


@pytest.mark.parametrize("near_miss", [
    dict(blocks=3, length=3),                 # each block drops its last term
    dict(blocks=2, length=4),                 # the last block is missing
    dict(blocks=3, length=4, stride=3),       # blocks overlap
    dict(blocks=2, length=4, shift=4),        # the first block is missing
])
def test_blocks_that_do_not_tile_the_sum_are_refused(near_miss, monkeypatch):
    assert not check(dot(None), dot(**near_miss), monkeypatch).ok


def levels(slips: bool = False):
    """sum over k < 24 of a[k] * b[k, i] in three levels: 3 parts of 8 terms, each taken in 2 tiles of
    4 terms, as blocks that each sum one part of a product do. The position is spelled as index
    arithmetic leaves it, (p * 8 + t * 4) + q."""
    i, p, t, q = IVar("i"), IVar("p"), IVar("t"), IVar("q")
    inputs = [Input("a", (24,)), Input("b", (24, 5))]
    position = plus(plus(times(p, 8), times(t, 4)), q)
    other = plus(plus(times(p, 8), times(t, 4)), IConst(0) if slips else q)
    term = Mul(Read("a", (position,)), Read("b", (other, i)))
    return Program(inputs, [Def("ret", ("i",), (5,), Sum("p", 3, Sum("t", 2, Sum("q", 4, term))))], ["ret"])


def whole_sum():
    i, k = IVar("i"), IVar("k")
    return Program([Input("a", (24,)), Input("b", (24, 5))],
                   [Def("ret", ("i",), (5,), Sum("k", 24, Mul(Read("a", (k,)), Read("b", (k, i)))))], ["ret"])


def test_a_sum_taken_in_three_levels_is_the_whole_sum(monkeypatch):
    """Parts, tiles of a part, terms of a tile. The two inner levels merge once the position is
    grouped p * 8 + (t * 4 + q), which is associativity of addition; then the outer two merge."""
    result = check(whole_sum(), levels(), monkeypatch)
    assert result.ok and result.claim, result.reason
    assert "add_assoc_nat" in result.certificate and result.certificate.count("sum_split") >= 2


def test_three_levels_that_do_not_tile_the_sum_are_refused(monkeypatch):
    assert not check(whole_sum(), levels(slips=True), monkeypatch).ok
    # two tiles of three terms in a part of eight leave terms out
    short = levels()
    d = short.defs[0]
    inner = d.body.body.body
    short = Program(short.inputs, [Def(d.name, d.vars, d.shape, Sum("p", 3, Sum("t", 2, Sum("q", 3, inner.body))))],
                    short.outputs)
    assert not check(whole_sum(), short, monkeypatch).ok


def lanes(threads: int, steps: int = 3, stride: int | None = None, shift: int = 0):
    """The same sum as `threads` partial sums, thread r taking the terms at c * threads + r:
    every `threads`-th term, so that neighbouring threads read neighbouring terms."""
    i, c, r = IVar("i"), IVar("c"), IVar("r")
    inputs = [Input("a", (12,)), Input("b", (12, 5))]
    position = plus(times(c, threads if stride is None else stride), r)
    if shift:
        position = plus(position, IConst(shift))
    part = Def("part", ("i", "r"), (5, threads), Sum("c", steps, Mul(Read("a", (position,)), Read("b", (position, i)))))
    ret = Def("ret", ("i",), (5,), Sum("r", threads, Read("part", (i, r))))
    return Program(inputs, [part, ret], ["ret"])


def test_a_sum_taken_by_every_nth_term_is_the_whole_sum(monkeypatch):
    result = check(dot(None), lanes(4), monkeypatch)
    assert result.ok and result.claim, result.reason
    assert "sum_swap" in result.certificate and "sum_split" in result.certificate


@pytest.mark.parametrize("near_miss", [
    dict(threads=4, steps=2),                 # every thread drops its last term
    dict(threads=3, steps=3),                 # a thread is missing
    dict(threads=4, steps=3, stride=3),       # threads share terms
    dict(threads=4, steps=2, shift=4),        # the first terms are missing
])
def test_threads_that_do_not_cover_the_sum_are_refused(near_miss, monkeypatch):
    assert not check(dot(None), lanes(**near_miss), monkeypatch).ok


def test_block_sums_under_a_function_and_with_a_bias(monkeypatch):
    """relu(bias + the block sums): the split sits below the top, next to a moved start value."""
    i, k, c, r = IVar("i"), IVar("k"), IVar("c"), IVar("r")
    inputs = [Input("a", (12,)), Input("b", (12, 5)), Input("z", (5,))]
    term = lambda p: Mul(Read("a", (p,)), Read("b", (p, i)))
    spec = Program(inputs, [Def("ret", ("i",), (5,), Fn("relu", Add(Sum("k", 12, term(k)), Read("z", (i,)))))],
                   ["ret"])
    position = plus(times(c, 4), r)
    part = Def("part", ("i", "c"), (5, 3), Sum("r", 4, term(position)))
    ret = Def("ret", ("i",), (5,), Fn("relu", Sum("c", 3, Read("part", (i, c)), Read("z", (i,)))))
    result = check(spec, Program(inputs, [part, ret], ["ret"]), monkeypatch)
    assert result.ok and result.claim, result.reason


def rows(digits_right: bool = True):
    """sum over k < 12 of a[k / 4, k % 4] * b[k]: a flattened 3 x 4 tensor against a vector."""
    k, c, r = IVar("k"), IVar("c"), IVar("r")
    inputs = [Input("a", (3, 4)), Input("b", (12,))]
    flat = Def("flat", ("k",), (12,), Read("a", (IBin("//", k, IConst(4)), IBin("%", k, IConst(4)))))
    spec = Program(inputs, [flat, Def("ret", (), (), Sum("k", 12, Mul(Read("flat", (k,)), Read("b", (k,)))))], ["ret"])
    position = plus(times(c, 4), r)
    row = Read("a", (c, r) if digits_right else (r, c))
    part = Def("part", ("c",), (3,), Sum("r", 4, Mul(row, Read("b", (position,)))))
    return spec, Program(inputs, [part, Def("ret", (), (), Sum("c", 3, Read("part", (c,))))], ["ret"])


@pytest.mark.parametrize("reverse", [False, True], ids=["blocked-candidate", "blocked-reference"])
def test_a_block_and_its_offset_are_the_digits_of_the_position(reverse, monkeypatch):
    """A kernel that sums a flattened image row by row reads a[row, column], where the
    spec reads a[k / 4, k % 4]. Below 4, the two are the same element."""
    spec, cand = rows()
    if reverse:
        spec, cand = cand, spec
    result = check(spec, cand, monkeypatch)
    assert result.ok and result.claim, result.reason
    assert "dm_4" in result.claim and "sum_cong_bounded" in result.certificate


def test_the_digits_must_be_the_right_ones(monkeypatch):
    spec, cand = rows(digits_right=False)
    cand = Program([Input("a", (4, 4)), Input("b", (12,))], cand.defs, cand.outputs)
    spec = Program([Input("a", (4, 4)), Input("b", (12,))], spec.defs, spec.outputs)
    assert not check(spec, cand, monkeypatch).ok


def digits(rows: int = 3, width: int = 4, by: int = 4, remainder_first: bool = False):
    """ret[i] = x[i] * w[i] for i < 12, through a private tensor laid out (rows, width) and
    read at the digits (i / by, i % by) of i."""
    i, c, r = IVar("i"), IVar("c"), IVar("r")
    inputs = [Input("x", (12,)), Input("w", (12,))]
    spec = Program(inputs, [Def("ret", ("i",), (12,), Mul(Read("x", (i,)), Read("w", (i,))))], ["ret"])
    position = plus(r, times(c, width)) if remainder_first else plus(times(c, width), r)
    laid = Def("laid", ("c", "r"), (rows, width), Mul(Read("x", (position,)), Read("w", (position,))))
    ret = Def("ret", ("i",), (12,), Read("laid", (IBin("//", i, IConst(by)), IBin("%", i, IConst(by)))))
    return spec, Program(inputs, [laid, ret], ["ret"])


def test_a_tensor_read_at_the_digits_of_an_index_is_joined_again(monkeypatch):
    spec, cand = digits()
    result = check(spec, cand, monkeypatch)
    assert result.ok and result.claim, result.reason
    assert "qr_4" in result.certificate


@pytest.mark.parametrize("near_miss", [
    dict(rows=4, width=3),            # laid out three wide, read four wide
    dict(by=3),                       # read at the digits of another base
    dict(rows=6, width=2, by=2),      # the right digits of a layout that holds other elements
])
def test_digits_of_another_layout_are_refused(near_miss, monkeypatch):
    if near_miss == dict(rows=6, width=2, by=2):
        spec, cand = digits(**near_miss)
        wrong = Def("laid", ("c", "r"), (6, 2), Read("x", (plus(times(IVar("c"), 2), IVar("r")),)))
        cand = Program(cand.inputs, [wrong, cand.defs[1]], ["ret"])
    else:
        spec, cand = digits(**near_miss)
    assert not check(spec, cand, monkeypatch).ok


def test_division_with_remainder_is_stated_only_where_an_index_is_taken_apart():
    spec, cand = digits()
    assert "qr_4" in prove.claim(core.normalize(spec), core.normalize(cand)).text
    assert "qr_" not in prove.claim(core.normalize(spec), core.normalize(spec)).text


def test_the_block_facts_are_stated_only_for_candidates_that_sum_in_blocks():
    spec, cand = rows()
    assert "dm_4" in prove.claim(core.normalize(spec), core.normalize(cand)).text
    assert "dm_" not in prove.claim(core.normalize(spec), core.normalize(spec)).text


def padded(terms: int = 4, by: int = 4, also_four: bool = False):
    """sum over k of x[k] * w[k], through a private row of five slots that holds x[s % by]: a row
    with one slot of padding, which repeats the first element so that every slot is written.
    With `also_four` a second sum, over four terms of the same row, is added on both sides."""
    s, k, j = IVar("s"), IVar("k"), IVar("j")
    inputs = [Input("x", (5,)), Input("w", (5,))]

    def total(read):
        first = Sum("k", terms, Mul(read(k), Read("w", (k,))))
        return Add(first, Sum("j", 4, Mul(read(j), Read("w", (j,))))) if also_four else first

    spec = Program(inputs, [Def("ret", (), (), total(lambda at: Read("x", (at,))))], ["ret"])
    row = Def("row", ("s",), (5,), Read("x", (IBin("%", s, IConst(by)),)))
    return spec, Program(inputs, [row, Def("ret", (), (), total(lambda at: Read("row", (at,))))], ["ret"])


def test_under_a_sum_of_b_terms_a_remainder_by_b_is_the_term_itself(monkeypatch):
    """Four terms read from a padded row: slot k holds x[k % 4], and k is below 4."""
    result = check(*padded(), monkeypatch)
    assert result.ok and result.claim, result.reason
    # r % 4 is r for r below 4: from `dm_4` at block 0, or from `lo_4`, stated where a remainder is taken
    assert ("dm_4(0n" in result.certificate and "sum_cong_bounded" in result.certificate) or "lo_4(" in result.certificate


@pytest.mark.parametrize("near_miss", [
    dict(terms=5, also_four=True),    # five terms: the fifth slot holds x[0], not x[4], though dm_4 is stated
    dict(terms=5),                    # the same without the second sum
    dict(by=3),                       # a remainder by another number: slot 3 holds x[0]
    dict(by=3, also_four=True),
])
def test_a_remainder_is_the_term_only_below_the_divisor(near_miss, monkeypatch):
    spec, cand = padded(**near_miss)
    rng = __import__("numpy").random.default_rng(3)
    inputs = {"x": rng.normal(size=5), "w": rng.normal(size=5)}
    assert abs(core.run(core.normalize(cand), inputs)["ret"] - core.run(core.normalize(spec), inputs)["ret"]) > 1e-3
    assert not check(spec, cand, monkeypatch).ok


def test_the_block_facts_are_also_stated_for_a_remainder_by_the_length_of_a_sum():
    spec, cand = padded()
    assert "dm_4" in prove.claim(core.normalize(spec), core.normalize(cand)).text
    for other in (padded(terms=5), padded(by=3)):       # no sum of that many terms takes that remainder
        assert "dm_" not in prove.claim(core.normalize(other[0]), core.normalize(other[1])).text
    stated = prove.claim(core.normalize(padded(terms=5, also_four=True)[0]), core.normalize(padded(terms=5, also_four=True)[1])).text
    assert "dm_4" in stated and "dm_5" not in stated
