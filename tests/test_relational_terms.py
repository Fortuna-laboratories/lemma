"""Small algebraic regressions for the trusted sequence normalizer."""
from lemma import relational_terms as rt


def row(i):
    return rt.Term('input_row', (i,), 'x')


def test_single_step_preserves_exact_prefix_and_rejects_stale_row():
    size, t, j = map(rt.var, ('size', 't', 'j'))
    bounds = ((rt.succ(t), size),)
    sequence = rt.tabulate(size, j, row(j))
    old = rt.prefix(sequence, t, bounds)
    expected = rt.prefix(sequence, rt.succ(t), bounds)
    assert rt.append(old, row(t), bounds) == expected
    assert rt.append(old, row(rt.succ(t)), bounds) != expected
    assert rt.at(expected, rt.lit(-1), bounds) == row(t)
    # The same expression at the sequence length is out of bounds.
    assert rt.at(sequence, size, bounds).op == 'at'
    assert rt.at(sequence, t).op == 'at'


def test_nested_tabulations_avoid_variable_capture_and_propagate_bounds():
    size, t, j, k = map(rt.var, ('size', 't', 'j', 'k'))
    pair = lambda x, y: rt.Term('pair', (x, y))
    a = rt.tabulate(size, j, rt.tabulate(size, k, pair(j, k)))
    b = rt.tabulate(size, k, rt.tabulate(size, j, pair(k, j)))
    flipped = rt.tabulate(size, k, rt.tabulate(size, j, pair(j, k)))
    assert a == b and a != flipped
    bounds = ((rt.succ(t), size), (rt.succ(j), size))
    assert rt.at(rt.at(a, t, bounds), j, bounds) == pair(t, j)
    seq = rt.tabulate(size, j, row(j))
    guarded = rt.tabulate(t, k, rt.at(seq, k))
    assert rt.normalize(guarded, bounds) == rt.tabulate(t, j, row(j))


def test_keep_tensor_and_integer_arithmetic_distinct():
    tensor = rt.Term('input_row', (rt.var('t'),), 'x')
    assert rt.prim('add', (tensor, rt.lit(0))) != tensor
    assert rt.lit(False) != rt.lit(0)
    assert rt.lit(-0.0) != rt.lit(0.0)
