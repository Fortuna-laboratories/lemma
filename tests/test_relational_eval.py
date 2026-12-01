"""The induction evaluator admits rewrites only on the tensor axes and index domain it proves."""
import pytest

from lemma import control, relational_terms as rt
from lemma.relational_eval import Evaluator, ListValue, Rows
from lemma.source import Unsupported


def _rows():
    n, i = rt.var('N'), rt.var('i')
    return n, Rows(rt.tabulate(n, i, rt.Term('input_row', (i,), 0)))


def test_symbolic_reads_require_a_proven_bound_even_if_value_is_unused():
    n, x = _rows()
    i = rt.var('i')
    ev = Evaluator(control.Program(()), ((rt.succ(i), n),))
    env = {'x': x, 'i': i}
    null = control.Expr('literal', arg=None)
    batch = control.Expr('slice', (null, null, null))

    def read(index):
        return control.Expr('index', (control.Expr('local', arg='x'), control.Expr('pack', (batch, index))))

    assert ev.expr(read(control.Expr('local', arg='i')), env) == rt.Term('input_row', (i,), 0)
    length = control.Expr('index', (control.Expr('shape', (control.Expr('local', arg='x'),)),
                                    control.Expr('literal', arg=1)))
    with pytest.raises(Unsupported, match='in-bounds'):
        ev.block((control.Bind('unused', read(length)),), env)


def test_only_feature_reductions_and_independent_rows_lift():
    _, x = _rows()
    ev = Evaluator(control.Program(()))
    local = control.Expr('local', arg='x')
    env = {'x': x, 'row': rt.Term('input_row', (rt.lit(0),), 0)}
    def mean(axis):
        return control.Expr('mean', (local, control.Expr('literal', arg=axis),
                                      control.Expr('literal', arg=True)), ('keepdim',))
    assert isinstance(ev.expr(mean(-1), env), Rows)
    with pytest.raises(Unsupported, match='independent rows'):
        ev.expr(mean(1), env)
    # A rank-two operand broadcasts differently against [B,T,D] and [B,D].
    with pytest.raises(Unsupported, match='independent rows'):
        ev.expr(control.Expr('add', (local, control.Expr('local', arg='row'))), env)


def test_local_list_slice_has_an_independent_mutable_container():
    row = rt.Term('input_row', (rt.lit(0),), 0)
    rows = ListValue(rt.singleton(row))
    env = {'rows': rows, 'row': row}
    ev = Evaluator(control.Program(()))
    null = control.Expr('literal')
    sl = control.Expr('slice', (null, control.Expr('literal', arg=1), null))
    local = control.Expr('local', arg='rows')
    ev.block((control.Bind('copy', control.Expr('index', (local, sl))),
              control.Bind('copy', control.Expr('append', (control.Expr('local', arg='copy'),
                                                           control.Expr('local', arg='row'))))), env)
    assert rows.seq == rt.singleton(row)
    assert env['copy'].seq == rt.append(rows.seq, row)
