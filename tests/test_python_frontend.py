"""Checks on the live-Python side of the Bend compiler's input boundary."""
import inspect
from types import FunctionType

import pytest

import lemma as lm
from lemma.python_frontend import Argument, Binary, Local, Negative, capture, signature
from lemma.source import Unsupported


def expression(bias, /, matrix):
    """Keep operand order and argument positions when ranks differ."""
    return -(bias + matrix) * matrix


def test_reification_uses_loaded_parameter_order():
    program = capture(expression, dict(matrix=lm.ones(3, 5), bias=lm.ones(5)))
    assert program.parameters == ("bias", "matrix")
    assert [i.shape for i in program.inputs] == [(5,), (3, 5)]
    assert program.shape == (3, 5)
    assert program.expr == Binary("*", Negative(Binary("+", Argument(0), Argument(1))), Argument(1))
    with pytest.raises(TypeError):
        signature(expression).bind(bias=None, matrix=None)


def test_reflected_dispatch_and_operator_replacement(monkeypatch):
    class Other(lm.Tensor):
        def __radd__(self, value):
            return value

    x = lm.ones(3, 5)
    with pytest.raises(Unsupported, match="plain real"):
        capture(expression, dict(bias=lm.ones(5), matrix=Other(x._v)))
    monkeypatch.setattr(lm.Tensor, "__add__", lm.Tensor.__mul__)
    with pytest.raises(Unsupported, match="operators"):
        capture(expression, dict(bias=lm.ones(5), matrix=x))


def test_rejects_mismatched_runtime_shapes_and_kinds():
    for bias, matrix in [(lm.ones(3), lm.ones(3, 2)),
                         (lm.ones(2), lm.ones(0, 2)),
                         (lm.tensor([1, 2]), lm.ones(3, 2)),
                         (lm.ones(2), lm.ones(2))]:
        with pytest.raises(Unsupported):
            capture(expression, dict(bias=bias, matrix=matrix))


def test_stale_source_cannot_change_operator(tmp_path):
    path = tmp_path / "changing.py"
    source = "def changing(matrix, bias):\n    return matrix + bias\n"
    path.write_text(source)
    namespace = {}
    exec(compile(source, str(path), "exec"), namespace)
    path.write_text(source.replace("+", "*"))
    with pytest.raises(Unsupported, match="source does not reproduce"):
        capture(namespace["changing"], dict(matrix=lm.ones(3, 2), bias=lm.ones(2)))


def test_rejects_modified_metadata_and_synthetic_signatures(monkeypatch):
    # A different exception table changes which exceptions a bytecode program
    # catches, even if its instruction bytes and constants are identical.
    code = expression.__code__
    fn = FunctionType(code.replace(co_exceptiontable=b"\x80\x01\x00\x00"), globals())
    with pytest.raises(Unsupported, match="source does not reproduce"):
        capture(fn, dict(bias=lm.ones(2), matrix=lm.ones(3, 2)))
    monkeypatch.setattr(expression, "__signature__", inspect.Signature(), raising=False)
    with pytest.raises(Unsupported, match="plain Python function"):
        signature(expression)


@pytest.mark.skipif(not hasattr(signature, "__annotate__"), reason="requires deferred annotations")
def test_annotation_reader_does_not_invoke_deferred_code():
    def annotated(matrix: pytest.fail("annotation was evaluated")):
        return -matrix

    with pytest.raises(Unsupported, match="unannotated"):
        signature(annotated)


def test_all_executed_statements_must_be_accounted_for():
    def extra_statement(matrix):
        matrix.assign(matrix)
        return -matrix

    def identity(matrix):
        return matrix

    def call(matrix):
        return matrix.sqrt()

    for fn in (extra_statement, identity, call):
        with pytest.raises(Unsupported):
            capture(fn, {"matrix": lm.ones(1, 2)})


def test_rebinding_uses_old_rhs_and_distinct_lexical_slots():
    def affine(matrix, bias):
        scale = -bias
        bias = matrix + scale
        scale = scale * bias
        return scale + bias

    program = capture(affine, {"matrix": lm.ones(2, 3), "bias": lm.ones(3)})
    assert program.bindings == (Negative(Argument(1)), Binary("+", Argument(0), Local(0)),
                                Binary("*", Local(1), Local(0)))
    assert program.expr == Binary("+", Local(0), Local(1))


def test_alias_and_dead_input_do_not_create_a_matrix_result():
    def alias(matrix):
        x = matrix
        y = x
        return y

    def drops_matrix(matrix, bias):
        x = -matrix
        return -bias

    with pytest.raises(Unsupported, match="computed tensor"):
        capture(alias, {"matrix": lm.ones(2, 3)})
    with pytest.raises(Unsupported, match="result must be a matrix"):
        capture(drops_matrix, {"matrix": lm.ones(2, 3), "bias": lm.ones(3)})


def test_unused_arguments_keep_their_declared_slots():
    def unused(bias, matrix):
        return -matrix

    program = capture(unused, {"bias": lm.ones(3), "matrix": lm.ones(2, 3)})
    assert program.expr == Negative(Argument(1))
    assert list(program.inputs) == program.materialize().inputs
    assert len(program.inputs) == 2


def test_local_must_be_defined_before_read():
    def forward_read(matrix):
        next_value = previous + matrix
        previous = -matrix
        return next_value

    with pytest.raises(Unsupported, match="bound names"):
        capture(forward_read, {"matrix": lm.ones(1, 2)})


def test_repeated_squaring_refuses_exponential_ir_size(tmp_path):
    path = tmp_path / "squaring.py"
    text = "def squared(x):\n" + "    x = x * x\n" * 25 + "    return x\n"
    path.write_text(text)
    namespace = {}
    exec(compile(text, str(path), "exec"), namespace)
    program = capture(namespace["squared"], {"x": lm.ones(2, 2)})
    with pytest.raises(Unsupported, match="expanded IR"):
        program.materialize()


def test_dense_reuses_one_projection_after_rebinding():
    def shared(x, w):
        y = x @ w
        z = y
        y = y.relu()
        return z + y

    from lemma.python_frontend import DenseRef

    program = capture(shared, dict(x=lm.ones(3, 5), w=lm.ones(5, 2)))
    assert [step.op for step in program.steps] == ["@", "relu", "+"]
    assert program.steps[-1].operands == (DenseRef(0, True), DenseRef(1, True))
    definitions = program.materialize().defs
    assert [d.shape for d in definitions] == [(3, 2)] * 3
    assert (definitions[-1].body.a.tensor, definitions[-1].body.b.tensor) == (definitions[0].name, definitions[1].name)


def test_dense_rechecks_relu_before_using_a_cached_kernel(monkeypatch):
    def activation(x):
        return x.relu()

    compiled = lm.compile(activation, model="test/model", effort="high", verified_source=True)
    x = lm.ones(2, 3)
    source = capture(activation, {"x": x})
    from lemma import core
    compiled.kernels[source, core.real_dtype()] = object()
    monkeypatch.setattr(lm.Tensor, "relu", lm.Tensor.sqrt)

    with pytest.raises(Unsupported, match="operators"):
        compiled(x)
