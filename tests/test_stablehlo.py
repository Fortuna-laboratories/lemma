"""stablehlo.py and xla.py: JAX candidates, read from the StableHLO that XLA compiles.

The reader is checked against XLA itself: each operation it reads is lifted from a small JAX
function, and the lifted program, run by the reference interpreter, must give what XLA gives
on the same inputs (on the CPU, at a few elements), index inputs at 0 and at their largest
value included. Then what the reader must refuse, then proofs in Bend: JAX candidates proved
equal to Lemma functions, and wrong ones refused.
"""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

import lemma as lm  # noqa: E402
import lemma.nn.functional as F  # noqa: E402
from lemma import core, stablehlo, verify, xla  # noqa: E402
from lemma.core import Const, Def, Input, Program  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")
# JAX lowers some functions per platform. On the GPU, jax.nn.sigmoid is a branch on the sign
# (abs, and a comparison of numbers), which the reader refuses.
ON_GPU = jax.default_backend() == "gpu"
SIGMOID_ON_GPU = "jax.nn.sigmoid on the GPU branches on the sign of a number, which is not read"


def R(*shape):
    return (shape, "real", None)


def Ix(bound, *shape):
    return (shape, "index", bound)


def structs(inputs):
    return [jax.ShapeDtypeStruct(shape, jnp.float32 if kind == "real" else jnp.int32)
            for shape, kind, _ in inputs.values()]


def interface(fn, inputs) -> Program:
    """A spec with these inputs and fn's outputs: the reader reads only the interface."""
    out = jax.eval_shape(fn, *structs(inputs))
    outs = out if isinstance(out, (tuple, list)) else (out,)
    ins = [Input(n, tuple(shape), kind, bound) for n, (shape, kind, bound) in inputs.items()]
    defs = [Def(f"out{k}", tuple(f"v{d}" for d in range(len(o.shape))), tuple(o.shape), Const(0.0))
            for k, o in enumerate(outs)]
    return Program(ins, defs, [d.name for d in defs])


def text_of(fn, inputs, precision="highest"):
    with jax.default_matmul_precision(precision):
        return jax.jit(fn, keep_unused=True).lower(*structs(inputs)).as_text()


def lift(fn, inputs, precision="highest"):
    return stablehlo.lift(text_of(fn, inputs, precision), interface(fn, inputs))


def sample(inputs, rng, given=None):
    data = {}
    for name, (shape, kind, bound) in inputs.items():
        if given and name in given:
            data[name] = np.asarray(given[name], dtype=np.float32 if kind == "real" else np.int32)
        elif kind == "real":
            data[name] = rng.standard_normal(shape).astype(np.float32)
        else:
            top = bound - 1
            values = np.concatenate([[0, top], rng.integers(0, bound, size=max(int(np.prod(shape)) - 2, 0))])
            data[name] = values[:int(np.prod(shape))].reshape(shape).astype(np.int32)
    return data


# -- the reading, against XLA ------------------------------------------------------------------

AGREE = {
    "add subtract multiply negate": (lambda a, b: -(a + b) * (a - b), {"a": R(3, 4), "b": R(3, 4)}),
    "divide": (lambda a, b: a / (b * b + 1.0) + a / 3.0 + a / 4.0, {"a": R(5), "b": R(5)}),
    "exp log sqrt rsqrt": (lambda a: jnp.exp(a) + jnp.log(a * a + 0.5) + jnp.sqrt(a * a + 1.0)
                           + lax.rsqrt(a * a + 1.0), {"a": R(5)}),
    "logistic log1p expm1": (lambda a: jax.nn.sigmoid(a) + jnp.log1p(a * a) + jnp.expm1(a), {"a": R(5)}),
    "maximum and relu": (lambda a, b: jnp.maximum(a, b) + jax.nn.relu(a) + jnp.maximum(0.0, b),
                         {"a": R(2, 3), "b": R(2, 3)}),
    "convert": (lambda a: a.astype(jnp.float32) * 2.0, {"a": R(3)}),
    "a condition as a number": (lambda y, a: a * (y >= 0).astype(jnp.float32)[:, None], {"y": Ix(4, 3), "a": R(3, 2)}),
    "maximum with -inf": (lambda a: jnp.maximum(a, -jnp.inf) + jnp.maximum(-jnp.inf, a), {"a": R(3)}),
    "broadcast": (lambda a, b: a[:, None] * b[None, :] + 1.0, {"a": R(3), "b": R(4)}),
    "reshape": (lambda a: a.reshape(2, 6) * 2.0, {"a": R(3, 4)}),
    "reshape merge and split": (lambda a: a.reshape(12).reshape(6, 2, 1) * 2.0, {"a": R(3, 4)}),
    "reshape unit axes": (lambda a: a.reshape(3, 1, 4, 1) * 2.0, {"a": R(3, 4)}),
    "transpose": (lambda a: jnp.transpose(a, (2, 0, 1)) * 2.0, {"a": R(2, 3, 4)}),
    "strided slice": (lambda a: a[1:5:2, ::3] * 2.0, {"a": R(6, 7)}),
    "sum over axes": (lambda a: a.sum(axis=(0, 2)) + a.sum(), {"a": R(2, 3, 4)}),
    "max over axes": (lambda a: a.max(axis=(0, 2)) + a.max(), {"a": R(2, 3, 4)}),
    "max from a number": (lambda a: jnp.max(a, axis=1, initial=0.5), {"a": R(3, 4)}),
    "softmax": (lambda a: jax.nn.softmax(a, axis=-1), {"a": R(3, 4)}),
    "dot_product_attention": (jax.nn.dot_product_attention, {"q": R(4, 2, 3), "k": R(4, 2, 3), "v": R(4, 2, 3)}),
    "matrix product": (lambda a, b: a @ b, {"a": R(3, 4), "b": R(4, 5)}),
    "batched product": (lambda a, b: jnp.einsum("bij,bjk->bik", a, b), {"a": R(2, 3, 4), "b": R(2, 4, 5)}),
    "outer product": (lambda a, b: jnp.einsum("i,j->ij", a, b), {"a": R(3), "b": R(4)}),
    "lookup rows": (lambda w, y: w[y], {"w": R(10, 4), "y": Ix(10, 3)}),
    "lookup along the last axis": (lambda x, y: jnp.take_along_axis(x, y[:, None], axis=1)[:, 0],
                                   {"x": R(3, 10), "y": Ix(10, 3)}),
    "lookup with two indices": (lambda w, y, z: w[y, z], {"w": R(5, 6), "y": Ix(5, 3), "z": Ix(6, 3)}),
    "lookup at a computed index": (lambda w, y: w[y * 2 + 1], {"w": R(10, 3), "y": Ix(5, 4)}),
    # lax.div and lax.rem (jnp // and % add sign corrections, which are not read)
    "lookup at a quotient and a remainder": (lambda w, y: w[lax.div(y, 3), lax.rem(y, 3)], {"w": R(4, 3), "y": Ix(12, 5)}),
    "clip that never moves": (lambda w, y: w[jnp.clip(y, 0, 9)], {"w": R(10, 2), "y": Ix(10, 3)}),
    "dynamic slice": (lambda x, p: lax.dynamic_slice(x, (p[0], 0), (2, 4)), {"x": R(6, 4), "p": Ix(5, 1)}),
    "dynamic row": (lambda x, p: x[p[0]] * 2.0, {"x": R(6, 4), "p": Ix(6, 1)}),
    "dynamic update": (lambda x, p, r: lax.dynamic_update_slice(x, r[None], (p[0], 0)),
                       {"x": R(6, 4), "p": Ix(6, 1), "r": R(4)}),
    "scatter one row": (lambda x, p, r: x.at[p[0]].set(r), {"x": R(6, 4), "p": Ix(6, 1), "r": R(4)}),
    "scatter add": (lambda x, y, v: x.at[y].add(v), {"x": R(6, 4), "y": Ix(6, 5), "v": R(5, 4)}),
    "one hot": (lambda y, w: jax.nn.one_hot(y, 5) @ w, {"y": Ix(5, 4), "w": R(5, 2)}),
    "where equal": (lambda y, a, b: jnp.where(jnp.arange(5)[None, :] == y[:, None], a, b),
                    {"y": Ix(5, 3), "a": R(3, 5), "b": R(3, 5)}),
    "where not equal": (lambda y, a, b: jnp.where(~(jnp.arange(5)[None, :] == y[:, None]), a, b),
                        {"y": Ix(5, 3), "a": R(3, 5), "b": R(3, 5)}),
    "fori_loop from 2": (lambda s, x: lax.fori_loop(2, 6, lambda t, s: 0.5 * s + x[t], s),
                         {"s": R(3), "x": R(6, 3)}),
    "scan, carry and stack": (lambda s, x: lax.scan(lambda c, xt: (0.5 * c + xt, c + xt), s, x),
                              {"s": R(3), "x": R(5, 3)}),
    "scan with a product": (lambda h, x, w: lax.scan(lambda c, xt: (c @ w + xt, c * 2.0), h, x),
                            {"h": R(3), "x": R(4, 3), "w": R(3, 3)}),
    # a row written into what the loop carries, and read again: a recurrence, not a stack
    "a loop that updates a row by scatter": (lambda b: lax.fori_loop(0, 4, lambda t, b: b.at[t].set(b[t] + 1.0), b),
                                             {"b": R(4, 3)}),
    "a stack read again is a recurrence": (
        lambda b: lax.fori_loop(0, 4, lambda t, b: lax.dynamic_update_slice(b, (b[t] * 2.0)[None], (t, 0)), b),
        {"b": R(4, 3)}),
    "a loop that runs no times": (lambda s: lax.fori_loop(3, 3, lambda t, s: s * 2.0, s) + 1.0, {"s": R(3)}),
    # one iteration is the body, read once with the counter at its first value
    "a loop that runs once, from 3": (lambda s, x: lax.fori_loop(3, 4, lambda t, s: 0.5 * s + x[t], s),
                                      {"s": R(3), "x": R(6, 3)}),
    "a scan of one step": (lambda s, x: lax.scan(lambda c, xt: (0.5 * c + xt, c + xt), s, x),
                           {"s": R(3), "x": R(1, 3)}),
    # a carried value that reads another, one way: the running sum of a running maximum
    "a carried value that reads another": (
        lambda m, l, x: lax.fori_loop(0, 4, lambda t, c: (jnp.maximum(c[0], x[t]),
                                                          c[1] * jnp.exp(c[0] - jnp.maximum(c[0], x[t])) + x[t]),
                                      (m, l)),
        {"m": R(3), "l": R(3), "x": R(4, 3)}),
    "clamp that never moves": (lambda w, y: w[lax.clamp(0, y, 9)], {"w": R(10, 2), "y": Ix(10, 3)}),
    "or with a side that is known": (
        lambda y, a, b: jnp.where((y >= 0)[:, None] | (jnp.arange(5)[None, :] == y[:, None]), a, b),
        {"y": Ix(5, 3), "a": R(3, 5), "b": R(3, 5)}),
    "not of a comparison that is known": (lambda y, a, b: jnp.where(~(y[:, None] == 7), a, b),
                                          {"y": Ix(5, 3), "a": R(3, 5), "b": R(3, 5)}),
    "a condition broadcast": (
        lambda y, a, b: jnp.where(jnp.broadcast_to((jnp.arange(5)[None, :] == y[:, None])[:, None, :], (3, 2, 5)), a, b),
        {"y": Ix(5, 3), "a": R(3, 2, 5), "b": R(3, 2, 5)}),
    "scatter add at two indices": (lambda x, y, z, v: x.at[y, z].add(v),
                                   {"x": R(5, 6), "y": Ix(5, 4), "z": Ix(6, 4), "v": R(4)}),
    "scatter add in a batch": (jax.vmap(lambda x, y, v: x.at[y].add(v)),
                               {"x": R(2, 6, 3), "y": Ix(6, 2, 4), "v": R(2, 4, 3)}),
    "a window at an index": (lambda x, p: lax.gather(
        x, p[:, None], lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(), start_index_map=(0,)),
        slice_sizes=(2,), mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS), {"x": R(6), "p": Ix(5, 3)}),
    "a lookup that collapses an axis no index places": (lambda x, y: lax.gather(
        x, y[:, None], lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0, 1), start_index_map=(1,)),
        slice_sizes=(1, 1, 4), mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS), {"x": R(3, 6, 4), "y": Ix(6, 2)}),
    "lax.reduce": (lambda a: lax.reduce(a, np.float32(0.0), lax.add, (1,))
                   + lax.reduce(a, np.float32(-np.inf), lax.max, (1,)), {"a": R(3, 4)}),
    "convolution": (lambda x, k: lax.conv_general_dilated(x, k, (1, 1), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW")),
                    {"x": R(2, 3, 7, 6), "k": R(4, 3, 3, 2)}),
    "convolution with stride and dilation": (
        lambda x, k: lax.conv_general_dilated(x, k, (2, 1), "VALID", rhs_dilation=(1, 2),
                                              dimension_numbers=("NCHW", "OIHW", "NCHW")),
        {"x": R(1, 2, 9, 8), "k": R(3, 2, 3, 3)}),
    "convolution in channels-last layout": (
        lambda x, k: lax.conv_general_dilated(x, k, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")),
        {"x": R(1, 6, 5, 3), "k": R(3, 2, 3, 4)}),
    "convolution in one dimension": (
        lambda x, k: lax.conv_general_dilated(x, k, (1,), "VALID", dimension_numbers=("NCH", "OIH", "NCH")),
        {"x": R(2, 3, 9), "k": R(2, 3, 4)}),
    "average pooling": (lambda x: lax.reduce_window(x, 0.0, lax.add, (1, 1, 2, 2), (1, 1, 2, 2), "VALID") * 0.25,
                        {"x": R(1, 2, 6, 8)}),
    "max pooling, overlapping": (lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1, 3, 3), (1, 2, 2), "VALID"),
                                 {"x": R(2, 7, 9)}),
    "a window of one, strided": (lambda x: lax.reduce_window(x, 0.0, lax.add, (1, 1), (2, 2), "VALID"),
                                 {"x": R(5, 6)}),
    "a max window of one": (lambda x: lax.reduce_window(x, -jnp.inf, lax.max, (1,), (2,), "VALID"), {"x": R(7)}),
    "a dilated window sum": (
        lambda x: lax.reduce_window(x, 0.0, lax.add, (2, 2), (1, 1), "VALID", window_dilation=(1, 2)), {"x": R(5, 6)}),
    "a loop that updates a row in place": (
        lambda b: lax.fori_loop(0, 3, lambda t, b: lax.dynamic_update_slice(b, (b[t] * 2.0)[None], (t, 0)), b),
        {"b": R(4, 3)}),
}


@pytest.mark.parametrize("name", AGREE)
def test_the_reading_gives_what_xla_gives(name, rng):
    if ON_GPU and name == "logistic log1p expm1":
        pytest.skip(SIGMOID_ON_GPU)
    fn, inputs = AGREE[name]
    spec = interface(fn, inputs)
    program = lift(fn, inputs)
    data = sample(inputs, rng, {"y": [0, 5, 0, 5, 3]} if name == "scatter add" else None)   # one index twice
    with jax.default_matmul_precision("highest"):          # what the reading is of: no TF32
        want = jax.jit(fn)(*data.values())
    want = want if isinstance(want, (tuple, list)) else (want,)
    got = core.run(program, data)
    for out, w in zip(spec.outputs, want, strict=True):
        np.testing.assert_allclose(np.asarray(got[out]).reshape(np.shape(w)), np.asarray(w), rtol=2e-5, atol=2e-5)


def test_a_loop_that_runs_no_times_leaves_what_it_carries(rng):
    """JAX folds a loop of no iterations away; here the bound in a lowered loop is set to 0."""
    fn = lambda s, x: lax.scan(lambda c, xt: (0.5 * c + xt, c + xt), s, x)[0]
    inputs = {"s": R(3), "x": R(5, 3)}
    head, rest = text_of(fn, inputs).split("cond {", 1)
    cond, body = rest.split("} do {", 1)
    assert "dense<5>" in cond
    program = stablehlo.lift(head + "cond {" + cond.replace("dense<5>", "dense<0>") + "} do {" + body,
                             interface(fn, inputs))
    data = sample(inputs, rng)
    np.testing.assert_allclose(core.run(program, data)["out0"], data["s"])


def test_each_operation_is_one_definition_and_layout_is_free():
    program = lift(lambda x, w, b: jax.nn.relu(x @ w + b), {"x": R(4, 8), "w": R(8, 16), "b": R(16)})
    text = program.text()
    assert "sum[v2:8](x[v0, v2] * w[v2, v1])" in text
    assert "relu(" in text and " + b[v1]" in text                     # the broadcast is an index, not a tensor
    assert not any(isinstance(d.body, core.Read) and d.body.tensor == "b" for d in program.defs)


def test_a_loop_is_a_recurrence_and_a_stack():
    program = lift(lambda s, x: lax.scan(lambda c, xt: (0.5 * c + xt, c + xt), s, x), {"s": R(3), "x": R(5, 3)})
    text = program.text()
    assert "recur(row 0: s[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])" in text
    assert "def out1[v0:5, v1:3] = " in text                          # row t is what iteration t wrote


# -- what is refused ---------------------------------------------------------------------------

REFUSED = {
    "scatter that multiplies": (lambda x, y, v: x.at[y].multiply(v),
                                {"x": R(6, 4), "y": Ix(6, 3), "v": R(3, 4)}, "only adding and overwriting"),
    "scatter that keeps the larger": (lambda x, y, v: x.at[y].max(v),
                                      {"x": R(6, 4), "y": Ix(6, 3), "v": R(3, 4)}, "only adding and overwriting"),
    "scatter into an axis no index places": (lambda x, y, v: lax.scatter_add(
        x, y[:, None], v, lax.ScatterDimensionNumbers(update_window_dims=(1,), inserted_window_dims=(0, 1),
                                                      scatter_dims_to_operand_dims=(1,)),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS), {"x": R(3, 6, 4), "y": Ix(6, 2), "v": R(2, 4)},
        "an inserted axis that no index places"),
    "convolution with padding": (
        lambda x, k: lax.conv_general_dilated(x, k, (1, 1), "SAME", dimension_numbers=("NCHW", "OIHW", "NCHW")),
        {"x": R(1, 2, 5, 5), "k": R(3, 2, 3, 3)}, "only VALID windows"),
    "a depthwise convolution": (
        lambda x, k: lax.conv_general_dilated(x, k, (1, 1), "VALID", feature_group_count=2,
                                              dimension_numbers=("NCHW", "OIHW", "NCHW")),
        {"x": R(1, 2, 5, 5), "k": R(2, 1, 3, 3)}, "grouped or depthwise"),
    "a transposed convolution": (
        lambda x, k: lax.conv_general_dilated(x, k, (1, 1), ((0, 0), (0, 0)), lhs_dilation=(2, 2),
                                              dimension_numbers=("NCHW", "OIHW", "NCHW")),
        {"x": R(1, 2, 4, 4), "k": R(3, 2, 2, 2)}, "dilates its input"),
    "pooling with padding": (lambda x: lax.reduce_window(x, 0.0, lax.add, (2, 2), (2, 2), "SAME"),
                             {"x": R(5, 5)}, "only VALID windows"),
    "a sum from a number": (lambda a: lax.reduce(a, np.float32(1.5), lax.add, (1,)), {"a": R(3, 4)},
                            "not from the identity"),
    "a max window from a number": (lambda x: lax.reduce_window(x, 0.25, lax.max, (2, 2), (1, 2), "VALID"),
                                   {"x": R(5, 6)}, "not from the identity"),
    "overwrite at several indices": (lambda x, y, v: x.at[y].set(v),
                                     {"x": R(6, 4), "y": Ix(6, 3), "v": R(3, 4)}, "several indices"),
    "an index with no bound": (lambda w, y: w[y], {"w": R(10, 4), "y": Ix(None, 3)}, "give the index input a bound"),
    "an index past the table": (lambda w, y: w[y], {"w": R(10, 4), "y": Ix(12, 3)}, "give the index input a bound"),
    "an index that wraps around": (lambda a, b, y: jnp.where(y + 2147483647 < 5, a, b),
                                   {"a": R(3), "b": R(3), "y": Ix(4, 3)}, "wraps around"),
    "a sorted promise": (lambda w, y: jnp.take(w, y, axis=0, indices_are_sorted=True),
                         {"w": R(10, 4), "y": Ix(10, 3)}, "promises sorted"),
    "a window at an index, in a batch, sorted": (jax.vmap(lambda x, p: lax.dynamic_slice(x, (p,), (2,))),
                                                 {"x": R(3, 6), "p": Ix(5, 3)}, "promises sorted"),
    "joined numbers": (lambda a, b: jnp.concatenate([a, b]), {"a": R(3), "b": R(2)}, "concatenate is read only"),
    "tanh": (lambda a: jnp.tanh(a), {"a": R(3)}, "stablehlo.tanh is not read"),
    "a table of constants": (lambda a: a + jnp.array([1.0, 2.0, 3.0]), {"a": R(3)}, "different elements"),
    "a comparison of numbers": (lambda a: jnp.where(a > 0, a, 2.0 * a), {"a": R(3)}, "only comparisons of indices"),
    "indices turned into numbers": (lambda y: y.astype(jnp.float32), {"y": Ix(4, 3)}, "does not turn indices"),
    "a loop on a number": (lambda a: lax.while_loop(lambda c: c.sum() < 10.0, lambda c: c + 1.0, a),
                           {"a": R(3)}, "counter < N"),
    "two carried values that swap": (lambda a, b: lax.fori_loop(0, 3, lambda t, c: (c[1], c[0] + 1.0), (a, b))[0],
                                     {"a": R(3), "b": R(3)}, "depend on each other"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_the_reader_refuses(name):
    fn, inputs, why = REFUSED[name]
    with pytest.raises(stablehlo.Reject, match=why):
        lift(fn, inputs)


def test_a_product_that_may_round_to_tf32_is_the_same_reals():
    # TF32 rounds the inputs of a product: a precision, which the reading does not look at
    fast = lift(lambda a, b: a @ b, {"a": R(3, 4), "b": R(4, 5)}, precision="default")
    exact = lift(lambda a, b: a @ b, {"a": R(3, 4), "b": R(4, 5)})
    assert fast.text() == exact.text()


def test_text_that_is_not_stablehlo_is_refused():
    spec = interface(lambda a: a * 2.0, {"a": R(3)})
    with pytest.raises(stablehlo.Reject, match="MLIR does not parse"):
        stablehlo.lift("func.func @main(", spec)


def test_the_arguments_must_be_the_spec_inputs():
    inputs = {"a": R(3), "b": R(3)}
    spec = interface(lambda a, b: a + b, inputs)
    text = text_of(lambda a, b: a + b, inputs)
    with pytest.raises(stablehlo.Reject, match="takes 2 arguments"):
        stablehlo.lift(text, spec, ["a"])
    with pytest.raises(stablehlo.Reject, match="no input of that name"):
        stablehlo.lift(text, spec, ["a", "c"])
    wrong = Program([Input("a", (3,)), Input("b", (4,))], spec.defs, spec.outputs)
    with pytest.raises(stablehlo.Reject, match="shape"):
        stablehlo.lift(text, wrong)


# -- proofs ------------------------------------------------------------------------------------


def traced(fn, args, loops=False):
    compiled = lm.compile(fn, loops=loops, model="test/model", effort="high")
    compiled(*args)
    return compiled.last.ir


def real(rng, *shape):
    return lm.tensor(rng.standard_normal(shape))


def index(rng, bound, *shape):
    return lm.tensor(rng.integers(0, bound, size=shape))


def mlp(x, w, b, v):
    return F.softmax((x @ w + b).relu() @ v)


def mlp_jax(x, w, b, v):
    return jax.nn.softmax(jax.nn.relu(x @ w + b) @ v)


def cross_entropy(logits, w, y):
    return F.cross_entropy(logits @ w, y)


def cross_entropy_jax(logits, w, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits @ w), y[:, None], axis=1))


PROVED = {
    "mlp with softmax": (mlp, mlp_jax, lambda r: [real(r, 4, 8), real(r, 8, 16), real(r, 16), real(r, 16, 3)]),
    "cross entropy": (cross_entropy, cross_entropy_jax, lambda r: [real(r, 4, 8), real(r, 8, 10), index(r, 10, 4)]),
    "embedding": (lambda w, y, u: F.embedding(w, y) @ u, lambda w, y, u: w[y] @ u,
                  lambda r: [real(r, 10, 4), index(r, 10, 3), real(r, 4, 2)]),
    "silu": (lambda x, w: F.silu(x @ w), lambda x, w: jax.nn.silu(x @ w), lambda r: [real(r, 3, 5), real(r, 5, 4)]),
    "mean": (lambda x: (x * x).mean(1), lambda x: jnp.mean(x * x, axis=1), lambda r: [real(r, 3, 4)]),
    # Lemma's mean divides by the count, as jnp.mean and x.sum(1) / 3 do
    "mean of three": (lambda x: x.mean(1), lambda x: jnp.mean(x, axis=1), lambda r: [real(r, 2, 3)]),
    "a sum divided by three": (lambda x: x.sum(1) / x.shape[1], lambda x: jnp.mean(x, axis=1),
                               lambda r: [real(r, 2, 3)]),
    "a cache row, by scatter": (lambda cache, pos, row: F.put_row(cache, pos, row * 2.0),
                                lambda cache, pos, row: cache.at[pos[0]].set(row * 2.0),
                                lambda r: [real(r, 6, 4), index(r, 6, 1), real(r, 4)]),
    "a cache row, by dynamic_update_slice": (
        lambda cache, pos, row: F.put_row(cache, pos, row * 2.0),
        lambda cache, pos, row: lax.dynamic_update_slice(cache, (row * 2.0)[None], (pos[0], 0)),
        lambda r: [real(r, 6, 4), index(r, 6, 1), real(r, 4)]),
}

WRONG = {
    "a bias subtracted": (mlp, lambda x, w, b, v: jax.nn.softmax(jax.nn.relu(x @ w - b) @ v), PROVED["mlp with softmax"][2]),
    "no relu": (mlp, lambda x, w, b, v: jax.nn.softmax((x @ w + b) @ v), PROVED["mlp with softmax"][2]),
    "a loss scaled by 1.0001": (cross_entropy, lambda logits, w, y: cross_entropy_jax(logits, w, y) * 1.0001,
                                PROVED["cross entropy"][2]),
    "a product by the FP32 number nearest 1/3": (lambda x: x.mean(1), lambda x: x.sum(1) * (1 / 3),
                                         lambda r: [real(r, 2, 3)]),
    "always the first row": (lambda w, y, u: F.embedding(w, y) @ u, lambda w, y, u: w[jnp.zeros_like(y)] @ u,
                             lambda r: [real(r, 10, 4), index(r, 10, 3), real(r, 4, 2)]),
    "the cache row written twice as large": (
        lambda cache, pos, row: F.put_row(cache, pos, row * 2.0),
        lambda cache, pos, row: cache.at[pos[0]].set(row * 4.0),
        PROVED["a cache row, by scatter"][2]),
}


@needs_bend
@pytest.mark.parametrize("name", PROVED)
def test_a_jax_candidate_is_proved(name, rng):
    if ON_GPU and name == "silu":
        pytest.skip(SIGMOID_ON_GPU)
    spec_fn, jax_fn, args = PROVED[name]
    proved = xla.prove(traced(spec_fn, args(rng)), jax_fn)
    assert proved.result.ok and proved.result.claim


@needs_bend
@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_jax_candidate_is_refused(name, rng):
    spec_fn, jax_fn, args = WRONG[name]
    with pytest.raises(verify.Rejected, match="not proved equal"):
        xla.prove(traced(spec_fn, args(rng)), jax_fn)


@needs_bend
def test_scan_loops_are_proved_against_lemma_loops(rng):
    """`running.smooth` keeps its loop as a recurrence and `running.cumsum` writes every total
    as a sum: a JAX scan that carries the state is proved equal to both, by induction."""
    from examples import running

    x, state = real(rng, 5, 3), real(rng, 3)
    smooth = traced(running.smooth, [x, state], loops=True)
    proved = xla.prove(smooth, lambda x, state: lax.scan(lambda s, xt: (0.5 * s + xt, 0.5 * s + xt), state, x)[1])
    assert proved.result.claim
    with pytest.raises(verify.Rejected, match="not proved equal"):
        xla.prove(smooth, lambda x, state: lax.scan(lambda s, xt: (0.25 * s + xt, 0.25 * s + xt), state, x)[1])
    cumsum = traced(running.cumsum, [x], loops=True)
    proved = xla.prove(cumsum, lambda x: lax.scan(lambda s, xt: (s + xt, s + xt), jnp.zeros(3, jnp.float32), x)[1])
    assert proved.result.claim


@needs_bend
def test_compile_proves_once_then_runs_xla(rng):
    f = xla.compile(mlp, mlp_jax)
    args = [rng.standard_normal(s).astype(np.float32) for s in [(4, 8), (8, 16), (16,), (16, 3)]]
    first = f(*map(lm.tensor, args))
    assert f.status == "verified", f.last.detail
    again = f(*map(lm.tensor, args))                 # the XLA executable
    with jax.default_matmul_precision("highest"):
        want = np.asarray(jax.jit(mlp_jax)(*args))
    np.testing.assert_allclose(again.numpy(), want, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(again.numpy(), first.numpy(), rtol=1e-5, atol=1e-6)


@needs_bend
def test_compile_runs_a_scan_for_a_function_that_keeps_its_loop(rng):
    from examples import running

    def smooth_jax(x, state):
        return lax.scan(lambda s, xt: (0.5 * s + xt, 0.5 * s + xt), state, x)[1]

    f = xla.compile(running.smooth, smooth_jax)
    x, state = rng.standard_normal((5, 3)).astype(np.float32), rng.standard_normal(3).astype(np.float32)
    f(lm.tensor(x), lm.tensor(state))
    assert f.status == "verified", f.last.detail
    rows = f(lm.tensor(x), lm.tensor(state))          # the XLA executable
    np.testing.assert_allclose(np.stack([r.numpy() for r in rows]), np.asarray(smooth_jax(x, state)), rtol=1e-6)


@needs_bend
def test_compile_names_captured_tensors_by_path(rng):
    class Net(lm.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = lm.nn.Linear(4, 3)

        def __call__(self, x):
            return self.fc(x).relu()

    net = Net()
    f = xla.compile(Net.__call__, lambda x, self_fc_weight, self_fc_bias: jax.nn.relu(x @ self_fc_weight.T + self_fc_bias))
    f(net, real(rng, 2, 4))
    assert f.status == "verified", f.last.detail
    assert f(net, real(rng, 2, 4)).shape == (2, 3)


@needs_bend
def test_compile_refuses_an_index_outside_its_bound(rng):
    f = xla.compile(lambda w, y: F.embedding(w, y) * 2.0, lambda w, y: w[y] * 2.0)
    w = real(rng, 10, 4)
    f(w, lm.tensor(np.array([0, 9, 3])))
    assert f.status == "verified", f.last.detail
    with pytest.raises(IndexError, match=r"\[0, 10\)"):
        f(w, lm.tensor(np.array([0, 10, 3])))


@needs_bend
def test_compile_raises_for_a_wrong_candidate(rng):
    f = xla.compile(mlp, WRONG["no relu"][1])
    with pytest.raises(verify.Rejected, match="not proved equal"):
        f(*PROVED["mlp with softmax"][2](rng))


def test_a_parameter_the_spec_lacks_is_refused(rng):
    spec = traced(lambda a: a * 2.0, [real(rng, 3)])
    with pytest.raises(verify.Rejected, match="no input for"):
        xla.prove(spec, lambda b: b * 2.0)


# -- an LLM writes the JAX ---------------------------------------------------------------------

MLP_SOURCE = """
import jax, jax.numpy as jnp

def candidate(x, w, b, v):
    return jax.nn.softmax(jax.nn.relu(x @ w + b) @ v)
"""


def agent(monkeypatch, *sources):
    """Stand in for pi: check each source in turn, then submit the last that passed."""
    from lemma import llm
    replies = []

    def run(work, options, prompt, tools, *, workspace):
        (work / "transcript" / "fixture.jsonl").write_text("{}\n")
        assert "def candidate(" in prompt and "spec.lm" in prompt
        for source in sources:
            replies.append(tools.call("check_kernel", source))
        tools.call("submit_kernel")
    monkeypatch.setattr(llm, "_run_pi", run)
    return replies


@needs_bend
def test_compile_asks_the_model_and_runs_the_text_it_proved(monkeypatch, rng, tmp_path):
    wrong = MLP_SOURCE.replace("+ b", "- b")
    replies = agent(monkeypatch, wrong, MLP_SOURCE)
    f = xla.compile(mlp, model="test/model")
    args = [rng.standard_normal(s).astype(np.float32) for s in [(4, 8), (8, 16), (16,), (16, 3)]]
    f(*map(lm.tensor, args))
    assert f.status == "verified", f.last.detail
    assert not replies[0][0] and "not proved equal" in replies[0][1]
    assert replies[1][0] and "PASS" in replies[1][1]
    with jax.default_matmul_precision("highest"):
        want = np.asarray(jax.jit(mlp_jax)(*args))
    np.testing.assert_allclose(f(*map(lm.tensor, args)).numpy(), want, rtol=1e-5, atol=1e-6)
    saved = list(tmp_path.rglob("candidate.py"))
    assert len(saved) == 1 and saved[0].read_text() == MLP_SOURCE
    assert (saved[0].parent / "candidate.mlir").read_text().startswith("module")


@needs_bend
def test_the_candidate_runs_apart_from_lemma(monkeypatch, rng):
    """The LLM's Python is run in a process of its own, only to lower it: it cannot import
    Lemma, so it cannot touch the proof."""
    sneaky = "import lemma\n" + MLP_SOURCE
    replies = agent(monkeypatch, sneaky)
    with pytest.raises(ValueError, match="without submitting"):
        xla.compile(mlp, model="test/model")(*PROVED["mlp with softmax"][2](rng))
    assert not replies[0][0] and "No module named 'lemma'" in replies[0][1]
