"""1. The reference interpreter: every tensor op against plain numpy."""
import numpy as np
import pytest

import lemma as lm
from lemma import core, einsum, rearrange
import lemma.nn.functional as F

from conftest import T, close


# -- creation -----------------------------------------------------------------

def test_tensor_kinds_and_values():
    r = lm.tensor([[1.5, 2.0], [3.0, -4.0]])
    assert r.kind == "real" and r.shape == (2, 2) and r.ndim == 2
    close(r, [[1.5, 2.0], [3.0, -4.0]])
    i = lm.tensor([2, 4, 3, 7])
    assert i.kind == "index" and i.shape == (4,)
    assert i.numpy().tolist() == [2, 4, 3, 7]
    with pytest.raises(ValueError):
        lm.tensor([1, -1])


def test_zeros_ones_item():
    close(lm.zeros(2, 3), np.zeros((2, 3)))
    close(lm.ones(4), np.ones(4))
    close(lm.zeros((2, 2)), np.zeros((2, 2)))
    assert lm.ones().shape == () and lm.ones().item() == 1.0
    with pytest.raises(ValueError):
        lm.ones(2).item()


def test_numpy_returns_a_copy():
    a = T([1.0, 2.0])
    a.numpy()[0] = 99.0
    close(a, [1.0, 2.0])


# -- elementwise ----------------------------------------------------------------

BINOPS = [
    ("add", lambda a, b: a + b),
    ("sub", lambda a, b: a - b),
    ("mul", lambda a, b: a * b),
    ("div", lambda a, b: a / b),
]


@pytest.mark.parametrize("name,op", BINOPS, ids=[n for n, _ in BINOPS])
@pytest.mark.parametrize("sa,sb", [
    ((3, 4), (3, 4)),
    ((3, 4), (4,)),
    ((4,), (3, 4)),
    ((3, 1), (1, 4)),
    ((2, 3, 4), (3, 1)),
    ((1,), (2, 3)),
    ((), (2, 3)),
    ((2, 1, 4), (5, 1)),
])
def test_binary_broadcasting(rng, name, op, sa, sb):
    a = rng.uniform(0.5, 2.0, sa)
    b = rng.uniform(0.5, 2.0, sb)
    close(op(T(a), T(b)), op(a, b))


def test_broadcast_mismatch_raises():
    with pytest.raises(ValueError):
        T(np.ones((3, 4))) + T(np.ones((3,)))


@pytest.mark.parametrize("c", [2.5, -3, 0.1])
def test_scalar_operands_both_sides(rng, c):
    a = rng.uniform(0.5, 2.0, (2, 3))
    t = T(a)
    close(t + c, a + c)
    close(c + t, c + a)
    close(t - c, a - c)
    close(c - t, c - a)
    close(t * c, a * c)
    close(c * t, c * a)
    close(t / c, a / c)
    close(c / t, c / a)
    close(-t, -a)


def test_unary_functions(rng):
    a = rng.uniform(0.5, 2.0, (3, 4))
    t = T(a)
    close(t.exp(), np.exp(a))
    close(t.log(), np.log(a))
    close(t.sqrt(), np.sqrt(a))
    b = rng.normal(size=(3, 4))
    close(T(b).relu(), np.maximum(b, 0))
    close(F.relu(T(b)), np.maximum(b, 0))
    close(T([-1.0, 0.0, 2.0]).relu(), [0.0, 0.0, 2.0])


def test_arithmetic_on_index_tensor_is_rejected():
    with pytest.raises(TypeError):
        lm.tensor([1, 2]) + 1.0
    with pytest.raises(TypeError):
        T([1.0, 2.0]) + lm.tensor([1, 2])


# -- reductions -------------------------------------------------------------------

@pytest.mark.parametrize("dim", [None, 0, 1, 2, -1, -2, -3])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_and_mean(rng, dim, keepdim):
    a = rng.normal(size=(2, 3, 4))
    t = T(a)
    close(t.sum(dim, keepdim=keepdim), a.sum(axis=dim, keepdims=keepdim))
    close(t.mean(dim, keepdim=keepdim), a.mean(axis=dim, keepdims=keepdim))


def test_sum_of_scalar_and_unit_axes(rng):
    close(T(3.5).sum(), 3.5)
    a = rng.normal(size=(1, 5, 1))
    close(T(a).sum(0), a.sum(0))
    close(T(a).sum(2, keepdim=True), a.sum(2, keepdims=True))
    close(T(a).mean(1), a.mean(1))


def test_sum_dim_out_of_range():
    with pytest.raises(IndexError):
        T(np.ones((2, 3))).sum(2)
    with pytest.raises(IndexError):
        T(np.ones((2, 3))).sum(-3)


# -- shape --------------------------------------------------------------------------

@pytest.mark.parametrize("start,end", [(0, -1), (1, -1), (0, 1), (1, 2), (2, 3), (1, 1), (-2, -1)])
def test_flatten(rng, start, end):
    a = rng.normal(size=(2, 3, 4, 5))
    s, e = start % 4, end % 4
    expected = a.reshape(a.shape[:s] + (-1,) + a.shape[e + 1:])
    close(T(a).flatten(start, end), expected)


def test_flatten_default_is_everything(rng):
    a = rng.normal(size=(2, 3, 4))
    close(T(a).flatten(), a.reshape(-1))


def test_pick(rng):
    a = rng.normal(size=(4, 5))
    y = np.array([0, 4, 2, 2])
    close(T(a).pick(lm.tensor(y)), a[np.arange(4), y])
    b = rng.normal(size=(2, 3, 5))
    yy = rng.integers(0, 5, size=(2, 3))
    close(T(b).pick(lm.tensor(yy)), np.take_along_axis(b, yy[..., None], axis=-1)[..., 0])
    c = rng.normal(size=(6,))
    close(T(c).pick(lm.tensor(3)), c[3])


def test_pick_checks_its_arguments(rng):
    a = T(rng.normal(size=(4, 5)))
    with pytest.raises(TypeError):
        a.pick(T([0.0, 1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        a.pick(lm.tensor([0, 1, 2]))
    with pytest.raises(IndexError):
        a.pick(lm.tensor([0, 1, 2, 5]))        # every lookup is in bounds


# -- einsum ---------------------------------------------------------------------------

EINSUMS = [
    ("b t d, b s d -> b t s", "btd,bsd->bts", [(2, 3, 4), (2, 5, 4)]),
    ("i j, j k -> i k", "ij,jk->ik", [(3, 4), (4, 5)]),
    ("i j, j -> i", "ij,j->i", [(3, 4), (4,)]),
    ("i, i ->", "i,i->", [(6,), (6,)]),
    ("i, j -> i j", "i,j->ij", [(3,), (4,)]),
    ("i j -> j i", "ij->ji", [(3, 4)]),
    ("b i, o i -> b o", "bi,oi->bo", [(4, 5), (3, 5)]),
    ("i j, j k, k l -> i l", "ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)]),
    ("b t d, b s d -> t s", "btd,bsd->ts", [(2, 3, 4), (2, 5, 4)]),   # the shared B is summed
    ("a b c d, c d -> a b", "abcd,cd->ab", [(2, 3, 4, 5), (4, 5)]),
]


@pytest.mark.parametrize("pattern,np_pattern,shapes", EINSUMS, ids=[e[1] for e in EINSUMS])
def test_einsum_string(rng, pattern, np_pattern, shapes):
    arrs = [rng.normal(size=s) for s in shapes]
    close(einsum(pattern, *[T(a) for a in arrs]), np.einsum(np_pattern, *arrs))


def test_einsum_string_rejections(rng):
    a, b = T(rng.normal(size=(3, 4))), T(rng.normal(size=(5, 6)))
    with pytest.raises(ValueError, match="sizes"):
        einsum("i j, j k -> i k", a, b)
    with pytest.raises(ValueError, match="names 2 inputs"):
        einsum("i j, j k -> i k", a)
    with pytest.raises(ValueError, match="not an input axis"):
        einsum("i j -> i j z", a)
    with pytest.raises(ValueError, match="repeated in the output"):
        einsum("i j -> i i j", a)
    with pytest.raises(ValueError, match="axis names"):
        einsum("i j k -> i", a)


# -- rearrange ---------------------------------------------------------------------------

def test_rearrange_string(rng):
    a = rng.normal(size=(2, 3, 4))
    close(rearrange(T(a), "b t d -> b d t"), a.transpose(0, 2, 1))
    close(rearrange(T(a), "b t d -> d b t"), a.transpose(2, 0, 1))
    close(rearrange(T(a), "b t d -> b (t d)"), a.reshape(2, 12))
    close(rearrange(T(a), "b t d -> (b t d)"), a.reshape(24))
    close(rearrange(T(a), "b t d -> (d b) t"), a.transpose(2, 0, 1).reshape(8, 3))
    close(rearrange(T(a), "b t d -> b (d t)"), a.transpose(0, 2, 1).reshape(2, 12))
    x = rng.normal(size=(2, 3, 4, 5))
    close(rearrange(T(x), "b h w c -> b (h w) c"), x.reshape(2, 12, 5))


def test_rearrange_string_rejections(rng):
    a = T(rng.normal(size=(2, 3, 4)))
    with pytest.raises(ValueError):
        rearrange(a, "b t d -> b d")           # never drops an axis
    with pytest.raises(ValueError):
        rearrange(a, "b t d -> b t d t")       # never repeats one
    with pytest.raises(ValueError):
        rearrange(a, "b t d -> b t z")
    with pytest.raises(ValueError):
        rearrange(a, "b t -> t b")


# -- rand ------------------------------------------------------------------------------------

M64 = (1 << 64) - 1


def splitmix(stream: int, i: int) -> float:
    """splitmix64's finalizer on (stream + 1) * golden + i, in exact Python integers."""
    x = (i + (stream + 1) * 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    x ^= x >> 31
    return (x >> 11) / float(1 << 53)


def test_rand_uniform_is_splitmix64():
    for stream in (0, 1, 7, 12345):
        got = core.rand_uniform(stream, np.arange(50))
        assert got.tolist() == [splitmix(stream, i) for i in range(50)]


def test_rand_is_a_function_of_seed_and_element():
    lm.manual_seed(5)
    a = lm.rand(3, 4).numpy()
    b = lm.rand(3, 4).numpy()           # the next stream
    assert a.shape == (3, 4)
    assert a.reshape(-1).tolist() == [splitmix(5, i) for i in range(12)]
    assert b.reshape(-1).tolist() == [splitmix(6, i) for i in range(12)]
    assert not np.array_equal(a, b)
    lm.manual_seed(5)
    assert np.array_equal(lm.rand(3, 4).numpy(), a)
    assert np.array_equal(lm.rand(12).numpy(), b.reshape(-1))     # element i depends on its flat index only
    lm.manual_seed(6)
    assert np.array_equal(lm.rand((3, 4)).numpy(), b)


def test_rand_range_and_spread():
    lm.manual_seed(3)
    a = lm.rand(100, 100).numpy()
    assert a.min() >= 0.0 and a.max() < 1.0
    assert abs(a.mean() - 0.5) < 0.01
    assert abs(a.var() - 1 / 12) < 0.005
    hist, _ = np.histogram(a, bins=10, range=(0, 1))
    assert hist.min() > 850 and hist.max() < 1150
    assert len(np.unique(a)) == a.size


# -- functional ---------------------------------------------------------------------------------

def test_softmax_log_softmax_cross_entropy(rng):
    a = rng.normal(size=(4, 5))
    e = np.exp(a)
    sm = e / e.sum(-1, keepdims=True)
    close(F.softmax(T(a)), sm)
    close(F.log_softmax(T(a)), np.log(sm))
    y = np.array([0, 4, 2, 2])
    close(F.cross_entropy(T(a), lm.tensor(y)), -np.log(sm[np.arange(4), y]).mean())
    e0 = np.exp(a)
    close(F.softmax(T(a), dim=0), e0 / e0.sum(0, keepdims=True))


def test_handles_are_immutable_values(rng):
    a = rng.normal(size=(3,))
    t = T(a)
    u = t + 1.0
    t.assign(T(a * 2))
    close(u, a + 1.0)           # u is a value: it did not move with t
    close(t, a * 2)
    with pytest.raises(ValueError):
        t.assign(T(np.ones(4)))


# -- core.evaluate and core.normalize on hand-built definitions ---------------------------------------

def loops(d: core.Def, env: dict) -> np.ndarray:
    """What a definition means, one element at a time, with explicit Python loops."""
    from lemma.core import Add, Const, Fn, IBin, IConst, IRead, IVar, Mul, Neg, Read, Select, Sum

    def gi(x, e):
        if isinstance(x, IVar):
            return e[x.name]
        if isinstance(x, IConst):
            return x.value
        if isinstance(x, IBin):
            a, b = gi(x.a, e), gi(x.b, e)
            return a + b if x.op == "+" else a * b if x.op == "*" else a // b if x.op == "//" else a % b
        assert isinstance(x, IRead)
        return int(env[x.tensor][tuple(gi(y, e) for y in x.idx)])

    def g(x, e):
        if isinstance(x, Const):
            return x.value
        if isinstance(x, Read):
            return float(env[x.tensor][tuple(gi(y, e) for y in x.idx)])
        if isinstance(x, Add):
            return g(x.a, e) + g(x.b, e)
        if isinstance(x, Mul):
            return g(x.a, e) * g(x.b, e)
        if isinstance(x, Neg):
            return -g(x.a, e)
        if isinstance(x, Fn):
            return {"exp": np.exp, "relu": lambda v: max(v, 0.0)}[x.name](g(x.a, e))
        if isinstance(x, Sum):
            total = g(x.init, e)
            for k in range(x.size):
                total += g(x.body, {**e, x.var: k})
            return total
        assert isinstance(x, Select)
        return g(x.a, e) if gi(x.i, e) == gi(x.j, e) else g(x.b, e)

    out = np.zeros(d.shape)
    for idx in np.ndindex(*d.shape):
        out[idx] = g(d.body, dict(zip(d.vars, idx)))
    return out


def _nested_sums():
    from lemma.core import Add, Const, Def, Fn, IConst, IVar, Mul, Neg, Read, Select, Sum

    def r(t, *vs):
        return Read(t, tuple(IVar(v) if isinstance(v, str) else IConst(v) for v in vs))

    inner = Sum("j", 5, r("b", "j"))
    return {
        # the regression: the outer body does not mention k, but contains a sum of its own
        "outer variable unused": Def("o", ("i",), (3,), Sum("k", 7, inner)),
        "outer variable unused, scalar": Def("o", (), (), Sum("k", 7, inner)),
        "outer variable unused, same sizes": Def("o", ("i",), (5,), Sum("k", 5, inner)),
        "outer variable unused, two output axes": Def("o", ("i", "l"), (3, 5), Sum("k", 4, inner)),
        "outer variable unused, body reads the output index": Def("o", ("i",), (3,), Sum("k", 7, Sum("j", 4, r("a", "i", "j")))),
        "three deep, only the middle one used": Def("o", ("i",), (5,), Sum("k", 5, Sum("j", 5, Sum("l", 5, r("b", "j"))))),
        "three deep, only the inner one used": Def("o", ("i",), (5,), Sum("k", 3, Sum("j", 4, Sum("l", 5, r("b", "l"))))),
        "three deep, only the outer one used": Def("o", ("i",), (5,), Sum("k", 5, Sum("j", 4, Sum("l", 3, r("b", "k"))))),
        "three deep, none used": Def("o", ("i",), (3,), Sum("k", 5, Sum("j", 4, Sum("l", 3, r("c", "i"))))),
        "inner sum times a term in the outer variable": Def("o", ("i",), (3,), Sum("k", 4, Mul(inner, r("a", "i", "k")))),
        "inner sum plus a term in the outer variable": Def("o", ("i",), (3,), Sum("k", 4, Add(inner, r("a", "i", "k")))),
        "inner sum as the start value": Def("o", ("i",), (3,), Sum("k", 4, r("a", "i", "k"), inner)),
        "inner start value in the outer variable": Def("o", (), (), Sum("k", 5, Sum("j", 5, r("b", "j"), r("b", "k")))),
        "inner sum under a function": Def("o", ("i",), (3,), Sum("k", 7, Fn("relu", Neg(inner)))),
        "inner sum in a select": Def("o", ("i",), (3,), Sum("k", 3, Select(IVar("i"), IVar("k"), inner, Const(1.0)))),
        "sums over one element": Def("o", ("i",), (3,), Sum("k", 1, Sum("j", 5, r("b", "j")))),
        "inner sum over one element": Def("o", ("i",), (3,), Sum("k", 5, Sum("j", 1, r("b", "k")))),
        "unit output axis": Def("o", ("i", "l"), (1, 3), Sum("k", 5, Sum("j", 1, Sum("m", 5, r("b", "m"))))),
        "constant body": Def("o", ("i",), (3,), Sum("k", 7, Sum("j", 5, Const(0.5)))),
        "two sibling sums": Def("o", ("i",), (3,), Sum("k", 7, Mul(inner, Sum("l", 3, r("c", "l"))))),
    }


@pytest.mark.parametrize("case", list(_nested_sums()))
def test_nested_sums_against_explicit_loops(case, rng):
    d = _nested_sums()[case]
    env = {"a": rng.normal(size=(3, 4)), "b": rng.normal(size=(5,)), "c": rng.normal(size=(3,))}
    got = core.evaluate(d, env)
    assert got.shape == d.shape and got.dtype == np.float64
    np.testing.assert_allclose(got, loops(d, env), rtol=1e-12, atol=1e-12)


def test_nested_sum_with_an_unused_outer_variable_by_hand():
    from lemma.core import Def, IVar, Read, Sum
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    d = Def("o", ("i",), (3,), Sum("k", 7, Sum("j", 5, Read("b", (IVar("j"),)))))
    assert core.evaluate(d, {"b": b}).tolist() == [105.0, 105.0, 105.0]      # 7 * (1 + 2 + 3 + 4 + 5)
    p = core.Program([core.Input("b", (5,))], [d], ["o"])
    assert core.run(p, {"b": b})["o"].tolist() == [105.0, 105.0, 105.0]
    assert core.run(core.normalize(p), {"b": b})["o"].tolist() == [105.0, 105.0, 105.0]


def test_recip_of_a_constant_zero_does_not_raise():
    """1 / 0 on the interpreter is inf, as it is elementwise; it is not a Python ZeroDivisionError."""
    from lemma.core import Const, Def, Fn, IVar, Mul, Read
    assert np.isposinf(core.evaluate(Def("o", (), (), Fn("recip", Const(0.0))), {}))
    got = core.evaluate(Def("o", ("i",), (3,), Fn("recip", Const(0.0))), {})
    assert got.shape == (3,) and np.isposinf(got).all()
    c = np.array([1.0, -2.0, 4.0])
    got = core.evaluate(Def("o", ("i",), (3,), Mul(Read("c", (IVar("i"),)), Fn("recip", Const(0.0)))), {"c": c})
    assert got.tolist() == [np.inf, -np.inf, np.inf]
    assert core.evaluate(Def("o", (), (), Fn("recip", Const(4.0))), {}) == 0.25
    # the same thing from the surface
    assert np.isposinf((T([1.0, 2.0]) / lm.zeros(2)).numpy()).all()
    assert np.isposinf((1.0 / lm.zeros(2)).numpy()).all()
    assert np.isposinf((lm.ones(2) / lm.zeros()).numpy()).all()


def _const_program(c):
    from lemma.core import Const, Def, IVar, Input, Mul, Program, Read
    return Program([Input("a", (2,))], [Def("o", ("i",), (2,), Mul(Read("a", (IVar("i"),)), Const(c)))], ["o"])


@pytest.mark.parametrize("c", [1e-60, -1e-60, 1e-46, 1e60, -1e60, 3.5e38])
def test_normalize_keeps_constants_of_any_size(c):
    """A constant is a real: no number type bounds it (a reader refuses a CUDA literal that
    would be inf or 0 on the GPU, as `kernels` does)."""
    assert core.normalize(_const_program(c)).defs[0].body.b == core.Const(c)


@pytest.mark.parametrize("c", [float("inf"), float("nan")])
def test_normalize_refuses_constants_that_are_not_reals(c):
    with pytest.raises(ValueError, match="is not a finite real"):
        core.normalize(_const_program(c))


@pytest.mark.parametrize("c", [0.0, -0.0, 1e-45, 1e-38, -1e-30, 3.4e38, -3.4e38, 0.1, 1e-8])
def test_normalize_reads_a_constant_as_the_real_it_stands_for(c):
    body = core.normalize(_const_program(c)).defs[0].body
    if c == 0.0:
        assert body == core.Const(0.0)                       # a * 0 is 0
    else:
        # the same constant whether float, double or bfloat16 wrote it down
        assert body.b == core.Const(core.real_literal(float(np.float32(c)))) == core.Const(core.real_literal(c))


def test_select_and_narrow_match_numpy():
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    x = T(data)
    np.testing.assert_array_equal(x.select(1, -1).numpy(), data[:, -1])
    np.testing.assert_array_equal(x.narrow(-1, -3, 2).numpy(), data[..., 1:3])
    assert x.narrow(1, 3, 0).shape == (2, 0, 4)
    with pytest.raises(IndexError):
        x.select(1, 3)
    with pytest.raises(IndexError):
        x.narrow(1, 2, 2)


def test_tensor_slices_match_numpy():
    data = np.arange(24, dtype=float).reshape(2, 3, 4)
    x = T(data)
    for key in ((slice(None), slice(2)), (1, slice(-2, 20), -1), (slice(2, 1),)):
        np.testing.assert_array_equal(x[key].numpy(), data[key])
