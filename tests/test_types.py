"""4. Axis types: the README's claims, checked at the call.

Everything typed is defined at module level (annotations are evaluated in the
module's namespace; a failure to evaluate them silently disables the checks,
which `test_checks_are_active` guards against)."""
from typing import Any

import numpy as np
import pytest

import lemma as lm
from lemma import Index, Mul, Scalar, ShapeError, Tensor, einsum, nn, optim, rearrange, types
import lemma.nn.functional as F

from conftest import T, close


class LinearNet[In, Hid, Out](nn.Module):
    def __init__(self, i: int, h: int, o: int):
        super().__init__()
        self.l1: nn.Linear[In, Hid] = nn.Linear(i, h)
        self.l2: nn.Linear[Hid, Out] = nn.Linear(h, o)

    def __call__[B](self, x: Tensor[B, In]) -> Tensor[B, Out]:
        x = F.relu(self.l1(x))
        return self.l2(x)


class Broken[In, Hid, Out](nn.Module):
    """Declares one Hid axis but builds layers that disagree about its size."""

    def __init__(self):
        super().__init__()
        self.l1: nn.Linear[In, Hid] = nn.Linear(6, 4)
        self.l2: nn.Linear[Hid, Out] = nn.Linear(5, 3)

    def __call__[B](self, x: Tensor[B, In]) -> Tensor[B, Any]:
        return self.l1(x)


def step[B, C, H, W, Hid, Cls](
    model: LinearNet[Mul[C, H, W], Hid, Cls], opt: optim.Adam,
    x: Tensor[B, C, H, W], y: Index[Cls, B],
) -> Scalar:
    opt.zero_grad()
    flat = rearrange[B, Mul[C, H, W]](x)
    loss = F.cross_entropy(model(flat), y)
    loss.backward()
    opt.step()
    return loss


def make(i=12, h=5, o=3):
    model = LinearNet(i, h, o)
    return model, optim.Adam(model.parameters(), lr=0.01)


XS = (4, 1, 3, 4)                     # B, C, H, W with C*H*W = 12
YS = [2, 0, 1, 2]


@pytest.fixture(params=["checked", "compiled"])
def typed_step(request):
    """The typed README step, both as a plain checked function and under @lm.compile."""
    return types.checked(step) if request.param == "checked" else lm.compile(step, model="test/model", effort="high")


def test_checks_are_active():
    assert types.checked(step) is not step
    assert LinearNet.__call__ is not LinearNet.__dict__["__call__"].__wrapped__


def test_typed_step_accepts_matching_sizes(typed_step):
    model, opt = make()
    loss = typed_step(model, opt, lm.rand(*XS), lm.tensor(YS))
    assert loss.shape == () and np.isfinite(loss.item())


def test_flattened_size_mismatch(typed_step):
    """The README's headline: the compiler is what checks 784 == 1 * 28 * 28."""
    model, opt = make(i=13)
    with pytest.raises(ShapeError, match=r"1 \* 3 \* 4 = 12, but the axis has size 13"):
        typed_step(model, opt, lm.rand(*XS), lm.tensor(YS))


def test_readme_sizes_784():
    model = LinearNet(783, 16, 10)
    opt = optim.Adam(model.parameters())
    with pytest.raises(ShapeError, match="784"):
        types.checked(step)(model, opt, lm.rand(2, 1, 28, 28), lm.tensor([2, 4]))


def test_batch_axis_mismatch_between_x_and_y(typed_step):
    model, opt = make()
    with pytest.raises(ShapeError, match="axis B"):
        typed_step(model, opt, lm.rand(*XS), lm.tensor([2, 0, 1]))


def test_index_range(typed_step):
    model, opt = make()
    with pytest.raises(ShapeError, match="below Cls = 3"):
        typed_step(model, opt, lm.rand(*XS), lm.tensor([2, 0, 1, 3]))


def test_index_and_real_are_distinct_kinds(typed_step):
    model, opt = make()
    with pytest.raises(ShapeError, match="index tensor"):
        typed_step(model, opt, lm.rand(*XS), T([2.0, 0.0, 1.0, 2.0]))
    with pytest.raises(ShapeError):
        typed_step(model, opt, lm.tensor(np.zeros(XS, dtype=int)), lm.tensor(YS))


def test_wrong_rank(typed_step):
    model, opt = make()
    with pytest.raises(ShapeError, match="expected 4 axes"):
        typed_step(model, opt, lm.rand(4, 3, 4), lm.tensor(YS))


def test_wrong_module_class(typed_step):
    _, opt = make()
    with pytest.raises(ShapeError, match="expected LinearNet"):
        typed_step(nn.Linear(12, 3), opt, lm.rand(*XS), lm.tensor(YS))


def test_module_input_axis():
    model, _ = make()
    assert model(lm.rand(7, 12)).shape == (7, 3)
    with pytest.raises(ShapeError, match="axis In"):
        model(lm.rand(7, 11))
    with pytest.raises(ShapeError):
        model(lm.rand(7, 2, 6))


def test_module_axes_must_agree_across_attributes():
    with pytest.raises(ShapeError, match="Hid"):
        Broken()(lm.rand(2, 6))


def test_linear_is_typed():
    lin = nn.Linear(3, 5)
    assert lin(lm.rand(2, 7, 3)).shape == (2, 7, 5)
    with pytest.raises(ShapeError, match="axis I"):
        lin(lm.rand(2, 7, 4))


def test_same_axis_twice_is_free():
    """A square weight is Linear[I, O] with I and O bound to the same size."""
    lin = nn.Linear(4, 4)
    assert lin(lm.rand(2, 4)).shape == (2, 4)


# -- einsum -------------------------------------------------------------------------

@types.checked
def attention[B, T_, S, D](q: Tensor[B, T_, D], k: Tensor[B, S, D]) -> Tensor[B, T_, S]:
    return einsum[B, T_, S](q, k)


@types.checked
def attention_dropping_s[B, T_, S, D](q: Tensor[B, T_, D], k: Tensor[B, S, D]):
    return einsum[B, T_](q, k)


@types.checked
def diagonal[I](x: Tensor[I, I]):
    return einsum[I](x)


@types.checked
def matmul_untagged[I, J, K](a: Tensor[I, J], b):
    return einsum[I, K](a, b)


@types.checked
def batched_dot[*Bs, N](a: Tensor[*Bs, N], b: Tensor[*Bs, N]) -> Tensor[*Bs]:
    return einsum[*Bs](a, b)


def test_typed_einsum_matches_numpy(rng):
    q, k = rng.normal(size=(2, 3, 5)), rng.normal(size=(2, 4, 5))
    close(attention(T(q), T(k)), np.einsum("btd,bsd->bts", q, k))
    k2 = rng.normal(size=(2, 3, 5))                     # self-attention shape: T == S is free
    close(attention(T(q), T(k2)), np.einsum("btd,bsd->bts", q, k2))


def test_typed_einsum_rejects_axis_in_one_input_only(rng):
    with pytest.raises((ShapeError, ValueError), match="axis S appears in one input only"):
        attention_dropping_s(T(rng.normal(size=(2, 3, 5))), T(rng.normal(size=(2, 4, 5))))
    with pytest.raises(ValueError, match="appears in one input only"):
        einsum("b t d, b s d -> b t", T(rng.normal(size=(2, 3, 5))), T(rng.normal(size=(2, 4, 5))))
    with pytest.raises(ValueError, match="appears in one input only"):
        einsum("b t -> b", T(rng.normal(size=(2, 3))))


def test_einsum_rejects_repeated_axis_in_one_input(rng):
    with pytest.raises((ShapeError, ValueError), match="repeated within one input"):
        diagonal(T(rng.normal(size=(3, 3))))
    with pytest.raises(ValueError, match="repeated within one input"):
        einsum("i i -> i", T(rng.normal(size=(3, 3))))
    with pytest.raises(ValueError, match="repeated within one input"):
        einsum("i i, i j -> j", T(rng.normal(size=(3, 3))), T(rng.normal(size=(3, 3))))


def test_typed_einsum_needs_annotated_inputs(rng):
    with pytest.raises(ShapeError, match="annotate"):
        matmul_untagged(T(rng.normal(size=(2, 3))), T(rng.normal(size=(3, 4))))
    with pytest.raises(ShapeError, match="annotate"):
        einsum[Any](T(rng.normal(size=(2, 3))))


def test_typed_einsum_with_variadic_batch(rng):
    a, b = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 3, 4))
    close(batched_dot(T(a), T(b)), (a * b).sum(-1))
    close(batched_dot(T(a[0, 0]), T(b[0, 0])), (a[0, 0] * b[0, 0]).sum())
    with pytest.raises(ShapeError, match=r"\*Bs"):
        batched_dot(T(a), T(rng.normal(size=(3, 2, 4))))


# -- rearrange ------------------------------------------------------------------------

@types.checked
def swap[B, T_, D](x: Tensor[B, T_, D]) -> Tensor[B, D, T_]:
    return rearrange[B, D, T_](x)


@types.checked
def merge[B, H, W, C](x: Tensor[B, H, W, C]) -> Tensor[B, Mul[H, W], C]:
    return rearrange[B, Mul[H, W], C](x)


@types.checked
def merge_reversed[B, H, W, C](x: Tensor[B, H, W, C]) -> Tensor[B, Mul[W, H], C]:
    return rearrange[B, Mul[W, H], C](x)


@types.checked
def drops[B, T_, D](x: Tensor[B, T_, D]):
    return rearrange[B, D](x)


@types.checked
def repeats[B, T_, D](x: Tensor[B, T_, D]):
    return rearrange[B, T_, D, T_](x)


@types.checked
def merges_and_repeats[B, T_, D](x: Tensor[B, T_, D]):
    return rearrange[B, Mul[T_, D], D](x)


@types.checked
def invents[B, T_, D, Z](x: Tensor[B, T_, D]):
    return rearrange[B, T_, D, Z](x)


def test_typed_rearrange_matches_numpy(rng):
    a = rng.normal(size=(2, 3, 4))
    close(swap(T(a)), a.transpose(0, 2, 1))
    x = rng.normal(size=(2, 3, 4, 5))
    close(merge(T(x)), x.reshape(2, 12, 5))
    close(merge_reversed(T(x)), x.transpose(0, 2, 1, 3).reshape(2, 12, 5))


def test_rearrange_never_drops_an_axis(rng):
    a = T(rng.normal(size=(2, 3, 4)))
    with pytest.raises(ShapeError, match="never drops"):
        drops(a)
    with pytest.raises(ShapeError):
        repeats(a)
    with pytest.raises(ShapeError):
        merges_and_repeats(a)
    with pytest.raises(ShapeError, match="not an axis of the input"):
        invents(a)
    with pytest.raises(ValueError):
        rearrange(a, "b t d -> b d")


# -- helper types -----------------------------------------------------------------------

@types.checked
def any_axes[B](x: Tensor[B, Any, Any], y: Tensor[B]) -> Tensor[B, Any]:
    return x.sum(1)


@types.checked
def variadic[*Bs, N](x: Tensor[*Bs, N], y: Tensor[*Bs]) -> Tensor[*Bs]:
    return x.sum(-1) + y


@types.checked
def variadic_middle[A, *Bs, Z](x: Tensor[A, *Bs, Z], y: Tensor[A, Z]) -> Tensor[A, *Bs]:
    return x.sum(-1)


def test_any_is_one_axis_of_any_size(rng):
    assert any_axes(lm.rand(2, 3, 4), lm.rand(2)).shape == (2, 4)
    assert any_axes(lm.rand(2, 9, 1), lm.rand(2)).shape == (2, 1)
    with pytest.raises(ShapeError, match="expected 3 axes"):
        any_axes(lm.rand(2, 3), lm.rand(2))             # Any is exactly one axis
    with pytest.raises(ShapeError, match="axis B"):
        any_axes(lm.rand(2, 3, 4), lm.rand(3))          # and it does not loosen the other axes


def test_variadic_batch_axes(rng):
    a = rng.normal(size=(2, 3, 4))
    close(variadic(T(a), T(np.ones((2, 3)))), a.sum(-1) + 1)
    close(variadic(T(a[0]), T(np.ones(3))), a[0].sum(-1) + 1)
    close(variadic(T(a[0, 0]), T(1.0)), a[0, 0].sum() + 1)          # *Bs may be empty
    with pytest.raises(ShapeError, match=r"\*Bs is \[2, 3\] elsewhere, but \[3, 2\] here"):
        variadic(T(a), T(np.ones((3, 2))))
    with pytest.raises(ShapeError, match=r"\*Bs"):
        variadic(T(a), T(np.ones((3,))))
    with pytest.raises(ShapeError, match="at least 1"):
        variadic(T(1.0), T(1.0))


def test_variadic_in_the_middle(rng):
    a = rng.normal(size=(2, 3, 5, 4))
    close(variadic_middle(T(a), T(np.ones((2, 4)))), a.sum(-1))
    with pytest.raises(ShapeError, match="axis Z"):
        variadic_middle(T(a), T(np.ones((2, 5))))


@types.checked
def wrong_return_size[B, T_, D](x: Tensor[B, T_, D]) -> Tensor[B, D]:
    return x.sum(2)                     # that is Tensor[B, T_]


@types.checked
def wrong_return_rank[B, T_, D](x: Tensor[B, T_, D]) -> Tensor[B, D]:
    return x


@types.checked
def not_a_scalar(x: Tensor) -> Scalar:
    return x.sum(0)


@types.checked
def returns_index[B](x: Tensor[B], y: Index[Any, B]) -> Tensor[B]:
    return y


def test_wrong_return_shape(rng):
    with pytest.raises(ShapeError, match="return"):
        wrong_return_size(lm.rand(2, 3, 4))
    with pytest.raises(ShapeError, match="return"):
        wrong_return_rank(lm.rand(2, 3, 4))
    with pytest.raises(ShapeError, match="return.*expected 0 axes"):
        not_a_scalar(lm.rand(2, 3))
    assert not_a_scalar(lm.rand(4)).shape == ()
    with pytest.raises(ShapeError, match="return"):
        returns_index(lm.rand(3), lm.tensor([0, 1, 2]))


@types.checked
def mean_by_name[B, T_, D](x: Tensor[B, T_, D]) -> Tensor[B, D]:
    return x.mean(T_)


@types.checked
def sum_by_foreign_name[B, T_, D, Q](x: Tensor[B, T_, D]):
    return x.sum(Q)


def test_reduce_by_axis_name(rng):
    a = rng.normal(size=(2, 3, 4))
    close(mean_by_name(T(a)), a.mean(1))
    with pytest.raises(ValueError, match="not a named axis"):
        sum_by_foreign_name(T(a))
    with pytest.raises(ValueError, match="not a named axis"):
        T(a).sum("t")


@types.checked
def infer_one[C, H](x: Tensor[C], y: Tensor[Mul[C, H]], z: Tensor[H]) -> Tensor[H]:
    return z


@types.checked
def infer_late[C, H](y: Tensor[Mul[C, H]], x: Tensor[C], z: Tensor[H]) -> Tensor[H]:
    return z


def test_merged_axis_arithmetic():
    assert infer_one(lm.rand(3), lm.rand(12), lm.rand(4)).shape == (4,)
    with pytest.raises(ShapeError, match="cannot equal 13"):
        infer_one(lm.rand(3), lm.rand(13), lm.rand(4))
    with pytest.raises(ShapeError, match="axis H"):
        infer_one(lm.rand(3), lm.rand(12), lm.rand(5))
    # the same equations whatever the argument order
    assert infer_late(lm.rand(12), lm.rand(3), lm.rand(4)).shape == (4,)
    with pytest.raises(ShapeError):
        infer_late(lm.rand(13), lm.rand(3), lm.rand(4))
    with pytest.raises(ShapeError):
        infer_late(lm.rand(12), lm.rand(3), lm.rand(5))


def test_untyped_functions_are_untouched():
    def f(x, y):
        return x

    assert types.checked(f) is f


def test_axis_names_are_local_to_the_callee(rng):
    out = swap(T(rng.normal(size=(2, 3, 4))))
    assert out.axes is None
