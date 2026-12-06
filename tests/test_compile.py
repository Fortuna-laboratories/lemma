"""5. @lm.compile: the traced Program computes what the function computes.

Ground truth is the same function run uncompiled on an identically seeded
model, and, for the MLP step, a numpy implementation written by hand."""
import os
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import lemma as lm
from lemma import core, nn, optim, verify
import lemma.nn.functional as F

from conftest import HAVE_BEND, T, close
from proposal import square_cu


@pytest.mark.parametrize("kwargs", [{"model": "test/model"}, {"effort": "high"}, {"token_budget": 1000}])
def test_compile_takes_model_and_effort_together_or_not_at_all(kwargs):
    with pytest.raises(ValueError, match="model= and effort="):
        lm.compile(**kwargs)
    with pytest.raises(ValueError, match="model= and effort="):
        lm.compile(lambda x: x, **kwargs)


def _no_pi(monkeypatch):
    """pi must be neither asked nor looked for."""
    from lemma import agent_workspace, llm, verify
    monkeypatch.delenv("LEMMA_LLM")
    monkeypatch.setattr(verify, "llm_ready", lambda: pytest.fail("pi was looked for"))
    monkeypatch.setattr(verify, "llm_missing", lambda: pytest.fail("pi was looked for"))
    monkeypatch.setattr(agent_workspace, "propose", lambda *a, **k: pytest.fail("pi was asked"))
    monkeypatch.setattr(llm, "_run_pi", lambda *a, **k: pytest.fail("pi was asked"))


def test_without_a_model_pi_is_not_needed(monkeypatch):
    """A function compiled without model= runs on the reference interpreter when it has no
    proved CUDA, and says how to get some, without asking for pi."""
    _no_pi(monkeypatch)
    compiled = lm.compile(lambda x: x * x)
    close(compiled(T([3.])), [9.])
    assert compiled.status == "reference" and "lemma verify" in compiled.last.detail


def test_without_a_model_the_gpu_still_needs_proved_cuda(monkeypatch):
    from lemma import verify
    _no_pi(monkeypatch)
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    with pytest.raises(verify.Rejected, match="no model.*lemma verify"):
        lm.compile(lambda x: x * x)(T([3.]))


@pytest.mark.skipif(not HAVE_BEND, reason="bend not installed")
def test_without_a_model_saved_cuda_is_proved_and_run(monkeypatch):
    """CUDA any agent saved (here written into the cache by hand) is proved and run as it is
    for a function compiled with a model, and pi is not asked."""
    from pathlib import Path

    def square(x):
        return x * x

    first = lm.compile(square)
    first(T([1.]))
    Path(first.last.dir, "candidate.cu").write_text(square_cu())
    _no_pi(monkeypatch)
    compiled = lm.compile(square)
    close(compiled(T([2.])), [4.])
    assert compiled.status == "verified"


@pytest.mark.parametrize("model, effort, field", [
    (None, "high", "model"), ("  ", "high", "model"),
    ("test/model", None, "effort"), ("test/model", "unknown", "effort"),
])
def test_compile_validates_options_before_decoration(model, effort, field):
    with pytest.raises(ValueError, match=field):
        lm.compile(model=model, effort=effort)


class Net(nn.Module):
    def __init__(self, i=6, h=4, o=3):
        super().__init__()
        self.l1 = nn.Linear(i, h)
        self.l2 = nn.Linear(h, o)

    def __call__(self, x):
        return self.l2(F.relu(self.l1(x.flatten(1))))


def make(seed=0, opt_cls=optim.Adam, **kw):
    lm.manual_seed(seed)
    model = Net()
    opt = opt_cls(model.parameters(), **kw)

    def step(x, y):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss

    return model, opt, step


def state_of(model, opt):
    s = {n: p.numpy() for n, p in model.named_parameters()}
    for k, (m, v) in enumerate(zip(getattr(opt, "m", []), getattr(opt, "v", []))):
        s[f"m{k}"], s[f"v{k}"] = m.numpy(), v.numpy()
    if hasattr(opt, "b1t"):
        s["b1t"], s["b2t"] = opt.b1t.numpy(), opt.b2t.numpy()
    return s


def assert_same_state(a, b, rtol=1e-10):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=rtol, atol=1e-14, err_msg=k)


@pytest.fixture
def batch(rng):
    return rng.normal(size=(5, 2, 3)), np.array([0, 1, 2, 1, 0])


@pytest.mark.parametrize("opt_cls,kw", [(optim.Adam, dict(lr=0.01)), (optim.SGD, dict(lr=0.1))])
def test_compiled_step_equals_uncompiled(batch, opt_cls, kw):
    x, y = T(batch[0]), lm.tensor(batch[1])
    m1, o1, plain = make(opt_cls=opt_cls, **kw)
    m2, o2, traced = make(opt_cls=opt_cls, **kw)
    assert_same_state(state_of(m1, o1), state_of(m2, o2), rtol=0)
    step = lm.compile(traced, model="test/model", effort="high")
    for k in range(5):
        a, b = plain(x, y), step(x, y)
        np.testing.assert_allclose(b.item(), a.item(), rtol=1e-10)
        assert_same_state(state_of(m1, o1), state_of(m2, o2))
    assert len(step.kernels) == 1                 # calls 2..5 ran the traced Program
    assert step.status == "reference"


def test_compiled_step_equals_numpy_mlp(batch):
    """The whole pipeline (trace, grad, Adam, desugared state) against numpy."""
    xn, yn = batch
    model, opt, traced = make(lr=0.01)
    step = lm.compile(traced, model="test/model", effort="high")
    w1, b1, w2, b2 = (p.numpy() for p in model.parameters())
    P = [w1, b1, w2, b2]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    xf = xn.reshape(5, 6)
    for t in range(1, 5):
        got = step(T(xn), lm.tensor(yn)).item()
        w1, b1, w2, b2 = P
        pre = xf @ w1.T + b1
        hid = np.maximum(pre, 0)
        z = hid @ w2.T + b2
        e = np.exp(z)
        sm = e / e.sum(-1, keepdims=True)
        loss = -np.log(sm[np.arange(5), yn]).mean()
        np.testing.assert_allclose(got, loss, rtol=1e-9)
        dz = sm.copy()
        dz[np.arange(5), yn] -= 1
        dz /= 5
        dh = (dz @ w2) * (pre > 0)
        G = [dh.T @ xf, dh.sum(0), dz.T @ hid, dz.sum(0)]
        for k in range(4):
            M[k] = 0.9 * M[k] + 0.1 * G[k]
            V[k] = 0.999 * V[k] + 0.001 * G[k] ** 2
            P[k] = P[k] - 0.01 * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
        for p, want in zip(model.parameters(), P):
            np.testing.assert_allclose(p.numpy(), want, rtol=1e-7, atol=1e-12)


def test_compiled_calls_see_new_argument_values(rng):
    @lm.compile(model="test/model", effort="high")
    def f(x, w):
        return (x * w).sum(1) + x.mean()

    for _ in range(4):
        x, w = rng.normal(size=(3, 4)), rng.normal(size=(4,))
        close(f(T(x), T(w)), (x * w).sum(1) + x.mean())
    assert len(f.kernels) == 1


def test_keyword_and_positional_calls_agree(rng):
    @lm.compile(model="test/model", effort="high")
    def f(p, q):
        return p * q + q

    a, b = rng.normal(size=(3,)), rng.normal(size=(3,))
    close(f(T(a), T(b)), a * b + b)
    close(f(q=T(b), p=T(a)), a * b + b)
    close(f(T(b), q=T(a)), a * b + a)


# -- state desugaring ---------------------------------------------------------------------

def test_spec_inputs_and_outputs_adam(batch):
    model, opt, traced = make()
    step = lm.compile(traced, model="test/model", effort="high")
    assert step.spec is None and step.status is None
    step(T(batch[0]), lm.tensor(batch[1]))
    spec = step.spec
    ins = {i.name: i for i in spec.inputs}
    assert set(ins) == ({"x", "y", "opt_b1t", "opt_b2t"}
                        | {f"model_l{k}_{w}" for k in (1, 2) for w in ("weight", "bias")}
                        | {f"opt_{s}_{k}" for s in "mv" for k in range(4)})
    assert ins["x"].shape == (5, 2, 3) and ins["x"].kind == "real"
    assert ins["y"].shape == (5,) and ins["y"].kind == "index" and ins["y"].bound == 3
    assert ins["model_l1_weight"].shape == (4, 6) and ins["opt_m_0"].shape == (4, 6)
    assert ins["opt_b1t"].shape == ()
    assert spec.outputs[0] == "ret"
    assert set(spec.outputs) == {"ret"} | {n + "_new" for n in ins if n not in ("x", "y")}
    assert spec.shape_of("ret") == ()
    for n in ins:
        if n not in ("x", "y"):
            assert spec.shape_of(n + "_new") == ins[n].shape


def test_spec_inputs_and_outputs_sgd(batch):
    model, opt, traced = make(opt_cls=optim.SGD)
    step = lm.compile(traced, model="test/model", effort="high")
    step(T(batch[0]), lm.tensor(batch[1]))
    params = {f"model_l{k}_{w}" for k in (1, 2) for w in ("weight", "bias")}
    assert {i.name for i in step.spec.inputs} == params | {"x", "y"}
    assert set(step.spec.outputs) == {"ret"} | {p + "_new" for p in params}


def test_spec_is_a_pure_program(batch):
    """Running .spec by hand on the old state gives the returned loss and the new state."""
    xn, yn = batch
    model, opt, traced = make()
    step = lm.compile(traced, model="test/model", effort="high")
    step(T(xn), lm.tensor(yn))
    before = state_of(model, opt)
    cells = {"model_l1_weight": model.l1.weight, "model_l1_bias": model.l1.bias,
             "model_l2_weight": model.l2.weight, "model_l2_bias": model.l2.bias,
             "opt_b1t": opt.b1t, "opt_b2t": opt.b2t}
    cells |= {f"opt_m_{k}": m for k, m in enumerate(opt.m)} | {f"opt_v_{k}": v for k, v in enumerate(opt.v)}
    inputs = {n: c.numpy() for n, c in cells.items()} | {"x": xn, "y": yn}
    env = core.run(step.spec, inputs)
    loss = step(T(xn), lm.tensor(yn))
    np.testing.assert_allclose(env["ret"], loss.item(), rtol=1e-13)
    for n, c in cells.items():
        np.testing.assert_allclose(env[n + "_new"], c.numpy(), rtol=1e-13, err_msg=n)
    assert not np.array_equal(before["l1.weight"], model.l1.weight.numpy())


def test_read_only_state_is_an_input_but_not_an_output(rng):
    lm.manual_seed(1)
    model = Net()

    @lm.compile(model="test/model", effort="high")
    def predict(x):
        return F.softmax(model(x))

    x = rng.normal(size=(2, 6))
    w1, b1, w2, b2 = (p.numpy() for p in model.parameters())

    def expected():
        z = np.maximum(x @ w1.T + b1, 0) @ w2.T + b2
        return np.exp(z) / np.exp(z).sum(-1, keepdims=True)

    close(predict(T(x)), expected(), rtol=1e-10)
    close(predict(T(x)), expected(), rtol=1e-10)
    assert predict.spec.outputs == ["ret"]
    assert {i.name for i in predict.spec.inputs} == {
        "x", "model_l1_weight", "model_l1_bias", "model_l2_weight", "model_l2_bias"}
    # the weights are inputs, not constants: a later update is seen by the traced program
    w2 = w2 * 2.0
    model.l2.weight.assign(T(w2))
    close(predict(T(x)), expected(), rtol=1e-10)
    assert len(predict.kernels) == 1


def test_tensor_built_from_data_becomes_a_const_input(rng):
    c = rng.normal(size=(2, 3))

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x + T(c)

    x = rng.normal(size=(2, 3))
    close(f(T(x)), x + c)
    close(f(T(x * 2)), x * 2 + c)
    assert [i.name for i in f.spec.inputs if i.name.startswith("const")] == ["const0"]


def test_tied_weights(rng):
    def build():
        lm.manual_seed(0)

        class Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(3, 3)
                self.b = nn.Linear(3, 3)
                self.b.weight = self.a.weight

            def __call__(self, x):
                return self.b(F.relu(self.a(x)))

        m = Tied()
        opt = optim.Adam(m.parameters(), lr=0.1)

        def step(x, y):
            opt.zero_grad()
            loss = F.cross_entropy(m(x), y)
            loss.backward()
            opt.step()
            return loss

        return m, step

    x, y = T(rng.normal(size=(4, 3))), lm.tensor([0, 1, 2, 1])
    m1, plain = build()
    m2, traced = build()
    step = lm.compile(traced, model="test/model", effort="high")
    for _ in range(4):
        np.testing.assert_allclose(step(x, y).item(), plain(x, y).item(), rtol=1e-10)
        np.testing.assert_allclose(m2.a.weight.numpy(), m1.a.weight.numpy(), rtol=1e-10)
        assert m2.b.weight is m2.a.weight
    assert sum(i.name.endswith("weight") for i in step.spec.inputs) == 1


# -- retracing ---------------------------------------------------------------------------------

def test_retrace_on_new_shapes(rng):
    m1, o1, plain = make(lr=0.01)
    m2, o2, traced = make(lr=0.01)
    step = lm.compile(traced, model="test/model", effort="high")
    batches = [(rng.normal(size=(5, 2, 3)), rng.integers(0, 3, 5)),
               (rng.normal(size=(2, 2, 3)), rng.integers(0, 3, 2)),
               (rng.normal(size=(5, 2, 3)), rng.integers(0, 3, 5)),
               (rng.normal(size=(2, 6)), rng.integers(0, 3, 2)),
               (rng.normal(size=(2, 2, 3)), rng.integers(0, 3, 2))]
    seen = []
    for x, y in batches:
        np.testing.assert_allclose(step(T(x), lm.tensor(y)).item(), plain(T(x), lm.tensor(y)).item(), rtol=1e-10)
        assert_same_state(state_of(m1, o1), state_of(m2, o2))
        assert step.spec.shape_of("x") == x.shape
        seen.append(len(step.kernels))
    assert seen == [1, 2, 2, 3, 3]


def test_retrace_on_new_kind(rng):
    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x

    f(T([1.0, 2.0]))
    with pytest.raises(TypeError, match="index tensor"):
        f(lm.tensor([1, 2]))


def test_each_trace_gets_its_own_cache_directory(rng):
    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x * 2.0

    f(T(np.ones(3)))
    d1 = f.last.dir
    f(T(np.ones(4)))
    d2 = f.last.dir
    cache = os.environ["LEMMA_CACHE"]
    assert d1 != d2 and os.path.dirname(d1) == cache == os.path.dirname(d2)
    for d in (d1, d2):
        assert os.path.basename(d).startswith("f-")
        assert {"spec.lm", "report.txt"} <= set(os.listdir(d))
    with open(os.path.join(d2, "spec.lm")) as fh:
        assert fh.read() == f.last.ir.text()


# -- return values ---------------------------------------------------------------------------------

def test_tuple_return(rng):
    @lm.compile(model="test/model", effort="high")
    def f(x, w):
        return x + w, (x * w).sum(), x

    for _ in range(3):
        x, w = rng.normal(size=(2, 3)), rng.normal(size=(3,))
        out = f(T(x), T(w))
        assert isinstance(out, tuple) and len(out) == 3
        close(out[0], x + w)
        close(out[1], (x * w).sum())
        close(out[2], x)
    assert f.spec.outputs == ["ret0", "ret1", "ret2"]


def test_function_returning_its_input_unchanged(rng):
    @lm.compile(model="test/model", effort="high")
    def ident(x):
        return x

    for _ in range(3):
        x = rng.normal(size=(2, 3))
        out = ident(T(x))
        close(out, x)
    assert ident.spec.text() == ("input x: real[2,3]\n"
                                 "def ret[v0:2, v1:3] = x[v0, v1]\n"
                                 "output ret\n")


def test_returning_one_value_twice(rng):
    @lm.compile(model="test/model", effort="high")
    def f(x):
        y = x * 2.0
        return y, y

    for _ in range(3):
        x = rng.normal(size=(3,))
        a, b = f(T(x))
        close(a, x * 2)
        close(b, x * 2)


def test_returning_none(rng):
    model, opt, _ = make(opt_cls=optim.SGD, lr=0.5)
    x = T(rng.normal(size=(3, 6)))

    @lm.compile(model="test/model", effort="high")
    def nudge(x):
        opt.zero_grad()
        model(x).sum().backward()
        opt.step()

    b = model.l2.bias.numpy()
    for k in range(1, 4):
        assert nudge(x) is None
        close(model.l2.bias, b - 0.5 * 3 * k, rtol=1e-12)


def test_bad_return_type():
    @lm.compile(model="test/model", effort="high")
    def f(x):
        return 3.0

    with pytest.raises(TypeError):
        f(T([1.0]))


def test_scalar_and_loop(rng):
    def f(x):
        for _ in range(3):
            x = x * x + 1.0
        return x.sum()

    with pytest.raises(verify.Rejected, match="a loop must append one value") as err:
        lm.compile(f)(T(rng.normal(size=4)))
    assert err.value.kernel.status == "rejected"
    unrolled = lm.compile(f, loops=False, model="test/model", effort="high")
    for _ in range(3):
        x = rng.normal(size=(4,))
        close(unrolled(T(x)), ((((x ** 2 + 1) ** 2 + 1) ** 2) + 1).sum(), rtol=1e-11)


def test_rand_inside_compile_is_refused():
    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x + lm.rand(3)

    with pytest.raises(NotImplementedError):
        f(T(np.ones(3)))


def test_labels_out_of_range_are_refused_on_the_compiled_path(rng):
    @lm.compile(model="test/model", effort="high")
    def f(x, y):
        return x.pick(y)

    x = rng.normal(size=(3, 4))
    close(f(T(x), lm.tensor([0, 3, 1])), x[np.arange(3), [0, 3, 1]])
    close(f(T(x), lm.tensor([3, 3, 0])), x[np.arange(3), [3, 3, 0]])
    with pytest.raises(IndexError):
        f(T(x), lm.tensor([0, 4, 1]))


def test_results_of_compiled_calls_are_plain_values(rng):
    """A returned tensor can be used in ordinary lemma code afterwards."""
    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x * 3.0

    x = rng.normal(size=(3,))
    f(T(x))
    out = f(T(x))
    close((out + 1.0).sum(), (x * 3 + 1).sum())


# -- what a trace bakes in is part of the kernel cache key ------------------------------------------

def test_python_scalar_arguments_are_not_frozen():
    @lm.compile(model="test/model", effort="high")
    def scale(x, c):
        return x * c

    x = np.array([1.0, 2.0, 3.0])
    close(scale(T(x), 2.0), x * 2)
    close(scale(T(x), 3.0), x * 3)
    assert len(scale.kernels) == 2
    close(scale(T(x), 2.0), x * 2)              # each value has its own trace, and finds it again
    close(scale(T(x), c=3.0), x * 3)
    assert len(scale.kernels) == 2
    assert "x[v0] * 3.0" in scale.spec.text()


def test_python_scalar_arguments_of_every_plain_type():
    @lm.compile(model="test/model", effort="high")
    def f(x, n, flag, mode, pair, extra=None):
        y = x
        for _ in range(n):
            y = y * pair[0] + pair[1]
        if flag:
            y = -y
        if mode == "exp":
            y = y.exp()
        return y if extra is None else y + extra

    def want(x, n, flag, mode, pair, extra=None):
        y = x
        for _ in range(n):
            y = y * pair[0] + pair[1]
        if flag:
            y = -y
        if mode == "exp":
            y = np.exp(y)
        return y if extra is None else y + extra

    x = np.array([0.5, -1.0, 2.0])
    calls = [(1, False, "id", (2.0, 1.0)), (2, False, "id", (2.0, 1.0)), (2, True, "id", (2.0, 1.0)),
             (2, True, "exp", (2.0, 1.0)), (2, True, "exp", (0.5, 1.0)), (2, True, "exp", (0.5, -1.0)),
             (2, True, "exp", (0.5, -1.0), 4.0)]
    for k, args in enumerate(calls + calls):
        close(f(T(x), *args), want(x, *args), rtol=1e-12)
        assert len(f.kernels) == min(k + 1, len(calls))


def test_python_scalars_in_a_list_argument_are_not_frozen():
    @lm.compile(model="test/model", effort="high")
    def f(x, cs):
        return x * cs[0] + cs[1]

    x = np.array([1.0, 2.0, 3.0])
    close(f(T(x), [2.0, 1.0]), x * 2 + 1)
    close(f(T(x), [3.0, 1.0]), x * 3 + 1)


@pytest.mark.parametrize("how", ["closure", "dict"])
def test_python_scalars_in_the_closure_are_not_frozen(how):
    c = 2.0
    cfg = {"c": 2.0}

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x * (c if how == "closure" else cfg["c"])

    x = np.array([1.0, 2.0, 3.0])
    close(f(T(x)), x * 2)
    c = 3.0
    cfg["c"] = 3.0
    close(f(T(x)), x * 3)


def test_nested_global_setting_and_cache_reuse():
    ns = {"config": {"layers": [{"gain": 2.0}]}}
    exec("def scale(x): return x * config['layers'][0]['gain']", ns)
    scale = lm.compile(ns["scale"], model="test/model", effort="high")
    x = T([2.0])
    for gain in (2.0, 3.0, 2.0):
        ns["config"]["layers"][0]["gain"] = gain
        close(scale(x), [2 * gain])
    assert len(scale.kernels) == 2


def test_cache_key_distinguishes_python_types_and_container_structure():
    @lm.compile(model="test/model", effort="high")
    def f(x, options):
        return x * len(options) if type(options[0]) is int else x + len(options)

    x = T([3.0])
    options = [1]
    options.append(options)  # cyclic, but its scalar settings still matter
    close(f(x, options), [6.0])
    options[0] = True
    close(f(x, options), [5.0])
    options.pop()
    close(f(x, options), [4.0])
    assert len(f.kernels) == 3


def test_nested_function_and_inlined_compile_specialize_on_settings():
    scales = [2.0]

    def helper(x):
        return x * scales[0]

    @lm.compile(model="test/model", effort="high")
    def inner(x):
        return helper(x)

    @lm.compile(model="test/model", effort="high")
    def outer(x):
        return inner(x) + 1

    for scale in (2.0, 3.0, 2.0):
        scales[0] = scale
        close(outer(T([2.0])), [2 * scale + 1])
    assert len(outer.kernels) == 2 and not inner.kernels


def test_module_qualified_helper_and_setting():
    helpers = ModuleType("test_helpers")
    exec("gain = 2.0\ndef scale(x): return x * gain", helpers.__dict__)
    helpers.offset = 1.0

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return helpers.scale(x) + helpers.offset

    for gain, offset in ((2.0, 1.0), (3.0, 1.0), (3.0, 0.0), (2.0, 1.0)):
        helpers.gain, helpers.offset = gain, offset
        close(f(T(4.0)), 4 * gain + offset)
    assert len(f.kernels) == 3


def test_opaque_python_object_retraces_without_retaining_variants():
    config = SimpleNamespace(gain=2.0)

    @lm.compile(model="test/model", effort="high")
    def scale(x):
        return x * config.gain

    for gain in (2.0, 3.0, 2.0):
        config.gain = gain
        close(scale(T(4.0)), 4 * gain)
    assert scale.kernels == {}
    assert scale.status == "reference" and "config" in scale.last.detail


def test_module_helper_reads_closure_and_class_scalar():
    offset = 1.0

    class Model(nn.Module):
        gain = 2.0

        def __call__(self, x):
            return self.scale(x)

        def scale(self, x):
            return x * self.gain + offset

    model = Model()
    step = lm.compile(lambda x: model(x), model="test/model", effort="high")
    for gain, off in ((2.0, 1.0), (3.0, 1.0), (3.0, 0.0)):
        Model.gain, offset = gain, off
        close(step(T(4.0)), 4 * gain + off)
    assert len(step.kernels) == 3


def test_module_call_specializes_on_globals_and_closure(monkeypatch):
    gain = 2.0
    monkeypatch.setitem(globals(), "_offset", 1.0)

    class Scaled(nn.Module):
        def __call__(self, x: lm.Tensor):
            return x * gain + _offset

    model = Scaled()
    f = lm.compile(lambda x: model(x), model="test/model", effort="high")
    x = T([2.0])
    close(f(x), [5.0])
    gain = 3.0
    close(f(x), [7.0])
    monkeypatch.setitem(globals(), "_offset", 5.0)
    close(f(x), [11.0])


@pytest.mark.parametrize("extract", [lambda x: x.item(), lambda x: x.numpy(), bool, repr])
def test_tensor_data_cannot_escape_nested_trace(extract):
    model = OneWeight()

    @lm.compile(model="test/model", effort="high")
    def inner(x):
        if extract(x):
            return x + 1
        return x

    @lm.compile(model="test/model", effort="high")
    def step(x):
        model.w.assign(model.w * 2)
        return inner(x)

    with pytest.raises(NotImplementedError, match="reading tensor values"):
        step(T(2.0))
    close(model.w, [1.0, 2.0, 3.0])
    assert not inner.kernels and not step.kernels


def test_trace_with_aliased_arguments_then_distinct_ones():
    @lm.compile(model="test/model", effort="high")
    def f(p, q):
        return p * q + q

    a, b = np.array([1.0, 2.0, 3.0]), np.array([5.0, 6.0, 7.0])
    ta = T(a)
    close(f(ta, ta), a * a + a)
    assert [i.name for i in f.spec.inputs] == ["q"]          # one value, one input
    close(f(T(a), T(b)), a * b + b)
    assert sorted(i.name for i in f.spec.inputs) == ["p", "q"]
    assert len(f.kernels) == 2
    tb = T(b)
    close(f(tb, tb), b * b + b)                              # the aliased trace again, on new data
    close(f(T(b), T(a)), b * a + a)
    assert len(f.kernels) == 2


def test_trace_with_distinct_arguments_then_aliased_ones():
    @lm.compile(model="test/model", effort="high")
    def f(p, q):
        return p * q + q

    a, b = np.array([1.0, 2.0, 3.0]), np.array([5.0, 6.0, 7.0])
    close(f(T(a), T(b)), a * b + b)
    tb = T(b)
    close(f(tb, tb), b * b + b)
    close(f(q=tb, p=tb), b * b + b)
    # two handles on one value alias just the same
    close(f(tb, lm.Tensor(tb._v)), b * b + b)
    assert len(f.kernels) == 2


def test_argument_that_is_also_a_parameter_of_the_model(rng):
    """The same value reaches the function as an argument and through the module."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = T([1.0, 2.0, 3.0])

    m = M()

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return (m.w * x).sum()

    w = m.w.numpy()
    close(f(m.w), (w * w).sum())
    x = rng.normal(size=(3,))
    close(f(T(x)), (w * x).sum())
    close(f(m.w), (w * w).sum())
    m.w.assign(T(w * 2))
    close(f(m.w), (4 * w * w).sum())
    close(f(T(x)), (2 * w * x).sum())
    assert len(f.kernels) == 2


class OneWeight(nn.Module):
    def __init__(self, w=(1.0, 2.0, 3.0)):
        super().__init__()
        self.w = T(list(w))


def test_learning_rate_change_after_the_first_call():
    m = OneWeight()
    opt = optim.SGD(m.parameters(), lr=0.1)

    @lm.compile(model="test/model", effort="high")
    def step(x):
        opt.zero_grad()
        loss = (m.w * x).sum()
        loss.backward()
        opt.step()
        return loss

    x = T([1.0, 1.0, 1.0])
    step(x)
    close(m.w, [0.9, 1.9, 2.9])
    opt.lr = 1.0
    step(x)
    close(m.w, [-0.1, 0.9, 1.9])
    assert len(step.kernels) == 2
    opt.lr = 0.1                                # the first trace is found again
    step(x)
    close(m.w, [-0.2, 0.8, 1.8])
    assert len(step.kernels) == 2


def test_adam_settings_change_after_the_first_call(batch):
    """lr, betas and eps are read by opt.step() as Python numbers: each setting is its own trace,
    and the compiled step keeps following the uncompiled one."""
    x, y = T(batch[0]), lm.tensor(batch[1])
    m1, o1, plain = make(lr=0.01)
    m2, o2, traced = make(lr=0.01)
    step = lm.compile(traced, model="test/model", effort="high")
    changes = [dict(), dict(lr=0.1), dict(betas=(0.5, 0.9)), dict(eps=1e-3), dict(), dict(lr=0.01)]
    seen = []
    for change in changes:
        for opt in (o1, o2):
            for k, v in change.items():
                setattr(opt, k, v)
        np.testing.assert_allclose(step(x, y).item(), plain(x, y).item(), rtol=1e-10)
        assert_same_state(state_of(m1, o1), state_of(m2, o2))
        seen.append(len(step.kernels))
    assert seen == [1, 2, 3, 4, 4, 5]


def test_scalar_setting_of_a_module_is_part_of_the_key(rng):
    class Scaled(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = T([1.0, 2.0, 3.0])
            self.gain = 2.0
            self.inner = [OneWeight((1.0, 1.0, 1.0))]
            self.inner[0].gain = 1.0

        def __call__(self, x):
            return x * self.w * self.gain + self.inner[0].w * self.inner[0].gain

    m = Scaled()
    f = lm.compile(lambda x: m(x), model="test/model", effort="high")
    x = rng.normal(size=(3,))
    w = m.w.numpy()
    close(f(T(x)), x * w * 2 + 1)
    m.gain = 3.0
    close(f(T(x)), x * w * 3 + 1)
    m.inner[0].gain = -1.0                      # a module inside a list attribute
    close(f(T(x)), x * w * 3 - 1)
    assert len(f.kernels) == 3


# -- names ---------------------------------------------------------------------------------------------

# argument name -> its name in the program: generated names (t<k>, ret<k>, const<k>, s<k>, k<k>, a<k>)
# and names CUDA kernels use get a trailing underscore
RENAMED = {"t0": "t0_", "t": "t_", "t12": "t12_", "ret": "ret_", "ret1": "ret1_", "const": "const_", "const0": "const0_",
           "s0": "s0_", "k0": "k0_", "a0": "a0_", "i": "i_", "out": "out_", "float": "float_", "blockIdx": "blockIdx_",
           "x": "x", "s": "s", "k": "k", "a": "a", "tt": "tt", "return_": "return_", "t0_": "t0_"}


@pytest.mark.parametrize("name", list(RENAMED))
def test_argument_named_like_a_generated_tensor(name):
    ns = {}
    exec(f"def f({name}):\n    return ({name} * 2.0).sum(1) + 1.0\n", ns)
    f = lm.compile(ns["f"], model="test/model", effort="high")
    x = np.arange(6.0).reshape(2, 3)
    close(f(T(x)), (x * 2).sum(1) + 1)
    close(f(T(x + 1)), ((x + 1) * 2).sum(1) + 1)
    close(f(**{name: T(x + 2)}), ((x + 2) * 2).sum(1) + 1)      # the caller still uses the Python name
    assert len(f.kernels) == 1
    assert [i.name for i in f.spec.inputs] == [RENAMED[name]]
    assert [d.name for d in f.spec.defs] == ["t0", "t1", "ret"] and f.spec.outputs == ["ret"]


def test_state_named_like_a_generated_tensor(rng):
    """The same renaming for tensors reached through the closure: the path `t0` becomes `t0_`."""
    t0 = OneWeight()
    out = optim.SGD(t0.parameters(), lr=0.5)

    @lm.compile(model="test/model", effort="high")
    def step(ret):
        out.zero_grad()
        loss = (t0.w * ret).sum()
        loss.backward()
        out.step()
        return loss

    x = rng.normal(size=(3,))
    close(step(T(x)), (np.array([1.0, 2.0, 3.0]) * x).sum(), rtol=1e-12)
    close(t0.w, np.array([1.0, 2.0, 3.0]) - 0.5 * x, rtol=1e-12)
    close(step(T(x)), ((np.array([1.0, 2.0, 3.0]) - 0.5 * x) * x).sum(), rtol=1e-12)
    assert sorted(i.name for i in step.spec.inputs) == ["ret_", "t0_w"]
    assert step.spec.outputs == ["ret", "t0_w_new"]


def test_renamed_argument_next_to_one_with_that_name():
    ns = {}
    exec("def f(t0, t0_):\n    return t0 * t0_\n", ns)
    f = lm.compile(ns["f"], model="test/model", effort="high")
    close(f(T([1.0, 2.0]), T([3.0, 4.0])), [3.0, 8.0])


def test_input_name_colliding_with_updated_state_output():
    m = OneWeight()

    @lm.compile(model="test/model", effort="high")
    def step(m_w_new):
        m.w.assign(m.w + m_w_new)
        return m.w

    for k in (1, 2):
        close(step(T([1.0, 0.0, -1.0])), [1 + k, 2, 3 - k])
    assert len(step.kernels) == 1


# -- what the tracer can and cannot reach ------------------------------------------------------------

def test_tensor_the_tracer_cannot_reach_is_an_error(rng):
    """A tensor held by an arbitrary object is not found by the walk through Modules and
    Optimizers.  Freezing it as a constant would miss later updates, so the trace refuses."""
    class Bag:
        pass

    bag = Bag()
    bag.w = T([1.0, 2.0, 3.0])

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x * bag.w

    with pytest.raises(RuntimeError, match=r"f reads a tensor of shape \[3\] that is neither an argument nor reachable"):
        f(T(np.ones(3)))
    assert f.kernels == {} and f.spec is None
    with pytest.raises(RuntimeError, match="pass it"):       # and it keeps refusing
        f(T(np.ones(3)))

    @lm.compile(model="test/model", effort="high")
    def g(x, w):                                             # the advice in the message works
        return x * w

    close(g(T(np.ones(3)), bag.w), [1.0, 2.0, 3.0])


def test_tensors_in_the_closure_are_inputs_not_constants(rng):
    w = T([1.0, 2.0, 3.0])
    box = {"b": T([10.0, 20.0, 30.0])}
    pair = [T([0.5, 0.5, 0.5])]

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x * w + box["b"] * pair[0]

    x = rng.normal(size=(3,))
    close(f(T(x)), x * [1.0, 2.0, 3.0] + [5.0, 10.0, 15.0])
    assert sorted(i.name for i in f.spec.inputs) == ["box_b", "pair_0", "w", "x"]
    w.assign(T([2.0, 2.0, 2.0]))                 # an update outside the function is seen by the traced program
    box["b"].assign(T([0.0, 0.0, 2.0]))
    close(f(T(x)), x * 2.0 + [0.0, 0.0, 1.0])
    assert len(f.kernels) == 1


def test_module_passed_as_an_argument(rng):
    lm.manual_seed(3)
    l1, l2 = nn.Linear(3, 2), nn.Linear(3, 2)

    @lm.compile(model="test/model", effort="high")
    def fwd(x, m):
        return m(x)

    x = rng.normal(size=(4, 3))
    for lin in (l1, l2, l1):
        close(fwd(T(x), lin), x @ lin.weight.numpy().T + lin.bias.numpy(), rtol=1e-12)
    assert sorted(i.name for i in fwd.spec.inputs) == ["m_bias", "m_weight", "x"]
    assert len(fwd.kernels) == 2                # one per module: the key holds the handles themselves


# -- compiled functions calling compiled functions --------------------------------------------------

def test_compiled_function_called_inside_another_is_traced_inline(rng):
    @lm.compile(model="test/model", effort="high")
    def double(x):
        return x * 2.0

    @lm.compile(model="test/model", effort="high")
    def outer(x):
        return double(x) + double(x + 1.0).sum()

    for _ in range(3):
        x = rng.normal(size=(4,))
        close(outer(T(x)), x * 2 + (2 * (x + 1)).sum(), rtol=1e-12)
    assert len(outer.kernels) == 1
    assert double.kernels == {} and double.last is None      # the inner function never became a unit of its own
    assert outer.spec.text() == ("input x: real[4]\n"
                                 "def t0[v0:4] = x[v0] + 1.0\n"
                                 "def t1[v0:4] = t0[v0] * 2.0\n"
                                 "def t2[] = sum[v0:4](t1[v0])\n"
                                 "def t3[v0:4] = x[v0] * 2.0\n"
                                 "def ret[v0:4] = t3[v0] + t2[]\n"
                                 "output ret\n")
    # on its own it is still an ordinary compiled function
    close(double(T([1.0, 2.0])), [2.0, 4.0])
    assert len(double.kernels) == 1


def test_compiled_step_built_from_compiled_pieces_equals_uncompiled(batch):
    x, y = T(batch[0]), lm.tensor(batch[1])
    m1, o1, plain = make(lr=0.01)
    lm.manual_seed(0)
    m2 = Net()
    o2 = optim.Adam(m2.parameters(), lr=0.01)

    @lm.compile(model="test/model", effort="high")
    def forward(x):
        return m2(x)

    @lm.compile(model="test/model", effort="high")
    def loss_fn(x, y):
        return F.cross_entropy(forward(x), y)

    @lm.compile(model="test/model", effort="high")
    def step(x, y):
        o2.zero_grad()
        loss = loss_fn(x, y)
        loss.backward()
        o2.step()
        return loss

    for _ in range(4):
        np.testing.assert_allclose(step(x, y).item(), plain(x, y).item(), rtol=1e-10)
        assert_same_state(state_of(m1, o1), state_of(m2, o2))
    assert len(step.kernels) == 1 and forward.kernels == {} and loss_fn.kernels == {}
    # a piece called on its own afterwards is its own unit, and sees the trained weights
    np.testing.assert_allclose(forward(x).numpy(), m1(x).numpy(), rtol=1e-10)
    assert len(forward.kernels) == 1


# -- gradients are local to a compiled call ---------------------------------------------------------

def test_gradients_do_not_accumulate_across_compiled_calls():
    """Documented behaviour: .grad is not part of the desugared state.  Every compiled call starts
    from no gradients and leaves none behind, so a step without zero_grad() does not accumulate
    the way the plain function does."""
    def build():
        m = OneWeight()
        opt = optim.SGD(m.parameters(), lr=0.1)

        def step(x):
            loss = (m.w * x).sum()
            loss.backward()             # no zero_grad
            opt.step()
            return loss

        return m, step

    x = T([1.0, 1.0, 1.0])
    m1, plain = build()
    m2, traced = build()
    step = lm.compile(traced, model="test/model", effort="high")
    for k in range(1, 4):
        plain(x)
        step(x)
        # plain: the accumulated grad after call k is k; compiled: the grad of this call alone
        close(m1.w, np.array([1.0, 2.0, 3.0]) - 0.1 * k * (k + 1) / 2, rtol=1e-12)
        close(m2.w, np.array([1.0, 2.0, 3.0]) - 0.1 * k, rtol=1e-12)
        assert m2.w.grad is None        # after the tracing call and after the replayed ones alike
        close(m1.w.grad, np.full(3, float(k)))
    assert len(step.kernels) == 1


def test_grads_are_none_after_a_compiled_call(batch):
    model, opt, traced = make()
    step = lm.compile(traced, model="test/model", effort="high")
    for _ in range(3):
        step(T(batch[0]), lm.tensor(batch[1]))
        assert all(p.grad is None for p in model.parameters())


def test_entering_a_compiled_call_with_a_gradient_is_an_error():
    m = OneWeight()
    opt = optim.SGD(m.parameters(), lr=0.1)

    @lm.compile(model="test/model", effort="high")
    def step(x):
        loss = (m.w * x).sum()
        loss.backward()
        opt.step()
        return loss

    x = T([1.0, 1.0, 1.0])
    (m.w * x).sum().backward()                   # a gradient from outside
    for _ in range(2):                           # on the tracing call
        with pytest.raises(RuntimeError, match="step: a parameter enters with a gradient.*zero_grad"):
            step(x)
    close(m.w, [1.0, 2.0, 3.0])                  # nothing ran
    close(m.w.grad, [1.0, 1.0, 1.0])
    assert step.kernels == {}
    opt.zero_grad()
    step(x)
    close(m.w, [0.9, 1.9, 2.9])
    (m.w * x).sum().backward()
    with pytest.raises(RuntimeError, match="a parameter enters with a gradient"):   # and on a replayed call
        step(x)
    close(m.w, [0.9, 1.9, 2.9])
    m.w.grad = None
    step(x)
    close(m.w, [0.8, 1.8, 2.8])
    assert len(step.kernels) == 1


def test_gradient_on_entry_is_an_error_even_for_a_function_that_never_calls_backward():
    m = OneWeight()
    predict = lm.compile(lambda x: m.w * x, model="test/model", effort="high")
    (m.w * 2.0).sum().backward()
    with pytest.raises(RuntimeError, match="enters with a gradient"):
        predict(T([1.0, 1.0, 1.0]))
    m.w.grad = None
    close(predict(T([1.0, 1.0, 1.0])), [1.0, 2.0, 3.0])


# -- arguments are values --------------------------------------------------------------------------------

def test_assigning_to_a_tensor_argument_is_refused():
    @lm.compile(model="test/model", effort="high")
    def f(x, y):
        x.assign(y)
        return x + y

    with pytest.raises(NotImplementedError, match="f: assigns to its tensor argument 'x'; return the new value instead"):
        f(T([1.0, 2.0]), T([3.0, 4.0]))
    assert f.kernels == {}

    @lm.compile(model="test/model", effort="high")
    def g(x, y):                                 # the other argument, by keyword
        y.assign(x * 2.0)
        return y

    with pytest.raises(NotImplementedError, match="tensor argument 'y'"):
        g(y=T([1.0, 2.0]), x=T([3.0, 4.0]))


def test_assigning_to_state_is_still_fine(rng):
    """Only arguments are refused: a handle reached through a module is state, and becomes an output."""
    m = OneWeight()

    @lm.compile(model="test/model", effort="high")
    def push(x):
        m.w.assign(m.w + x)

    for k in range(1, 4):
        push(T([1.0, 0.0, -1.0]))
        close(m.w, [1.0 + k, 2.0, 3.0 - k])
    assert push.spec.outputs == ["m_w_new"]


def test_copying_weights_inside_a_compiled_step(rng):
    """`target.w.assign(online.w)` inside a compiled function: afterwards each handle holds a value
    of its own, so backward() outside can tell the two parameters apart."""
    online, target = OneWeight(), OneWeight((0.0, 0.0, 0.0))
    opt = optim.SGD(online.parameters(), lr=0.1)

    @lm.compile(model="test/model", effort="high")
    def step(x):
        opt.zero_grad()
        loss = (online.w * x - target.w).sum()
        loss.backward()
        opt.step()
        target.w.assign(online.w)
        return loss

    x = np.array([1.0, 2.0, 3.0])
    w, t = np.array([1.0, 2.0, 3.0]), np.zeros(3)
    for _ in range(3):
        close(step(T(x)), (w * x - t).sum(), rtol=1e-12)
        w = w - 0.1 * x
        t = w
        close(online.w, w, rtol=1e-12)
        close(target.w, w, rtol=1e-12)
        assert online.w._v is not target.w._v
    (online.w * target.w).sum().backward()
    close(online.w.grad, w, rtol=1e-12)
    close(target.w.grad, w, rtol=1e-12)


# -- constants outside the float32 range -------------------------------------------------------------

@pytest.mark.filterwarnings("ignore:overflow encountered in cast")     # np.float32(1e60), inside normalize's own check
@pytest.mark.parametrize("c", [1e-60, 1e60, -1e-50, -1e60])
@pytest.mark.parametrize("how", ["mul", "add", "div"])
def test_constant_outside_the_float32_range_runs_as_the_reference(c, how):
    """Such a constant has no CUDA literal, so core.normalize refuses the program.  The function
    then simply runs as written: no naive lowering, no cache directory, no candidate."""
    ops = {"mul": lambda x: x * c, "add": lambda x: x + c, "div": lambda x: x / c}

    @lm.compile(model="test/model", effort="high")
    def f(x):
        return ops[how](x)

    x = np.array([1.0, 2.0])
    close(f(T(x)), ops[how](x))                  # the tracing call
    close(f(T(x * 3)), ops[how](x * 3))          # and the replayed one, in float64 on the interpreter
    assert len(f.kernels) == 1
    assert f.status == "reference" and "is outside the float32 range" in f.last.detail
    assert f.last.ir is None and f.last.executor is None and f.last.candidate is None and f.last.dir is None
    assert not os.path.exists(os.environ["LEMMA_CACHE"]) or os.listdir(os.environ["LEMMA_CACHE"]) == []


def test_small_constants_inside_the_float32_range_are_fine():
    @lm.compile(model="test/model", effort="high")
    def f(x):
        return x * 1e-30 + 1e30

    x = np.array([1.0, 2.0])
    close(f(T(x)), x * 1e-30 + 1e30)
    close(f(T(x * 2)), x * 2e-30 + 1e30)
    assert f.status == "reference" and f.last.detail == "no candidate"


@pytest.mark.parametrize("resubmit, timeout", [(False, False), (True, False), (True, True)])
def test_last_explicit_submission_wins_when_the_session_ends(monkeypatch, resubmit, timeout):
    from pathlib import Path
    from lemma import llm
    sessions = []

    def agent(work, options, prompt, tools, *, workspace):
        sessions.append(work)
        assert not workspace and "def square(x):" in prompt
        assert (work.parent.parent / "spec.lm").read_text() in prompt
        directory = work.parent.parent
        baseline = square_cu()
        (work / "transcript" / "session.jsonl").write_text("{}\n")
        assert not tools.call("submit_kernel")[0]
        for _ in range(5):
            ok, reason = tools.call("check_kernel", "invalid CUDA")
            assert not ok and reason
        assert tools.call("check_kernel", baseline)[0]
        assert tools.call("submit_kernel")[0]
        assert not (directory / "candidate.cu").exists()
        assert tools.call("check_kernel", "// second\n" + baseline)[0]
        assert not tools.call("check_kernel", "invalid CUDA")[0]
        if resubmit:
            assert tools.call("submit_kernel")[0]
        (work / "candidate.cu").write_text("unchecked edit")
        assert tools.call("check_kernel", "// late\n" + baseline)[0]
        assert not (directory / "candidate.cu").exists()
        if timeout:
            raise TimeoutError("agent deadline expired")
        return "ignore this final text"

    def square(x):
        return x * x

    monkeypatch.delenv("LEMMA_LLM")
    monkeypatch.setattr(llm, "_run_pi", agent)
    for _ in range(2):
        compiled = lm.compile(square, loops=False, model="test/model", effort="high")
        close(compiled(T([2.])), [4.])
        close(compiled(T([3.])), [9.])
        assert compiled.status == "verified"
    assert len(sessions) == 1
    directory = Path(compiled.last.dir)
    # The cached text is the submission byte for byte; the session is recorded beside it.
    assert (directory / "candidate.cu").read_text() == ("// second\n" if resubmit else "") + square_cu()
    session = (directory / "candidate.session").read_text().strip()
    assert directory / session == sessions[0] / "transcript" / "session.jsonl"


@pytest.mark.parametrize("outcome", ["answer", "failed_check", "passing_check", "timeout"])
def test_agent_exit_without_submission_raises(monkeypatch, outcome):
    from pathlib import Path
    from lemma import llm, verify

    def agent(work, options, prompt, tools, *, workspace):
        baseline = square_cu()
        (work / "candidate.cu").write_text(baseline)
        if outcome == "failed_check":
            assert not tools.call("check_kernel", "invalid CUDA")[0]
        if outcome in ("passing_check", "timeout"):
            assert tools.call("check_kernel", baseline)[0]
        if outcome == "timeout":
            raise TimeoutError("agent deadline expired")
        return baseline

    monkeypatch.delenv("LEMMA_LLM")
    monkeypatch.setattr(llm, "_run_pi", agent)
    compiled = lm.compile(lambda x: x * x, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="deadline|without submitting") as error:
        compiled(T([2.]))
    assert error.value.kernel.executor is None and not compiled.kernels
    assert not Path(error.value.kernel.dir, "candidate.cu").exists()


def test_a_refused_cached_candidate_can_be_repaired(monkeypatch):
    from pathlib import Path
    from proposal import supply_agent

    def square(x):
        return x * x

    first = lm.compile(square, model="test/model", effort="high")
    first(T([1.]))
    directory = Path(first.last.dir)
    cached = directory / "candidate.cu"
    cached.write_text("invalid CUDA")

    def repair(prompt):
        assert "invalid CUDA" in prompt and "rejected by the front-end" in prompt
        return square_cu()

    supply_agent(monkeypatch, repair)
    monkeypatch.delenv("LEMMA_LLM")
    compiled = lm.compile(square, model="test/model", effort="high")
    close(compiled(T([2.])), [4.])
    assert compiled.status == "verified"
    assert cached.read_text() == square_cu() and (directory / "candidate.session").is_file()


SCALE = 2.0


def test_a_reused_walk_still_sees_every_change(monkeypatch):
    """The walk of the function's Python state is reused only while everything it read is
    unchanged: a rebound global or closure value, a list that grew, a module attribute,
    a method replaced on the class."""
    from lemma import compiler
    walks = []
    real = compiler.discover
    monkeypatch.setattr(compiler, "discover", lambda *a, **k: walks.append(1) or real(*a, **k))

    class Scaled(nn.Module):
        def __init__(self):
            super().__init__()
            self.factor = 3.0

        def __call__(self, x):
            return x * self.factor

    model, extra, offset = Scaled(), [], 1.0

    @lm.compile(model="test/model", effort="high")
    def f(x):
        y = model(x) * SCALE + offset
        for t in extra:
            y = y + t
        return y

    def check(expected):
        close(f(T([1.0, 2.0])), expected)

    check([7.0, 13.0])
    check([7.0, 13.0])
    assert len(walks) == 1                      # the second call reused the walk
    global SCALE
    SCALE = 1.0
    check([4.0, 7.0])
    offset = 0.0                                # a closure cell rebound
    check([3.0, 6.0])
    extra.append(T([10.0, 20.0]))
    check([13.0, 26.0])
    model.factor = 1.0
    check([11.0, 22.0])
    Scaled.__call__ = lambda self, x: x * 0.0   # the class changed
    check([10.0, 20.0])
    SCALE = 2.0


def test_a_missing_pi_or_bend_raises(monkeypatch):
    """Without the LLM or the prover nothing can be written and proved: the call says which is missing."""
    from lemma import gpu, verify
    monkeypatch.delenv("LEMMA_LLM")
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "GpuProgram", lambda *a, **k: pytest.fail("unexpected baseline GPU launch"))
    monkeypatch.setattr(verify, "llm_ready", lambda: verify.llm_missing() is None)
    monkeypatch.setattr(verify.shutil, "which", lambda name: None if name == "pi" else "/bin/" + name)
    compiled = lm.compile(lambda x: x * x, model="test/model", effort="high")
    with pytest.raises(verify.Rejected, match="pi is not installed") as e:
        compiled(T([2.]))
    assert "curl -fsSL https://pi.dev/install.sh | sh" in str(e.value)
    monkeypatch.setenv("LEMMA_LLM", "0")
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    close(lm.compile(lambda x: x + x, model="test/model", effort="high")(T([2.])), [4.])


def test_workspace_check_does_not_submit(monkeypatch):
    import subprocess
    import sys
    from lemma import llm, verify

    def agent(work, options, prompt, tools, *, workspace):
        assert workspace and options == llm.Options("test/provider-model", "high", 1000)
        assert "1000 model output tokens" in prompt and "def square(" in (work / "function.py").read_text()
        (work / "candidate.cu").write_text(square_cu())
        result = subprocess.run([sys.executable, "check.py"], cwd=work, text=True, capture_output=True)
        assert result.returncode == 0 and "PASS" in result.stdout, result.stderr

    monkeypatch.setattr(llm, "_run_pi", agent)
    monkeypatch.setenv("LEMMA_PI_WORKSPACE", "1")
    monkeypatch.delenv("LEMMA_LLM")

    @lm.compile(loops=False, model="test/provider-model", effort="high", token_budget=1000)
    def square(x):
        return x * x

    with pytest.raises(verify.Rejected, match="without submitting"):
        square(T([3.]))
    assert not square.kernels


@pytest.mark.parametrize("budget", [None, 1])
def test_installed_pi_continues_within_its_budget(tmp_path, monkeypatch, budget):
    import json
    from pathlib import Path
    import shutil
    import subprocess
    from lemma import llm

    if not shutil.which("pi"):
        pytest.skip("requires the Pi CLI")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "pi-config"))
    monkeypatch.setenv("PI_OFFLINE", "1")
    monkeypatch.setenv("LEMMA_LLM_TIMEOUT", "20")
    popen = subprocess.Popen

    def pi_with_fixture(argv, **kwargs):
        extension = Path(__file__).with_name("pi_submission_fixture.ts")
        return popen([*argv, "--extension", str(extension)], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", pi_with_fixture)
    checked = []
    options = llm.Options("lemma-fixture/local", "off", budget)
    with pytest.warns(llm.AgentCapabilityWarning, match="no terminal"):
        if budget == 1:
            with pytest.raises(OSError, match="without submitting.*tokens"):
                llm.generate(tmp_path, options, "Check and submit sample sources.", checked.append)
            assert checked == ["A"]
            return
        source, session = llm.generate(tmp_path, options, "Check and submit sample sources.", checked.append)
    assert source == "B" and checked == ["A", "B", "C"]
    entries = [json.loads(line) for line in (tmp_path / session).read_text().splitlines()]
    replies = [e["message"] for e in entries if e.get("message", {}).get("role") == "assistant"]
    assert replies[-1]["content"][0]["text"] == "Finished"
