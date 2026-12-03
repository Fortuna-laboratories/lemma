"""8. gpu.py: the CUDA text, compiled by NVRTC and run, against the interpreter and numpy."""
import os

import numpy as np
import pytest

import lemma as lm
from lemma import core, cuda, gpu, nn, optim, prove, verify
import lemma.nn.functional as F

from conftest import HAVE_BEND, T

pytestmark = pytest.mark.skipif(not gpu.available(), reason="needs cupy and a CUDA GPU")

import test_cuda as tc          # noqa: E402  (the kernels and traced programs under test)
import test_prove as tp         # noqa: E402

F32 = dict(rtol=2e-4, atol=2e-5)


def random_inputs(spec, seed=0):
    rng = np.random.default_rng(seed)
    return {i.name: (rng.integers(0, i.bound, i.shape) if i.kind == "index" else rng.uniform(0.5, 1.5, i.shape))
            for i in spec.inputs}


@pytest.fixture(params=list(tc.PROGRAMS), ids=list(tc.PROGRAMS))
def program(request):
    return tc.PROGRAMS[request.param]()


def test_naive_kernels_agree_with_the_interpreter(program):
    ir = program.ir
    run = gpu.GpuProgram(cuda.emit(ir), ir)
    for seed in (0, 1):
        inputs = random_inputs(ir, seed)
        want = core.run(program.spec, inputs)
        got = run(inputs)
        assert set(got) == set(ir.outputs)
        for name in ir.outputs:
            assert got[name].dtype == np.float32 and got[name].shape == (int(np.prod(ir.shape_of(name))),)
            np.testing.assert_allclose(got[name].reshape(ir.shape_of(name)), want[name], err_msg=name, **F32)


HAND_WRITTEN = {
    "matvec": (tc.MATVEC, {"o": (4,)}, lambda d: d["a"] @ d["b"]),
    "softmax": (tc.SOFTMAX, {"o": (4, 128)}, lambda d: np.exp(d["a"]) / np.exp(d["a"]).sum(1, keepdims=True)),
    "pick": (tc.PICK, {"o": (4,)}, lambda d: d["a"][np.arange(4), d["y"]]),
    "two axis": (tc.TWO_AXIS, {"o": (4, 128)}, lambda d: d["a"] + d["b"]),
    "transpose": (tc.kernel("o", [tc.M], 15, "    int r = i / 3;\n    int c = i % 3;\n    out[i] = m[c * 5 + r];"),
                  {"o": (5, 3)}, lambda d: d["m"].T),
    "select": (tc.kernel("o", [tc.B, tc.Y], 512, "    out[i] = (i % 128 == y[i / 128] ? b[i % 128] : 0.0f);"),
               {"o": (4, 128)}, lambda d: np.where(np.arange(128)[None, :] == d["y"][:, None], d["b"][None, :], 0.0)),
    "axis overflow read flat": (
        tc.kernel("o", [tc.A], 3, "    float s = 0.0f;\n    for (int j = 0; j < 200; j++) { s += a[i * 128 + j]; }\n    out[i] = s;"),
        {"o": (3,)}, lambda d: np.array([d["a"].reshape(-1)[r * 128:r * 128 + 200].sum() for r in range(3)])),
    "functions": (tc.kernel("o", [tc.B], 128, "    out[i] = (b[i] > 0.0f ? 1.0f : 0.0f) * fmaxf(b[i], 0.0f) + 1.0f / b[i]"
                                              " + expf(logf(sqrtf(b[i] * b[i]))) / 2.0f - -b[i];"),
                  {"o": (128,)}, lambda d: np.maximum(d["b"], 0) + 1 / d["b"] + np.abs(d["b"]) / 2 + d["b"]),
    # a bare thread index in a multi-axis output is the row-major position of the element
    "bare index, elementwise": (tc.kernel("o", [tc.A], 512, "    out[i] = a[i] * a[i];"), {"o": (4, 128)}, lambda d: d["a"] ** 2),
    "bare index next to per-axis indices": (tc.TWO_AXIS.replace("a[r * 128 + c]", "a[i]"), {"o": (4, 128)},
                                            lambda d: d["a"] + d["b"]),
    "bare index in a select": (tc.TWO_AXIS.replace("a[r * 128 + c]", "(i == 131 ? 1.0f : 0.0f)"), {"o": (4, 128)},
                               lambda d: (np.arange(512) == 131).reshape(4, 128) + d["b"]),
    "bare index, offset, other row length": (tc.kernel("o", [tc.A], 511, "    out[i] = a[i + 1];"), {"o": (7, 73)},
                                             lambda d: d["a"].reshape(-1)[1:].reshape(7, 73)),
    "bare index, three axes": (tc.kernel("o", [tc.A, tc.B], 512, "    out[i] = a[i] - b[i / 4];"), {"o": (4, 2, 64)},
                               lambda d: (d["a"].reshape(-1) - d["b"][np.arange(512) // 4]).reshape(4, 2, 64)),
}


@pytest.mark.parametrize("case", list(HAND_WRITTEN), ids=list(HAND_WRITTEN))
def test_lift_reads_hand_written_kernels_the_way_the_gpu_runs_them(case, rng):
    """Three-way: numpy (what the C says), the lifted program on the interpreter, the kernel on the GPU."""
    src, shapes, expected = HAND_WRITTEN[case]
    data = {"a": rng.normal(size=(4, 128)), "b": rng.normal(size=(128,)), "m": rng.normal(size=(3, 5)),
            "sc": np.array(rng.normal()), "y": rng.integers(0, 128, 4), "u": rng.integers(0, 4, 4)}
    prog = cuda.lift(src, tc.spec_with(shapes))
    want = expected(data)
    np.testing.assert_allclose(core.run(prog, data)["o"], want, rtol=1e-10)
    got = gpu.GpuProgram(src, prog)(data)["o"].reshape(shapes["o"])
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("case", list(tc.COMMENTS), ids=list(tc.COMMENTS))
def test_comments_are_read_the_way_nvrtc_reads_them(case, rng):
    """The lift says the kernel stores b or 2 * b; the compiler must agree about which text is live."""
    body, factor = tc.COMMENTS[case]
    src = tc.kernel("o", [tc.B], 128, body)
    prog = cuda.lift(src, tc.spec_with({"o": (128,)}))
    b = rng.normal(size=(128,))
    got = gpu.GpuProgram(src, prog)({"b": b, "a": np.zeros((4, 128)), "m": np.zeros((3, 5)), "sc": np.zeros(()),
                                     "y": np.zeros(4, dtype=int), "u": np.zeros(4, dtype=int)})["o"]
    np.testing.assert_allclose(got, b * factor, **F32)


@pytest.mark.parametrize("name", list(tc.ARGUMENT_NAMES))
def test_naive_kernels_compile_with_any_argument_name(name, rng):
    """An argument called s0, i, out, ... is renamed in the program, so NVRTC sees no redeclaration."""
    ns = {}
    exec(f"def f({name}):\n    return {name}.sum(2)\n", ns)
    k = tc.traced(ns["f"], lm.rand(2, 3, 4))
    x = rng.normal(size=(2, 3, 4))
    got = gpu.GpuProgram(cuda.emit(k.ir), k.ir)({tc.ARGUMENT_NAMES[name]: x})["ret"]
    np.testing.assert_allclose(got.reshape(2, 3), x.sum(2), **F32)


def test_index_inputs_are_bounds_checked_before_launch():
    k = tc.PROGRAMS["pick"]()
    run = gpu.GpuProgram(cuda.emit(k.ir), k.ir)
    inputs = random_inputs(k.ir)
    run(inputs)
    inputs["y"] = np.array([0, 5, 2, 2])
    with pytest.raises(IndexError):
        run(inputs)


def test_more_elements_than_one_block(rng):
    """Outputs larger than a block (256 threads) and not a multiple of it."""
    k = tc.traced(lambda a, b: a * b + 1.0, lm.rand(7, 131), lm.rand(131))
    a, b = rng.normal(size=(7, 131)), rng.normal(size=(131,))
    got = gpu.GpuProgram(cuda.emit(k.ir), k.ir)({"a": a, "b": b})["ret"]
    np.testing.assert_allclose(got.reshape(7, 131), a * b + 1.0, **F32)


# -- through @lm.compile ---------------------------------------------------------------------------

def build_step():
    lm.manual_seed(0)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(6, 4)
            self.l2 = nn.Linear(4, 3)

        def __call__(self, x):
            return self.l2(F.relu(self.l1(x.flatten(1))))

    model = Net()
    opt = optim.Adam(model.parameters(), lr=0.01)

    def step(x, y):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss

    return model, step


def test_compiled_function_runs_naive_kernels_on_the_gpu(monkeypatch, rng):
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    x, y = T(rng.normal(size=(5, 2, 3))), lm.tensor([0, 1, 2, 1, 0])
    m1, plain = build_step()
    m2, traced = build_step()
    step = lm.compile(traced, model="test/model", effort="high")
    for _ in range(4):
        np.testing.assert_allclose(step(x, y).item(), plain(x, y).item(), rtol=2e-3)
        for p, q in zip(m1.parameters(), m2.parameters()):
            np.testing.assert_allclose(q.numpy(), p.numpy(), rtol=5e-3, atol=5e-4)
    assert step.status == "reference" and step.last.detail == "naive kernels on the GPU"
    assert isinstance(step.last.executor, gpu.GpuProgram)


def test_cpu_device_keeps_the_interpreter(rng):
    _, traced = build_step()
    step = lm.compile(traced, model="test/model", effort="high")
    step(T(rng.normal(size=(5, 2, 3))), lm.tensor([0, 1, 2, 1, 0]))
    assert step.last.executor is None and step.last.detail == "no candidate"


@pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")
def test_proven_candidate_runs_on_the_gpu(monkeypatch, rng):
    monkeypatch.setenv("LEMMA_DEVICE", "auto")
    f, results = tp.run_with(tp.SWAPPED, rng)
    assert f.status == "verified" and f.last.detail == "proven candidate, 1 kernels on the GPU"
    assert isinstance(f.last.executor, gpu.GpuProgram)
    assert f.last.executor.source == tp.SWAPPED          # the supplied text runs, not a re-print of its IR
    assert f.last.executor.source != cuda.emit(f.last.candidate)
    for got, want in results:
        np.testing.assert_allclose(got, want, **F32)


def test_a_candidate_the_gpu_computes_differently_is_never_installed(monkeypatch, rng):
    """`010` is 8 in C, so this kernel sums 8 of the 10 columns.  The front-end refuses
    the literal, and the compiled call raises instead of running anything."""
    monkeypatch.setenv("LEMMA_DEVICE", "auto")

    def rowsum(a):
        return a.sum(1)

    k0 = tc.traced(rowsum, lm.rand(3, 10))
    candidate = ("__global__ void ret(float* out, const float* a) {\n" + tc.PROLOGUE.format(n=3)
                 + "    float s0 = 0.0f;\n    for (int k0 = 0; k0 < 010; k0++) {\n        s0 += a[((i * 10) + k0)];\n    }\n"
                 "    out[i] = s0;\n}\n")
    with open(os.path.join(k0.dir, "candidate.cu"), "w") as fh:
        fh.write(candidate)
    f = lm.compile(rowsum, model="test/model", effort="high")
    with pytest.raises(verify.Rejected) as e:
        f(T(rng.uniform(1.0, 2.0, size=(3, 10))))
    k = e.value.kernel
    assert k.dir == k0.dir
    assert "rejected by the front-end" in k.detail and "number '01'" in k.detail
    assert k.executor is None


def _adam_run(steps):
    lm.manual_seed(0)
    model = nn.Linear(6, 3)
    opt = optim.Adam(model.parameters(), lr=0.01)

    @lm.compile(model="test/model", effort="high")
    def step(x, y):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss

    x, y = lm.rand(4, 6), lm.tensor([0, 2, 1, 2])
    losses = [step(x, y) for _ in range(steps)]
    return step, model, opt, losses


def test_training_state_stays_on_the_gpu_between_steps(monkeypatch):
    """The weights and the moments a step returns are read in place by the next step and
    come back to the host only when asked for, with the same values as the interpreter."""
    monkeypatch.setenv("LEMMA_DEVICE", "cpu")
    _, ref_model, ref_opt, ref_losses = _adam_run(5)
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")
    step, model, opt, losses = _adam_run(5)
    assert step.last.executor is not None
    for t in (model.weight, opt.m[0], opt.b1t, losses[-1]):
        assert t._v.device is not None and t._v._data is None      # nothing downloaded yet
    for got, want in zip(losses, ref_losses):
        np.testing.assert_allclose(got.item(), want.item(), **F32)
    for got, want in [(model.weight, ref_model.weight), (model.bias, ref_model.bias),
                      (opt.m[0], ref_opt.m[0]), (opt.v[1], ref_opt.v[1]), (opt.b2t, ref_opt.b2t)]:
        np.testing.assert_allclose(got.numpy(), want.numpy(), **F32)


def test_an_earlier_result_is_not_overwritten_by_a_later_call(monkeypatch):
    monkeypatch.setenv("LEMMA_DEVICE", "gpu")

    @lm.compile(model="test/model", effort="high")
    def double(a):
        return a * 2.0

    first = double(T(np.arange(8.0)))   # the tracing call: computed on the host
    second = double(first)
    third = double(second)              # reads the second result in place
    assert second._v.device is not None and third._v.device is not None
    np.testing.assert_allclose(first.numpy(), np.arange(8.0) * 2, **F32)
    np.testing.assert_allclose(second.numpy(), np.arange(8.0) * 4, **F32)
    np.testing.assert_allclose(third.numpy(), np.arange(8.0) * 8, **F32)
