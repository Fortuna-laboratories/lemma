"""aten.py and lemma/torch.py: PyTorch programs, read from the Core ATen graph torch.export records.

The reader is checked against PyTorch itself: each operation it reads is lifted from a small
PyTorch function, and the lifted program, run by the reference interpreter, must give what
PyTorch gives on the same inputs (on the CPU, at a few elements), index inputs at 0 and at
their largest value included. Then what the reader must refuse, then proofs in Bend: PyTorch
functions proved equal to each other and to Lemma functions, and wrong ones refused.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

import lemma as lm  # noqa: E402
import lemma.nn.functional as F  # noqa: E402
from lemma import aten, core, verify  # noqa: E402
from lemma import torch as lt  # noqa: E402

from conftest import HAVE_BEND  # noqa: E402

needs_bend = pytest.mark.skipif(not HAVE_BEND, reason="bend is not installed")


def R(*shape):
    return (shape, "real", None)


def Ix(bound, *shape):
    return (shape, "index", bound)


def sample(inputs, rng):
    data = {}
    for name, (shape, kind, bound) in inputs.items():
        if kind == "real":
            data[name] = rng.standard_normal(shape).astype(np.float32)
        else:
            top = (bound or 10) - 1
            values = np.concatenate([[0, top], rng.integers(0, top + 1, size=max(int(np.prod(shape)) - 2, 0))])
            data[name] = values[:int(np.prod(shape))].reshape(shape).astype(np.int64)
    return data


def exported(fn, inputs, rng=None):
    data = sample(inputs, rng or np.random.default_rng(0))
    return aten.export(fn, [torch.from_numpy(v) for v in data.values()]), data


def bounds(inputs):
    return {n: b for n, (_, kind, b) in inputs.items() if kind == "index"}


def lift(fn, inputs):
    return aten.read_reference(exported(fn, inputs)[0], bounds(inputs))[0]


class Linear3(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(x)


class Linear2(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return torch.relu(self.fc(x))


# -- the reading, against PyTorch ----------------------------------------------------------------

AGREE = {
    "add sub mul neg": (lambda a, b: -(a + b) * (a - b), {"a": R(3, 4), "b": R(3, 4)}),
    "numbers in the program": (lambda a: a * 0.5 + 2.0 - a / 3.0 + 1.5 * a - 4 / (a * a + 1), {"a": R(5)}),
    "divide": (lambda a, b: a / (b * b + 1.0) + a / 4.0, {"a": R(5), "b": R(5)}),
    "exp log sqrt rsqrt reciprocal": (lambda a, b: a.exp() + (b * b + 1).log() + (b * b).sqrt()
                                      + (b * b + 1).rsqrt() + torch.reciprocal(b * b + 1), {"a": R(5), "b": R(5)}),
    "relu clamp sigmoid tanh": (lambda a: torch.relu(a) + a.clamp(min=0) + torch.sigmoid(a) + torch.tanh(a),
                                {"a": R(6)}),
    "gelu (tanh)": (lambda a: TF.gelu(a, approximate="tanh"), {"a": R(6)}),
    "silu": (lambda a: TF.silu(a), {"a": R(6)}),
    "powers": (lambda a, b: a ** 2 + a ** 3 + (b * b + 1) ** 0.5 + (b * b + 1) ** -1 + (b * b + 1) ** -0.5,
               {"a": R(5), "b": R(5)}),
    "maximum": (lambda a, b: torch.maximum(a, b), {"a": R(3, 4), "b": R(3, 4)}),
    "broadcasting": (lambda a, c, d: a + c * d, {"a": R(3, 4), "c": R(4), "d": R(3, 1)}),
    "view permute expand": (lambda x: x.permute(2, 0, 1).reshape(4, 6) + x.reshape(-1)[:4].unsqueeze(1).expand(4, 6),
                            {"x": R(2, 3, 4)}),
    "unsqueeze squeeze transpose": (lambda x: x.unsqueeze(0).transpose(1, 2).squeeze(0) * 2.0, {"x": R(3, 4)}),
    "slice and select": (lambda x: x[:, 1:5:2] * x[1, 2] + x[-1, :2], {"x": R(3, 6)}),
    "sum mean amax": (lambda a: a.sum(1) + a.mean(1) + a.amax(1) + a.sum() + a.mean()
                      + a.sum(1, keepdim=True)[:, 0] + a.amax(-1, keepdim=True)[:, 0], {"a": R(3, 4)}),
    "a sum over two axes": (lambda a: a.sum((0, 2)) + a.mean((0, 2)), {"a": R(2, 3, 4)}),
    "matrix products": (lambda a, w, x, y: a @ w + torch.bmm(x, y).sum(0)[:, :2], {"a": R(3, 4), "w": R(4, 2),
                                                                                  "x": R(2, 3, 5), "y": R(2, 5, 4)}),
    "linear": (lambda x, w, b: TF.linear(x, w, b), {"x": R(2, 5, 4), "w": R(3, 4), "b": R(3)}),
    "products over merged axes": (lambda x, w, q, k: (x @ w).sum(-1) + (x.reshape(2, 5, 2, 2).permute(0, 2, 1, 3)
                                                                    .reshape(2, 5, 4) @ w).sum(-1)
                                  + (q @ k.transpose(-1, -2)).sum((1, 3))[:, :5],
                                  {"x": R(2, 5, 4), "w": R(4, 3), "q": R(2, 3, 6, 4), "k": R(2, 3, 6, 4)}),
    "softmax and log_softmax": (lambda a: torch.softmax(a, 0) + TF.log_softmax(a, -1), {"a": R(3, 4)}),
    "layer_norm": (lambda x, w, b: TF.layer_norm(x, (4,), w, b) + TF.layer_norm(x, (3, 4)),
                   {"x": R(2, 3, 4), "w": R(4), "b": R(4)}),
    "rms norm": (lambda x, w: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w, {"x": R(3, 8), "w": R(8)}),
    "embedding": (lambda w, y: TF.embedding(y, w), {"w": R(10, 4), "y": Ix(10, 2, 3)}),
    "indexing a table": (lambda w, y: w[y] + w[:, y].T, {"w": R(4, 4), "y": Ix(4, 4)}),
    "a lookup per row": (lambda x, y: x[torch.arange(4), y] + x.gather(1, y[:, None])[:, 0], {"x": R(4, 10),
                                                                                            "y": Ix(10, 4)}),
    "index arithmetic": (lambda w, y: TF.embedding(y * 2 + 1, w), {"w": R(10, 3), "y": Ix(5, 4)}),
    "cross entropy": (lambda x, y: TF.cross_entropy(x, y), {"x": R(4, 10), "y": Ix(10, 4)}),
    "where on indices": (lambda a, b, y: torch.where(y == 3, a, b) + (y != 2).float() * a, {"a": R(5), "b": R(5),
                                                                                            "y": Ix(5, 5)}),
    "where and zeros_like of a view": (lambda a, b, y: torch.where(y == 3, a.view(5), b) + torch.zeros_like(a.view(5)),
                                       {"a": R(5, 1), "b": R(5), "y": Ix(5, 5)}),
    "a constant tensor": (lambda a: a / torch.sqrt(torch.tensor(16.0)) + torch.tensor(2.0), {"a": R(3)}),
    "logical_not, int narrowing, sum of everything": (
        lambda a, y: torch.where(torch.logical_not(y.to(torch.int32) == 2), a, -a) + a.sum(),
        {"a": R(5), "y": Ix(5, 5)}),
    "a linear layer on a batch of sequences": (Linear3(), {"x": R(2, 5, 4)}),
    "constants": (lambda a: a + torch.zeros_like(a) + torch.full((3, 4), 2.0) + torch.ones(4), {"a": R(3, 4)}),
    "attention": (lambda q, k, v: TF.scaled_dot_product_attention(q, k, v), {"q": R(2, 3, 5, 16), "k": R(2, 3, 6, 16),
                                                                            "v": R(2, 3, 6, 8)}),
    "attention at a scale, of a width not a square": (
        lambda q, k, v: TF.scaled_dot_product_attention(q, k, v) + TF.scaled_dot_product_attention(q, k, v, scale=0.3),
        {"q": R(5, 6), "k": R(7, 6), "v": R(7, 2)}),
}


@pytest.mark.parametrize("name", AGREE)
def test_the_reading_gives_what_pytorch_gives(name, rng):
    fn, inputs = AGREE[name]
    ep, data = exported(fn, inputs, rng)
    program = aten.read_reference(ep, bounds(inputs))[0]
    with torch.no_grad():
        want = fn(*(torch.from_numpy(v) for v in data.values()))
    want = want if isinstance(want, (tuple, list)) else (want,)
    state = {n: v.detach().numpy() for n, (_, v) in aten.module_state(ep).items()}
    got = core.run(program, data | state)
    for out, w in zip(program.outputs, want, strict=True):
        np.testing.assert_allclose(np.asarray(got[out]).reshape(tuple(w.shape)), w.numpy(), rtol=1e-4, atol=1e-4)


def test_a_module_s_parameters_are_inputs_named_as_lemma_names_them(rng):
    ep = aten.export(Linear2(), [torch.randn(2, 4)])
    assert [n for n, _, _ in aten.placeholders(ep)] == ["self_fc_weight", "self_fc_bias", "x"]
    assert [role for _, role, _ in aten.placeholders(ep)] == ["parameter", "parameter", "input"]
    program = aten.read_reference(ep)[0]
    assert "self_fc_weight" in program.text()


def test_each_operation_is_one_definition_and_layout_is_free():
    text = lift(lambda x, w, b: torch.relu(x @ w + b), {"x": R(4, 8), "w": R(8, 16), "b": R(16)}).text()
    assert "sum[" in text and "x[v0, " in text and "relu(" in text and "+ b[v1]" in text


# -- what is refused ---------------------------------------------------------------------------

class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("seen", torch.zeros(3))

    def forward(self, x):
        self.seen.add_(x)
        return x * 2.0


REFUSED = {
    "a causal mask": (lambda q, k, v: TF.scaled_dot_product_attention(q, k, v, is_causal=True),
                      {"q": R(4, 8), "k": R(4, 8), "v": R(4, 8)}, "is_causal"),
    "an attention mask": (lambda q, k, v, m: TF.scaled_dot_product_attention(q, k, v, attn_mask=m),
                          {"q": R(4, 8), "k": R(4, 8), "v": R(4, 8), "m": R(4, 4)}, "attn_mask"),
    "dropout": (lambda a: TF.dropout(a, 0.5, training=True), {"a": R(4)}, "not read"),
    "gelu with erf": (lambda a: TF.gelu(a), {"a": R(4)}, "no erf"),
    "a comparison of numbers": (lambda a: torch.where(a > 0, a, 2 * a), {"a": R(3)}, "only comparisons of indices"),
    "add with alpha": (lambda a, b: torch.add(a, b, alpha=2), {"a": R(3), "b": R(3)}, "alpha"),
    "an index past the table": (lambda w, y: TF.embedding(y, w), {"w": R(10, 4), "y": Ix(12, 3)}, "bound"),
    "an index past an axis": (lambda w, y: w[y], {"w": R(10, 4), "y": Ix(11, 3)}, "bound"),
    "an index with no bound": (lambda w, y: w[y], {"w": R(10, 4), "y": Ix(None, 3)}, "give the bound"),
    "a wider float": (lambda a: a.double().sum().float(), {"a": R(3)}, "FP32"),
    "a table of constants": (lambda a: a + torch.tensor([1.0, 2.0, 3.0]), {"a": R(3)}, "different elements"),
    "a power of four": (lambda a: a ** 4, {"a": R(3)}, "powers read"),
    "joined numbers": (lambda a, b: torch.cat([a, b]) * 2.0, {"a": R(3), "b": R(2)}, "concatenate is read only"),
    "indices turned into numbers": (lambda a, y: a * y.float(), {"a": R(3), "y": Ix(4, 3)}, "does not turn indices"),
    "an index times a negative number": (lambda w, y: TF.embedding(y * -1, w), {"w": R(10, 4), "y": Ix(10, 3)},
                                         "negative"),
    "an arange of numbers": (lambda a: a + torch.arange(4.0), {"a": R(4)}, "arange of numbers"),
    "clamp from a number": (lambda a: a.clamp(min=0.5), {"a": R(4)}, "clamp"),
    "a buffer the function changes": (Counter(), {"x": R(3)}, "changes its inputs or buffers"),
    "index tensors at axes apart": (lambda w, y: w[y, :, y], {"w": R(4, 3, 4), "y": Ix(4, 2)}, "not adjacent"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_the_reader_refuses(name):
    fn, inputs, why = REFUSED[name]
    with pytest.raises(aten.Reject, match=why):
        lift(fn, inputs)


def test_the_inputs_must_be_the_spec_inputs():
    ep, _ = exported(lambda a, b: a + b, {"a": R(3), "b": R(3)})
    ref = aten.read_reference(ep)[0]
    with pytest.raises(aten.Reject, match="takes 2 inputs"):
        aten.lift(ep, ref, ["a"])
    with pytest.raises(aten.Reject, match="no input"):
        aten.lift(ep, ref, ["a", "c"])


# -- proofs --------------------------------------------------------------------------------------

def sdpa(q, k, v):
    return TF.scaled_dot_product_attention(q, k, v)


def attention(q, k, v):
    return torch.softmax(q @ k.transpose(-1, -2) * 0.25, -1) @ v


def attention_einsum(q, k, v):
    s = torch.einsum("bld,bsd->bls", q, k) / 4
    e = (s - s.amax(-1, keepdim=True)).exp()
    return torch.einsum("bls,bsd->bld", e / e.sum(-1, keepdim=True), v)


def layer_norm(x, w, b):
    return TF.layer_norm(x, (16,), w, b)


def layer_norm_by_hand(x, w, b):
    m = x.mean(-1, keepdim=True)
    xc = x - m
    return xc * torch.rsqrt((xc * xc).mean(-1, keepdim=True) + 1e-5) * w + b


def cross_entropy(x, y):
    return TF.cross_entropy(x, y)


def cross_entropy_by_hand(x, y):
    return -TF.log_softmax(x, -1)[torch.arange(4), y].mean()


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 32)
        self.out = nn.Linear(32, 8)

    def forward(self, x):
        return torch.softmax(self.out(torch.relu(self.fc(x))), -1)


class MLPByHand(MLP):
    def forward(self, x):
        h = (x @ self.fc.weight.T + self.fc.bias).clamp_min(0)
        return torch.softmax(h @ self.out.weight.T + self.out.bias, -1)


class Linear3ByHand(Linear3):
    def forward(self, x):
        return x @ self.fc.weight.T + self.fc.bias


class Buffered(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.register_buffer("scale", torch.full((16,), v))

    def forward(self, x):
        return x * self.scale


class MLPWrongLayer(MLP):
    def forward(self, x):
        h = (x @ self.fc.weight.T + self.fc.bias).clamp_min(0)
        return torch.softmax(h @ self.out.weight.T, -1)


QKV = (torch.randn(2, 8, 16), torch.randn(2, 8, 16), torch.randn(2, 8, 16))
LN = (torch.randn(4, 16), torch.randn(16), torch.randn(16))
CE = (torch.randn(4, 10), torch.randint(0, 10, (4,)))

PROVED = {
    "attention, as softmax": (sdpa, attention, QKV),
    "attention, with einsum and a shift": (sdpa, attention_einsum, QKV),
    "layer norm by hand": (layer_norm, layer_norm_by_hand, LN),
    "cross entropy by hand": (cross_entropy, cross_entropy_by_hand, CE),
    "gelu by hand": (lambda x: TF.gelu(x, approximate="tanh"),
                     lambda x: 0.5 * x * (1 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3))),
                     (torch.randn(4, 6),)),
    "a module and the same module by hand": (MLP(), MLPByHand(), (torch.randn(4, 16),)),
    "a linear layer on a batch of sequences, by hand": (Linear3(), Linear3ByHand(), (torch.randn(2, 5, 4),)),
}

WRONG = {
    "attention at the wrong scale": (sdpa, lambda q, k, v: torch.softmax(q @ k.transpose(-1, -2) * 0.125, -1) @ v, QKV),
    "attention over the wrong axis": (sdpa, lambda q, k, v: torch.softmax(q @ k.transpose(-1, -2) * 0.25, -2) @ v, QKV),
    "layer norm at another eps": (layer_norm, lambda x, w, b: TF.layer_norm(x, (16,), w, b, eps=1e-6), LN),
    "cross entropy summed": (cross_entropy, lambda x, y: -TF.log_softmax(x, -1)[torch.arange(4), y].sum(), CE),
    "a module without a bias": (MLP(), MLPWrongLayer(), (torch.randn(4, 16),)),
    "another constant": (lambda x: x / torch.sqrt(torch.tensor(16.0)), lambda x: x / torch.sqrt(torch.tensor(64.0)),
                         (torch.randn(3),)),
}


def same_state(ref, cand):
    if isinstance(ref, nn.Module):
        cand.load_state_dict(ref.state_dict())
    return ref, cand


@needs_bend
@pytest.mark.parametrize("name", PROVED)
def test_two_pytorch_functions_are_proved_equal(name):
    ref, cand, args = PROVED[name]
    ref, cand = same_state(ref, cand)
    pair = lt.prove_pair(ref, cand, args, bounds={"y": 10})
    assert pair.result.ok and pair.result.claim


@needs_bend
@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_pytorch_function_is_refused(name):
    ref, cand, args = WRONG[name]
    ref, cand = same_state(ref, cand)
    with pytest.raises(verify.Rejected, match="not proved equal"):
        lt.prove_pair(ref, cand, args, bounds={"y": 10})


@needs_bend
def test_a_candidate_that_is_not_read_is_refused_and_a_reference_that_is_not_read_is_unread():
    with pytest.raises(verify.Rejected, match="not read"):
        lt.prove_pair(sdpa, lambda q, k, v: TF.scaled_dot_product_attention(q, k, v, is_causal=True), QKV)
    with pytest.raises(lt.Unread):
        lt.prove_pair(lambda q, k, v: TF.scaled_dot_product_attention(q, k, v, is_causal=True), sdpa, QKV)


def traced(fn, args):
    compiled = lm.compile(fn, loops=False, model="test/model", effort="high")
    compiled(*args)
    return compiled.last.ir


@needs_bend
def test_pytorch_functions_are_proved_against_lemma_functions(rng):
    x, w, b, v = (rng.standard_normal(s).astype(np.float32) for s in [(4, 8), (8, 16), (16,), (16, 3)])
    spec = traced(lambda x, w, b, v: F.softmax((x @ w + b).relu() @ v), [lm.tensor(a) for a in (x, w, b, v)])
    torch_args = [torch.from_numpy(a) for a in (x, w, b, v)]
    proved = lt.prove(spec, lambda x, w, b, v: torch.softmax(torch.relu(x @ w + b) @ v, -1), torch_args)
    assert proved.result.ok and proved.params == ["x", "w", "b", "v"]
    with pytest.raises(verify.Rejected, match="not proved equal to the spec"):
        lt.prove(spec, lambda x, w, b, v: torch.softmax(torch.relu(x @ w) @ v, -1), torch_args)

    logits, wl = rng.standard_normal((4, 8)).astype(np.float32), rng.standard_normal((8, 10)).astype(np.float32)
    y = rng.integers(0, 10, size=4)
    spec = traced(lambda logits, w, y: F.cross_entropy(logits @ w, y), [lm.tensor(logits), lm.tensor(wl), lm.tensor(y)])
    proved = lt.prove(spec, lambda logits, w, y: TF.cross_entropy(logits @ w, y),
                      [torch.from_numpy(logits), torch.from_numpy(wl), torch.from_numpy(y)])
    assert proved.result.ok


@needs_bend
def test_a_pytorch_module_is_proved_against_a_lemma_module(rng):
    class Net(lm.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = lm.nn.Linear(4, 3)

        def __call__(self, x):
            return self.fc(x).relu()

    net = Net()
    compiled = lm.compile(Net.__call__, loops=False, model="test/model", effort="high")
    compiled(net, lm.tensor(rng.standard_normal((2, 4))))
    proved = lt.prove(compiled.last.ir, Linear2(), [torch.randn(2, 4)])
    assert proved.result.ok and proved.params == ["self_fc_weight", "self_fc_bias", "x"]


# -- the command line ----------------------------------------------------------------------------

@needs_bend
def test_cli_two_pytorch_files(tmp_path, capsys):
    """`lemma equiv torch_naive.py torch_fast.py:attention`: shapes from INPUTS in the reference."""
    from pathlib import Path
    from lemma import cli
    here = Path(__file__).resolve().parent.parent / "examples" / "equiv"
    naive, fast = str(here / "torch_naive.py"), str(here / "torch_fast.py")
    assert cli.main(["equiv", naive, f"{fast}:attention", "--save", str(tmp_path)]) == cli.PROVED
    out = capsys.readouterr().out
    assert "PROVED" in out and (tmp_path / "reference.aten").exists() and (tmp_path / "CLAIM.bend").exists()
    assert cli.main(["equiv", naive, f"{fast}:wrong_heads"]) == cli.REFUSED
    assert "REFUSED" in capsys.readouterr().out


@needs_bend
def test_cli_pytorch_index_inputs(tmp_path, capsys):
    from lemma import cli
    ref, cand = tmp_path / "ref.py", tmp_path / "cand.py"
    ref.write_text("import torch.nn.functional as F\n\ndef loss(x, y):\n    return F.cross_entropy(x, y)\n")
    cand.write_text("import torch\n\ndef loss(x, y):\n"
                    "    return -torch.log_softmax(x, -1)[torch.arange(4), y].mean()\n")
    flags = ["--input", "x=f32[4,10]", "--input", "y=i64[4]<10"]
    assert cli.main(["equiv", str(ref), str(cand), *flags]) == cli.PROVED, capsys.readouterr()
    # flags in another order bind by name
    assert cli.main(["equiv", str(ref), str(cand), *flags[2:], *flags[:2]]) == cli.PROVED, capsys.readouterr()
    assert cli.main(["equiv", str(ref), str(cand), *flags, "--input", "z=f32[2]"]) == cli.ERROR
    assert "no argument z" in capsys.readouterr().err
    assert cli.main(["equiv", str(ref), str(cand), "--input", "x=f32[4,10]", "--input", "y=i64[4]<11"]) == cli.ERROR
    assert "bound" in capsys.readouterr().err


@needs_bend
def test_two_modules_must_hold_the_same_tensors():
    """A module's parameters and buffers are inputs both sides share by name: their values must
    be the same, or two different modules would be proved equal as functions of them."""
    with pytest.raises(verify.Rejected, match="different values"):
        lt.prove_pair(Buffered(1.0), Buffered(2.0), (torch.randn(4, 16),))
    with pytest.raises(verify.Rejected, match="different values"):
        lt.prove_pair(MLP(), MLPByHand(), (torch.randn(4, 16),))
    with pytest.raises(verify.Rejected, match="different tensors"):
        lt.prove_pair(Buffered(1.0), lambda x: x * 1.0, (torch.randn(4, 16),))
    assert lt.prove_pair(Buffered(1.0), Buffered(1.0), (torch.randn(4, 16),)).result.ok


@needs_bend
def test_cli_two_module_classes_share_the_reference_weights(tmp_path, capsys):
    from lemma import cli
    ref, cand = tmp_path / "ref.py", tmp_path / "cand.py"
    ref.write_text("import torch\n\nclass Net(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n"
                   "        self.fc = torch.nn.Linear(4, 3)\n\n    def forward(self, x):\n        return self.fc(x)\n")
    cand.write_text("import torch\n\nclass Net(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n"
                    "        self.fc = torch.nn.Linear(4, 3)\n\n    def forward(self, x):\n"
                    "        return x @ self.fc.weight.T + self.fc.bias\n")
    assert cli.main(["equiv", f"{ref}:Net", f"{cand}:Net", "--input", "x=f32[2,5,4]"]) == cli.PROVED, capsys.readouterr()


# -- how the two programs are paired (found in review) -------------------------------------------

class IndexBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("idx", torch.tensor([7, 7, 7]))

    def forward(self, x):
        return x * 1.0


class IndexBufferCompared(IndexBuffer):
    def forward(self, x):
        return torch.where(self.idx < 5, x, -x)


@needs_bend
def test_results_are_paired_by_their_structure_not_their_order():
    with pytest.raises(verify.Rejected, match="different structures"):
        lt.prove_pair(lambda x: {"a": x + 1.0, "b": x * 2.0}, lambda x: {"b": x + 1.0, "a": x * 2.0}, (torch.randn(4),))


def test_one_example_tensor_given_for_two_arguments_is_refused():
    """torch.export would read them as one input; copying them instead could change the program
    (strides, requires_grad), so they are refused."""
    x = torch.randn(4, 8)
    with pytest.raises(lt.Unread, match="shares memory"):
        lt.prove_pair(lambda q, k, v: torch.softmax(q @ k.T, -1) @ v,
                      lambda q, k, v: torch.softmax(k @ q.T, -1) @ v, (x, x, x))
    with pytest.raises(lt.Unread, match="shares memory"):
        lt.prove_pair(lambda a, b: a + b, lambda a, b: a + b, (x, x[1:]))


@needs_bend
def test_the_examples_are_exported_as_given():
    v = torch.tensor([1.0, 0.0, 2.0, 0.0])[::2]                # not contiguous
    with pytest.raises(verify.Rejected, match="not proved equal"):
        lt.prove_pair(lambda x: x, lambda x: x if x.is_contiguous() else -x, (v,))


@needs_bend
def test_programs_exported_with_keywords_in_another_order_are_refused():
    x, a, b = torch.randn(3), torch.randn(3), torch.randn(3)
    ref = aten.export(lambda x, a, b: a - b, (x,), {"a": a, "b": b})
    cand = aten.export(lambda x, a, b: b - a, (x,), {"b": b, "a": a})
    with pytest.raises(verify.Rejected, match="different structure"):
        lt.prove_programs(ref, cand)


def test_an_index_buffer_must_be_inside_its_bound():
    with pytest.raises(lt.Unread, match="outside"):
        lt.prove_pair(IndexBuffer(), IndexBufferCompared(), (torch.randn(3),), bounds={"self_idx": 5})


class _ReshapeSqueeze(nn.Module):
    def forward(self, x):
        return torch.ops.aten.squeeze.dims(torch.ops.aten.reshape.default(x, [3, 1, 2]), [])


def test_reshape_and_squeeze_of_no_axes_as_exported_without_decomposition():
    program = aten.read_reference(torch.export.export(_ReshapeSqueeze(), (torch.randn(6),)))[0]
    x = np.arange(6, dtype=np.float32)
    np.testing.assert_allclose(core.run(program, {"x": x})["out"], x.reshape(3, 1, 2))


# -- found in the review of PR 24 ----------------------------------------------------------------

@needs_bend
def test_integers_that_wrap_in_32_bits_are_refused():
    x, y = torch.randn(2), torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(verify.Rejected, match="32 bit"):
        lt.prove_pair(lambda y, x: x, lambda y, x: torch.where(y < 2**31, x, -x), (y, x), bounds={"y": 2})
    with pytest.raises(verify.Rejected, match="wraps around"):
        lt.prove_pair(lambda x: x, lambda x: torch.where(torch.arange(2**31, 2**31 + 2, dtype=torch.int32) >= 0, x, -x),
                      (x,))


def test_two_arguments_that_make_one_identifier_are_refused():
    i, x = torch.tensor([0, 1]), torch.randn(2)
    with pytest.raises(lt.Unread, match="both named i_"):
        lt.prove_pair(lambda i, i_, x: x, lambda i, i_, x: torch.where(i < 2, x, -x), (i, i.clone(), x),
                      bounds={"i": 10, "i_": 2})


def test_a_bound_is_found_by_the_argument_s_own_name():
    ep = aten.export(lambda y, z: TF.embedding(y, z), (torch.tensor([0, 1]), torch.randn(3, 2)))
    inputs = aten.signature(ep, {"y": 3, "arg0": 1})[0]
    assert inputs[0].bound == 3


@needs_bend
def test_a_lemma_spec_with_arguments_that_make_one_identifier_is_not_bound_by_guess():
    c = lm.compile(lambda k1, k1_: k1 - k1_, loops=False, model="test/model", effort="high")
    c(lm.tensor(np.array([1.0, 2.0])), lm.tensor(np.array([3.0, 8.0])))
    with pytest.raises(verify.Rejected, match="both named"):
        lt.prove(c.last.ir, lambda k1, k1_: k1_ - k1, (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 8.0])))


def test_a_check_of_strides_is_refused():
    with pytest.raises(aten.Reject, match="strides"):
        lift(lambda x: torch.ops.aten._assert_tensor_metadata(x, stride=[4, 1]) or x * 1.0, {"x": R(4, 4)})


@needs_bend
def test_scalars():
    s = (torch.tensor(1.5),)
    for f in (lambda x: x.sum(0), lambda x: x.mean(-1), lambda x: x.amax(0), lambda x: x.softmax(0),
              lambda x: TF.log_softmax(x, 0)):
        assert lt.prove_pair(f, f, s).result.ok
    assert lt.prove_pair(lambda x: x + torch.scalar_tensor(1), lambda x: x + 1.0, (torch.randn(2),)).result.ok


@needs_bend
def test_cli_files_that_import_both_frameworks_need_one_named(tmp_path, capsys):
    pytest.importorskip("jax")
    from lemma import cli
    ref, cand = tmp_path / "ref.py", tmp_path / "cand.py"
    ref.write_text("import torch\nimport jax\n\ndef f(x):\n    return x\n")
    cand.write_text("import torch\nimport jax\n\ndef f(x):\n    return x.transpose(0, 1)\n")
    assert cli.main(["equiv", str(ref), str(cand), "--input", "x=f32[2,2]"]) == cli.ERROR
    assert "--framework" in capsys.readouterr().err
    assert cli.main(["equiv", str(ref), str(cand), "--input", "x=f32[2,2]", "--framework", "torch"]) == cli.REFUSED
    assert "framework PyTorch" in capsys.readouterr().out
