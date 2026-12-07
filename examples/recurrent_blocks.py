"""Small full recurrent blocks for checking projections, readouts, and continuation state."""
import lemma as lm
from lemma.nn import functional as F


# The production frontend captures these two loop bodies independently.
def gru(x, h, wi, wh, bi, bh):
    rows = []
    for t in range(x.shape[0]):
        inputs = (wi * x[t]).sum(2) + bi
        hidden = (wh * h).sum(2) + bh
        reset = 1 / (1 + (-(inputs[0] + hidden[0])).exp())
        keep = 1 / (1 + (-(inputs[1] + hidden[1])).exp())
        candidate = 2 / (1 + (-2 * (inputs[2] + reset * hidden[2])).exp()) - 1
        h = (1 - keep) * candidate + keep * h
        rows.append(h)
    return tuple(rows)


def gru_interpolated(x, h, wi, wh, bi, bh):
    rows = []
    for t in range(x.shape[0]):
        inputs = (wi * x[t]).sum(2) + bi
        hidden = (wh * h).sum(2) + bh
        reset = 1 / (1 + (-(inputs[0] + hidden[0])).exp())
        keep = 1 / (1 + (-(inputs[1] + hidden[1])).exp())
        candidate = 2 / (1 + (-2 * (inputs[2] + reset * hidden[2])).exp()) - 1
        h = candidate + keep * (h - candidate)
        rows.append(h)
    return tuple(rows)


def sigmoid(x):
    return 1 / (1 + (-x).exp())


def tanh(x):
    return 2 * sigmoid(2 * x) - 1


def softplus(x):
    return (1 + x.exp()).log()


def rms(x, weight):
    return weight * (x / ((x * x).mean() + 1e-5).sqrt())


def lstm(x, h, cell, weights, reordered=False):
    gates = (weights.wi * x).sum(2) + weights.bi + (weights.wh * h).sum(2) + weights.bh
    incoming = sigmoid(gates[0])
    forget = sigmoid(gates[1])
    proposal = tanh(gates[2])
    output = sigmoid(gates[3])
    if reordered:
        next_cell = proposal * incoming + cell * forget
    else:
        next_cell = forget * cell + incoming * proposal
    next_h = output * tanh(next_cell)
    return next_h, next_h, next_cell


def mamba(x, h, previous, weights, reordered=False):
    row = rms(x, weights.norm)
    projected = weights.input @ row
    width = h.shape[0]
    u, gate = projected[:width], projected[width:]
    filtered = F.silu(previous * weights.conv[0] + u * weights.conv[1] + weights.conv_bias)
    params = weights.select @ filtered
    n = h.shape[1]
    dt = softplus(weights.dt * params[0] + weights.dt_bias)
    B, C = params[1:1 + n], params[1 + n:]
    dt = dt.unflatten(0, (width, 1))
    ucol = filtered.unflatten(0, (width, 1))
    decay = (-dt * weights.a_log.exp()).exp()
    if reordered:
        next_h = (ucol * dt) * B + h * decay
    else:
        next_h = decay * h + (dt * B) * ucol
    readout = (next_h * C).sum(1) + weights.skip * filtered
    return x + weights.out @ (readout * F.silu(gate)), next_h, u


def gated_delta(x, h, previous, weights, reordered=False):
    row = rms(x, weights.norm)
    projected = weights.qkv @ row
    filtered = F.silu(previous * weights.conv[0] + projected * weights.conv[1])
    kdim = h.shape[0]
    q, k, v = filtered[:kdim], filtered[kdim:2 * kdim], filtered[2 * kdim:]
    q = q / ((q * q).sum() + 1e-6).sqrt() / kdim**0.5
    k = (k / ((k * k).sum() + 1e-6).sqrt()).unflatten(0, (kdim, 1))
    decay = (-weights.a_log.exp() * softplus(weights.a @ row + weights.dt_bias)).exp()
    beta = sigmoid(weights.b @ row)
    if reordered:
        predicted = decay * (h * k).sum(0)
        next_h = (beta * k) * (v - predicted) + h * decay
    else:
        decayed = decay * h
        next_h = decayed + k * (beta * (v - (k * decayed).sum(0)))
    readout = (q.unflatten(0, (kdim, 1)) * next_h).sum(0)
    gated = rms(readout, weights.head_norm) * F.silu(weights.gate @ row)
    return x + weights.out @ gated, next_h, projected


class Weights(lm.nn.Module):
    def __init__(self, arrays):
        for name, value in arrays.items():
            setattr(self, name, lm.tensor(value))


# Sample weights and states, drawn from `rng`, for the tests and the experiment.
def parameters(name, rng):
    if name in ("gru", "lstm"):
        g = 3 if name == "gru" else 4
        shapes = dict(wi=(g, 3, 2), wh=(g, 3, 3), bi=(g, 3), bh=(g, 3))
    elif name == "mamba":
        shapes = dict(norm=(3,), input=(12, 3), conv=(2, 6), conv_bias=(6,),
                      select=(5, 6), dt=(6,), dt_bias=(6,), a_log=(6, 2),
                      skip=(6,), out=(3, 6))
    else:
        shapes = dict(norm=(3,), qkv=(7, 3), conv=(2, 7), a=(3,), dt_bias=(),
                      a_log=(), b=(3,), gate=(3, 3), head_norm=(3,), out=(3, 3))
    return {key: rng.normal(scale=.5, size=shape) for key, shape in shapes.items()}


def states(name, rng):
    shapes = {"lstm": ((3,), (3,)), "mamba": ((6, 2), (6,)), "gated_delta": ((2, 3), (7,))}
    return tuple(rng.normal(size=shape) for shape in shapes[name])


def token_functions(name):
    """One-token reference, a reordered rewrite, and a wrong one that keeps the old cache."""
    step = globals()[name]
    def reference(x, h, cache, weights):
        return step(x, h, cache, weights)
    def reordered(x, h, cache, weights):
        return step(x, h, cache, weights, reordered=True)
    def stale(x, h, cache, weights):
        y, h_new, _ = step(x, h, cache, weights, reordered=True)
        return y, h_new, cache
    return reference, reordered, stale
