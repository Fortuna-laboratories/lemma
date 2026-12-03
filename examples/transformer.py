"""One causal transformer layer. Input shape is (batch, sequence, channels)."""
from lemma import nn
import lemma.nn.functional as F


def rms_norm(x):
    return x / ((x * x).mean(-1, keepdim=True) + 1e-5).sqrt()


class TransformerLayer(nn.Module):
    def __init__(self, features, head, hidden):
        self.q = nn.Linear(features, head, bias=False)
        self.k = nn.Linear(features, head, bias=False)
        self.v = nn.Linear(features, head, bias=False)
        self.out = nn.Linear(head, features, bias=False)
        self.up = nn.Linear(features, hidden, bias=False)
        self.down = nn.Linear(hidden, features, bias=False)

    def project_qkv(self, x):
        z = rms_norm(x)
        return self.q(z), self.k(z), self.v(z)

    def finish_layer(self, x, attention):
        x = x + self.out(attention)
        return x + self.down(self.up(rms_norm(x)).relu())

    def __call__(self, x):
        return prefill(x, self)[0]


def prefill(x, layer):
    """Project the full sequence together and attend to each visible prefix."""
    queries, keys, values = layer.project_qkv(x)
    positions = range(x.shape[1])
    keys = tuple(keys[:, t] for t in positions)
    values = tuple(values[:, t] for t in positions)
    outputs = []
    for t in positions:
        attention = F.causal_attention_row(queries[:, t], keys[:t + 1], values[:t + 1])
        outputs.append(layer.finish_layer(x[:, t], attention))
    return outputs, keys, values


def decode(token, keys, values, layer):
    """Process one arriving token. Return its output and the new cache entries."""
    q, k, v = layer.project_qkv(token)
    attention = F.causal_attention_row(q, (*keys, k), (*values, v))
    return layer.finish_layer(token, attention), k, v


def decode_at(token, keys, values, position, layer):
    """Process one arriving token against a cache of fixed capacity, whose rows before
    `position` hold the tokens before it. Its key and value go into the row at `position`,
    and it attends to the rows up to and including that one. Return its output and the cache."""
    q, k, v = layer.project_qkv(token)
    keys, values = F.put_row(keys, position, k), F.put_row(values, position, v)
    attention = F.attention_upto(q, keys, values, position)
    return layer.finish_layer(token, attention), keys, values


def replay(x, layer):
    """Uncached inference: run the whole layer on every growing prefix."""
    outputs = []
    for end in range(1, x.shape[1] + 1):
        outputs.append(layer(x[:, :end])[-1])
    return tuple(outputs)


def parallel(x, layer):
    """Expose every output, key and value to the verifier."""
    outputs, keys, values = prefill(x, layer)
    return (*outputs, *keys, *values)


def cached(x, layer):
    outputs, keys, values = [], [], []
    for t in range(x.shape[1]):
        output, k, v = decode(x[:, t], keys, values, layer)
        outputs.append(output)
        keys.append(k)
        values.append(v)
    return (*outputs, *keys, *values)
