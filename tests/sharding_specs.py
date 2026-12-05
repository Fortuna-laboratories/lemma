"""The Lemma functions that are the ground truth of test_sharding.py: each sharded JAX program
in sharding_cases.py names one of these, and is proved equal to it (or refused).

A function's parameters are the JAX program's arguments, in the same order.
"""
import lemma.nn.functional as F


def elementwise(x, y):
    return x * y + x


def exp_log(x):
    return (x.exp() + 1.0).log()


def matmul(x, w):
    return x @ w


def layer(x, w):
    return (x @ w).relu()


def mlp(x, w, w2):
    return (x @ w).relu() @ w2


def column_sums(x, w):
    return (x @ w).relu().sum(0)


def softmax(x, w):
    return F.softmax(x @ w)


def silu(x, w):
    return F.silu(x @ w)


def cross_entropy(x, w, y):
    return F.cross_entropy(x @ w, y)


def embedding(table, ids):
    return F.embedding(table, ids)


def sum_loss(x, w):
    h = (x @ w).relu()
    return (h * h).sum()


def mean_loss(x, w):
    h = (x @ w).relu()
    return (h * h).sum(1).mean()


def feature_mean(x):
    return x.mean(1)


def variance(x):
    c = x - x.mean(1, keepdim=True)
    return (c * c).mean(1)


def attention(q, kt, v):
    """One head of attention, the keys given transposed (dim, tokens)."""
    return F.softmax(q @ kt) @ v


def scan_layer(x, w, state):
    """A layer applied along the rows, carrying a state: Lemma keeps the loop (induction)."""
    outputs = []
    for row in x:
        state = 0.5 * state + (row @ w).relu()
        outputs.append(state)
    return tuple(outputs)


LOOPS = {"scan_layer"}          # traced keeping their loops

SPECS = {name: fn for name, fn in dict(globals()).items() if callable(fn) and getattr(fn, "__module__", None) == __name__}
