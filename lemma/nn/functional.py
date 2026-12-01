"""Functions.  All of them are plain lemma code over the tensor operations."""

from ..tensor import Tensor
from ..types import Index, Scalar


def relu(x: Tensor) -> Tensor:
    return x.relu()


def softmax[*Bs, N](x: Tensor[*Bs, N], dim: int = -1) -> Tensor[*Bs, N]:
    e = x.exp()                              # no max subtraction: stability is the compiler's job
    return e / e.sum(dim, keepdim=True)


def log_softmax[*Bs, N](x: Tensor[*Bs, N], dim: int = -1) -> Tensor[*Bs, N]:
    return softmax(x, dim).log()


def cross_entropy(logits: Tensor, target: Tensor) -> Tensor:
    """Mean over the batch of -log softmax(logits)[target]."""
    return -log_softmax(logits).pick(target).mean()
