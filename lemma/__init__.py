"""lemma: a tiny PyTorch-style ML library whose programs are the spec."""
from . import core, grad, nn, optim            # noqa: F401
from .compiler import compile                  # noqa: F401
from .prover_overlay import propose_proof      # noqa: F401
from .tensor import Tensor, manual_seed, ones, rand, tensor, zeros   # noqa: F401
from .types import Index, Mul, Scalar, ShapeError, einsum, rearrange  # noqa: F401
