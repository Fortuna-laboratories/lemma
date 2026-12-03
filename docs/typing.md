# Typed Lemma

The MLP example from the [README](../README.md#what-the-lemma-code-looks-like), written with static types. Types are optional; the [rules](#types-optional-and-real) are below the examples.

## Strongly typed

```python
import lemma as lm
from lemma import nn, optim, Tensor, Index, Scalar, Mul, rearrange
import lemma.nn.functional as F

# In, Hid, Out are axis names, declared right here. They name axes, not sizes.
class LinearNet[In, Hid, Out](nn.Module):
    def __init__(self, i: int, h: int, o: int):
        super().__init__()
        self.l1: nn.Linear[In, Hid] = nn.Linear(i, h)    # ties the size i to the name In
        self.l2: nn.Linear[Hid, Out] = nn.Linear(h, o)

    # B exists only in this method: any batch axis is accepted and passed through.
    def __call__[B](self, x: Tensor[B, In]) -> Tensor[B, Out]:
        x = F.relu(self.l1(x))
        return self.l2(x)

# Mul[C, H, W]: the single axis you get by flattening C, H and W.
# Index[Cls, B]: integers in [0, Cls) with shape [B], i.e. class labels.
# So the signature says: the model eats flattened images, and labels index its output.
@lm.compile(model="openai/gpt-5.4", effort="high")
def step[B, C, H, W, Hid, Cls](
    model: LinearNet[Mul[C, H, W], Hid, Cls], opt: optim.Adam,
    x: Tensor[B, C, H, W], y: Index[Cls, B],
) -> Scalar:
    opt.zero_grad()
    flat = rearrange[B, Mul[C, H, W]](x)   # einops with types: you name the output axes
    loss = F.cross_entropy(model(flat), y)
    loss.backward()
    opt.step()
    return loss

# Real sizes enter here. The type checker can't see them;
# the compiler is what checks 784 == 1 * 28 * 28.
model = LinearNet(784, 128, 10)
opt = optim.Adam(model.parameters(), lr=0.001)

x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])
for i in range(10):
    print(i, step(model, opt, x, y).item())
```

## Mixed

```python
from typing import Any
import lemma as lm
from lemma import nn, optim, Tensor, Index, Scalar
import lemma.nn.functional as F

class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    # Any = "one axis, don't care which". This pins only: 4 axes in, 2 out, same batch.
    def __call__[B](self, x: Tensor[B, Any, Any, Any]) -> Tensor[B, Any]:
        x = F.relu(self.l1(x.flatten(1)))
        return self.l2(x)

model = LinearNet()
opt = optim.Adam(model.parameters(), lr=0.001)

@lm.compile(model="openai/gpt-5.4", effort="high")
def step[B](x: Tensor[B, Any, Any, Any], y: Index[Any, B]) -> Scalar:   # labels share x's batch axis
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])
for i in range(10):
    print(i, step(x, y).item())
```

## Types: optional, and real

Types are never required. The compiler infers every shape anyway, because the proofs need them. Annotations are therefore checked assertions, and untyped, typed and mixed code all work together.

When you do write them, they are ordinary Python types that a static checker (ty, pyright, mypy) can read:

- **Axes are inline type parameters** (PEP 695): `def f[B, T, D](x: Tensor[B, T, D])`. There are no global axis declarations and no shape strings. Inside the body, axes are distinct opaque types, so a mismatched add or a wrong return shape is a type error.
- **Using the same axis twice is allowed.** A square weight is `Linear[I, O]` with `I` and `O` bound to the same axis; self-attention is `attention` called with `T == S`.
- **Variadic batch dims** use `*Bs`: `def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]`. This replaces einops' `...`.
- **Einops with types.** Typed tensors already carry their axes, so you only state the output. Untyped tensors use the ordinary einops string, which spells out every axis:

  | untyped (einops string) | typed |
  |---|---|
  | `einsum('b t d, b s d -> b t s', q, k)` | `einsum[B, T, S](q, k)` |
  | `rearrange(x, 'b t d -> b d t')` | `rearrange[B, D, T](x)` |
  | `rearrange(x, 'b h w c -> b (h w) c')` | `rearrange[B, Mul[H, W], C](x)` |
  | `reduce(x, 'b t d -> b d', 'mean')` | `x.mean(T)` |

  The typed form needs annotated inputs. In mixed code, annotate the function signature and the typed form works inside it.

- **Where vanished axes go.** Every way an axis can disappear has exactly one meaning:
  - `einsum` sums over an axis only if it appears in **at least two inputs** (a real contraction, as in matmul or attention). `einsum[B, T](q, k)` above is an error, because `S` only appears in `k`, and the compiler asks you to reduce it explicitly.
  - Reducing an axis that only one tensor has is always written out, with its op: `x.sum(T)`, `x.max(T)`, `x.mean(T)`.
  - `rearrange` never loses an axis; it only reorders or merges them with `Mul[...]`.
  - An axis repeated within one input (`'i i -> i'`, a diagonal) is rejected; use an explicit `.diagonal(...)`.

  One mistake goes uncaught: leaving a *shared* axis out of the output (dropping `B` from attention sums over the batch). The einops string has the same weakness.

- **Helper types:** `Mul[H, W]` (a merged axis), `Index[Cls, B]` (shape `[B]`, values in `[0, Cls)`), `Scalar` (no axes), `Any` (one axis, don't care which).

A type checker sees *which* axes a tensor has, but Python's type system has no arithmetic on sizes. Sizes (`784 == 1 * 28 * 28`), concatenation and merged-axis arithmetic are checked by the `lemma` compiler before anything runs.

Known gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead).
