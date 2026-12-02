# Design

## The governing principle

Code says what each element of the output equals. It never says how the element is computed or in what order. Reduction order, memory layout, fusion, dtype and parallelism all belong to the compiler. So the proof obligation is always the same: *same function*.

## Surface: PyTorch, minus the hardware

- `nn.Module`, `nn.Linear`, `F.*`, `optim.Adam(model.parameters())`, `zero_grad` / `backward` / `step`. People already know it.
- Modules define `__call__` directly. PyTorch's `forward` / `__call__` split exists for hooks, which `lemma` drops, and `__call__` keeps static types intact.
- **Left out on purpose:** devices and `.to()`, dtype promotion, strides and contiguity, views and in-place aliasing, `requires_grad`, hooks, data-dependent shapes (use masks), unbounded loops, anything distributed.
- **Dtypes are optional.** Leaving it out means "the compiler picks". An explicit dtype constrains storage at the boundary, not the math.
- `@lm.compile` marks the unit that gets compiled and verified. Data loading, the training loop and checkpointing stay in ordinary, unverified Python.
- **Mutation is desugared.** Torch-style `opt.step()` is rewritten into a pure function where `model` and `opt` are implicit inputs and outputs. This stays mechanical because tensors are immutable values with no views. Weight tying is the one case that needs care.

Static types are optional; see [typing.md](typing.md).

## Core calculus: what gets formalized

Nobody writes the core by hand. `@lm.compile` lowers the surface into it. The Bend proofs are about the core, so it has to be small enough to formalize on one page. In the core a tensor is a function from indices to scalars, and there are only a handful of constructs:

| core construct | what lowers to it |
|---|---|
| scalar ops: arithmetic, exp, log, comparisons, select | `x + y`, `x.exp()`, `F.relu(x)`, ... applied elementwise |
| tensor from an index function: "element `(i, j)` equals ..." | elementwise ops, `einsum`, `rearrange`, `x.flatten(1)` |
| in-bounds indexing | `Index[N]` values, so every lookup is total |
| reduction over a commutative monoid (sum, prod, max, min) | `x.sum(dim)`, `x.max(dim)`, `x.mean(dim)`, the sum inside `einsum` |
| bounded sequential fold | `for t in range(n):` inside `@lm.compile` (RNNs, multi-step loops) |
| grad, by transformation rules (conventions pinned, e.g. relu'(0) = 0) | `loss.backward()` |
| counter-based PRNG, pure per element | `lm.rand(...)`, dropout |

Reductions have no order by construction. That is what makes a parallel reduction a legal compilation of `x.sum(dim)`.

Layers and optimizers are built from tensor operations. For example, the linear layer uses a contraction and a bias:

```python
class Linear[I, O](nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.weight: Tensor[O, I] = (lm.rand(o, i) * 2 - 1) / i ** 0.5
        self.bias: Tensor[O] = lm.zeros(o)

    def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]:
        return einsum[*Bs, O](x, self.weight) + self.bias
```

Softmax and log-softmax subtract the maximum along the reduction axis before exponentiation. Log-softmax uses the centered logits directly, so a low-probability class can have a finite log probability even when its float32 probability underflows. The row shift stays in the forward graph and is held fixed for differentiation, because any common shift leaves the result unchanged. [Loss implementation](../lemma/nn/functional.py)
