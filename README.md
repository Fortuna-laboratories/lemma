# lemma

**A tiny PyTorch-style ML library whose programs are the spec. An LLM writes the fast GPU code; a proof checks that it computes the same thing.**

> Status: first slice. The three examples below run, and their training step has an LLM-written CUDA version that Bend proves equal to the spec. See [What runs today](#what-runs-today) for what that does and does not cover.

## The idea

LLMs are good at writing fast CUDA, but you can't trust what they write. Proofs fix that:

1. You write a model in `lemma`. It reads like PyTorch, but has no devices, no dtypes unless you want them, and nothing distributed. It is as close to pseudocode as we can make it, and it runs (slowly) as a reference interpreter.
2. An LLM compiles the `@lm.compile` parts into the fastest CUDA it can find for your machine.
3. [Bend2](https://github.com/HigherOrderCO/Bend2) checks a proof that the CUDA computes the same function as your code. If the proof fails, the kernel is thrown away and we fall back to a slower one.

That turns a stochastic compiler (the LLM) into an exact one. The LLM can be as unreliable as it likes, because a wrong kernel never passes the check. Its only job is speed.

The literature calls this *translation validation*. Projects like Volta, LARK and ProofWright already verify single kernels against PyTorch references. `lemma` differs in two ways:

- **The root of trust is small.** You trust a tiny library you can read in an afternoon, not PyTorch re-modelled by hand inside a prover.
- **It is a library, not a kernel checker.** You write a whole model and get a verified fast version of it.

## What it looks like

The classic tinygrad README example (an MLP on fake MNIST), written three ways. Comments only mark places that would surprise a PyTorch user.

### No types

```python
import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def __call__(self, x):                # __call__, not forward: there are no hooks
        x = F.relu(self.l1(x.flatten(1)))
        return self.l2(x)

model = LinearNet()                      # no .to(device): there are no devices
opt = optim.Adam(model.parameters(), lr=0.001)

# The unit that gets compiled to GPU code and proven equal to what's written here.
# No Python branching on tensor values inside it (`if loss > 1:`).
@lm.compile
def step(x, y):
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

# Out here is ordinary Python: it runs as usual and is not part of any proof.
x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])   # no dtype: the compiler picks
for i in range(10):
    print(i, step(x, y).item())
```

### Strongly typed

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
@lm.compile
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

### Mixed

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

@lm.compile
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

## What runs today

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python numpy pytest "cupy-cuda13x[ctk]"
PYTHONPATH=. .venv/bin/python examples/untyped.py     # also typed.py, mixed.py
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

`cupy` is optional (it compiles the kernels through NVRTC); without it, or with `LEMMA_DEVICE=cpu`, everything runs on the reference interpreter. Proof checking needs [`bend`](https://github.com/bendlang/bend); without it no candidate is ever accepted.

The pipeline, for a function marked `@lm.compile`:

1. **Trace.** The first call runs the function as written and records it as a program in the core calculus: one equation per tensor, "element `[i, j]` equals ...". `opt.step()` is desugared on the way: every tensor read but not created becomes an input, every handle re-assigned becomes an output. Gradients come from one transformation rule on that calculus ([grad.py](lemma/grad.py)); no operation has a hand-written backward.
2. **Lower, naively.** [cuda.py](lemma/cuda.py) prints one `__global__` kernel per tensor. This is deliberately dumb: it is what the spec means as CUDA, and the thing a faster version has to beat.
3. **An LLM writes faster CUDA** (`candidate.cu`) and a Bend proof (`PROOF.bend`).
4. **Lift.** A small strict front-end reads that CUDA back into the same calculus. It accepts a narrow subset (one guarded store per thread, accumulator loops, loads proven in bounds by interval arithmetic) and rejects everything else.
5. **Prove.** [prove.py](lemma/prove.py) states, in Bend, that the two programs compute the same tensors, pointwise, over an abstract commutative ring. Bend checks the LLM's proof. A kernel that is the spec's equation verbatim needs no proof, and plain fusion closes by computation (`{==}`).
6. **Run** the CUDA that was proven, or fall back to the spec.

Everything about one function lives next to its source, in `.lemma/<function>-<hash of the spec>/`. For the training step of the examples ([examples/.lemma/](examples/.lemma)):

| | kernels | scalar ops per step | time per step |
|---|---|---|---|
| spec, reference interpreter | 98 | 7.25M | 7.6 ms |
| spec, naive kernels on an RTX 5090 | 98 | 7.25M | 0.79 ms |
| proven candidate, reference interpreter | 27 | 5.72M | 4.5 ms |
| proven candidate, RTX 5090 | 27 | 5.72M | 0.54 ms |

The model is tiny (batch 4) and every step copies all buffers to the GPU and back, so the GPU rows mostly measure launch and transfer overhead; the op count is the more honest measure of what the candidate saved.

The candidate was written by Claude. 11 of its 19 laws close by computation; the other 8 are written proofs from the axioms in [prove.py](lemma/prove.py) (ring laws, plus positivity, log and 1/x facts for the softmax), including the closed form of the softmax cross-entropy gradient and a regrouped Adam update. Their helper lemmas live in that proof file; the shared lemma library ([Lemmas.bend](lemma/bend/Lemmas.bend)) is still empty.

What this does **not** establish yet:

- **The trusted base is larger than a page.** It is the interpreter and normalizer ([core.py](lemma/core.py)), the autodiff rule, the tracer, the CUDA front-end, the law generator and its axioms. A review pass found and fixed several real holes in the front-end (it read `--s`, `010` and some comments differently from a C compiler); there are surely more.
- **Bend's proven kernel does not check these proofs.** `bend --verdict` reports them out of scope (template arguments that capture run-time values), so they rest on Bend's main checker.
- **Constants are compared as float32**, and a proof holds where the spec is defined: `1/x` is read as total.
- **No machine model.** The front-end only accepts kernels where each thread computes one element with no shared state, so there is nothing to model yet. Shared memory, tiling across threads and warp tricks are outside the subset.
- **Sizes are opaque in proofs**, so a loop cannot be split, tiled or unrolled yet.
- Missing from the surface: `max`/`min` reductions, bounded folds, `rand` inside a compiled function, dtypes.

## Design

### The governing principle

Code says what each element of the output equals, never how or in what order it is computed. Reduction order, memory layout, fusion, dtype and parallelism all belong to the compiler. So the proof obligation is always the same: *same function*.

### Surface: PyTorch, minus the hardware

- `nn.Module`, `nn.Linear`, `F.*`, `optim.Adam(model.parameters())`, `zero_grad` / `backward` / `step`. People already know it.
- Modules define `__call__` directly. PyTorch's `forward` / `__call__` split exists for hooks, which `lemma` drops, and `__call__` keeps static types intact.
- **Left out on purpose:** devices and `.to()`, dtype promotion, strides and contiguity, views and in-place aliasing, `requires_grad`, hooks, data-dependent shapes (use masks), unbounded loops, anything distributed.
- **Dtypes are optional.** Unspecified means "the compiler picks" (f32, bf16, mixed...). An explicit dtype constrains storage at the boundary, not the math.
- `@lm.compile` marks the unit that gets compiled and verified. Data loading, the training loop and checkpointing stay in ordinary, unverified Python.
- **Mutation is desugared.** Torch-style `opt.step()` is rewritten into a pure function where `model` and `opt` are implicit inputs and outputs. This stays mechanical because tensors themselves are immutable values with no views. Weight tying is the one case that needs care.

### Types: optional, and real

Types are never required. The compiler infers every shape anyway, because the proofs need them, so annotations are checked assertions and untyped, typed and mixed code all work together.

When you do write them, they are ordinary Python types that a static checker (ty, pyright, mypy) can read:

- **Axes are inline type parameters** (PEP 695): `def f[B, T, D](x: Tensor[B, T, D])`. No global axis declarations, no shape strings. Inside the body, axes are distinct opaque types, so a mismatched add or a wrong return shape is a type error.
- **Same axis twice is free.** A square weight is `Linear[I, O]` with `I` and `O` bound to the same axis; self-attention is `attention` called with `T == S`.
- **Variadic batch dims** use `*Bs`: `def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]`. This replaces einops' `...`.
- **Einops with types.** Typed tensors already carry their axes, so you only state the output. Untyped tensors use the ordinary einops string, which spells out every axis:

  | untyped (einops string) | typed |
  |---|---|
  | `einsum('b t d, b s d -> b t s', q, k)` | `einsum[B, T, S](q, k)` |
  | `rearrange(x, 'b t d -> b d t')` | `rearrange[B, D, T](x)` |
  | `rearrange(x, 'b h w c -> b (h w) c')` | `rearrange[B, Mul[H, W], C](x)` |
  | `reduce(x, 'b t d -> b d', 'mean')` | `x.mean(T)` |

  The typed form needs annotated inputs. In mixed code, annotate the function signature and the typed form works inside it.

- **Where vanished axes go.** Every axis disappearance has exactly one meaning:
  - `einsum` sums over an axis only if it appears in **at least two inputs** (a real contraction, as in matmul or attention). `einsum[B, T](q, k)` above is an error, because `S` only appears in `k`, and the compiler asks you to reduce it explicitly.
  - Reducing an axis that only one tensor has is always written out, with its op: `x.sum(T)`, `x.max(T)`, `x.mean(T)`.
  - `rearrange` never loses an axis; it only reorders or merges them with `Mul[...]`.
  - An axis repeated within one input (`'i i -> i'`, a diagonal) is rejected; use an explicit `.diagonal(...)`.

  One mistake stays uncaught: leaving a *shared* axis out of the output (dropping `B` from attention sums over the batch). The einops string has the same weakness.

- Helper types: `Mul[H, W]` (a merged axis), `Index[Cls, B]` (shape `[B]`, values in `[0, Cls)`), `Scalar` (no axes), `Any` (one axis, don't care which).

What a type checker can and can't catch: it sees *which* axes a tensor has, but Python's type system has no arithmetic on sizes. Sizes, `784 == 1 * 28 * 28`, concat and merged-axis arithmetic are checked by the `lemma` compiler before anything runs.

### Core calculus: what gets formalized

Nobody writes the core. `@lm.compile` lowers the surface into it, and it is what the Bend2 proofs are about, so it has to be small enough to formalize on one page. In the core a tensor is a function from indices to scalars, and there are only a handful of constructs:

| core construct | what lowers to it |
|---|---|
| scalar ops: arithmetic, exp, log, comparisons, select | `x + y`, `x.exp()`, `F.relu(x)`, ... applied elementwise |
| tensor from an index function: "element `(i, j)` equals ..." | elementwise ops, `einsum`, `rearrange`, `x.flatten(1)` |
| in-bounds indexing | `Index[N]` values, so every lookup is total |
| reduction over a commutative monoid (sum, prod, max, min) | `x.sum(dim)`, `x.max(dim)`, `x.mean(dim)`, the sum inside `einsum` |
| bounded sequential fold | `for t in range(n):` inside `@lm.compile` (RNNs, multi-step loops) |
| grad, by transformation rules (conventions pinned, e.g. relu'(0) = 0) | `loss.backward()` |
| counter-based PRNG, pure per element | `lm.rand(...)`, dropout |

Reductions have no order by construction, which is exactly what makes a parallel reduction a legal compilation of `x.sum(dim)`.

Everything else (`nn`, `F`, `optim`) is a prelude written in `lemma` itself, in the same style as user code. That prelude is the spec people read:

```python
class Linear[I, O](nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.weight: Tensor[O, I] = (lm.rand(o, i) * 2 - 1) / i ** 0.5
        self.bias: Tensor[O] = lm.zeros(o)

    def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]:
        return einsum[*Bs, O](x, self.weight) + self.bias

def softmax[*Bs, N](x: Tensor[*Bs, N], dim: int = -1) -> Tensor[*Bs, N]:
    e = x.exp()                              # no max subtraction, see below
    return e / e.sum(dim, keepdim=True)
```

The softmax is the naive textbook one. Over the reals it equals the numerically stable version, so stability tricks are the compiler's job and never appear in the spec.

### What a proof guarantees

- **Equality over the reals** (v1). Fast GPU code reorders sums and float addition isn't associative, so bitwise equality is off the table. The theorem says nothing about rounding, overflow or NaN. Error bounds are a possible later contract.
- **Per kernel, then by composition.** Each optimized op is proven equal to its spec once; a network built from those ops is correct by composition.
- **Up to the machine model.** The proof is about the CUDA under a formal model of threads, blocks, shared memory and barriers. nvcc, the driver and the hardware stay trusted.
- **Partial.** If the LLM can't find a proof, you get the slow verified version, never a wrong fast one.

## Open problems

- A formal semantics of the CUDA subset in Bend2. This is the real trusted base and most of the engineering.
- Proof ergonomics: Bend2 has no tactics, so proof terms are long and written by the LLM. Bend2's checker speed may make up for it in an agent loop; finding out is part of the point.
- Verified autodiff: proving an optimized backward pass equals the gradient of the spec.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## A good first experiment

A parallel tree reduction or tiled matmul, proven equal to the naive fold over an abstract commutative semiring. It makes the associativity/commutativity assumption explicit, which is exactly the one floats violate.
