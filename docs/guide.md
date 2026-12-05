# Writing Lemma code

Lemma looks like PyTorch, so you already know most of it. This page is the short tour, and it also lists the places where Lemma is different on purpose. Every code block runs as written (`tests/test_guide.py` runs them all).

**Contents:** [The one idea](#the-one-idea) · [Set up](#set-up) · [Tensors](#tensors) · [Gradients](#gradients) · [Modules](#modules) · [Optimizers](#optimizers) · [`@lm.compile`](#lmcompile) · [Loops](#loops) · [Axis types](#axis-types) · [Examples](#where-to-go-next) · [Cheat sheet](#cheat-sheet)

## The one idea

A Lemma tensor is **a function from indices to numbers**. It is not a block of memory with strides and a device.

```
x = lm.tensor([[1, 2, 3],          y = x * x           z = y.sum(1)
               [4, 5, 6]])
                                   y[i, j] = x[i, j] * x[i, j]
x[i, j] = "the number               z[i]    = sum over j of y[i, j]
at row i, column j"
```

Your code only says **what each element equals**. It never says how the elements are computed, in which order, or on which device. Those choices belong to the compiler, and that is what lets an LLM write a fast GPU kernel for your code and lets Bend prove that the kernel computes the same function ([the pipeline](../README.md#the-idea-llms-as-stochastic-compilers)).

You can look at the equations Lemma keeps:

```python
import lemma as lm

@lm.compile(model="ai-lab/model", effort="high")
def energy(x):
    return (x * x).sum(1)

print(energy(lm.tensor([[1., 2., 3.], [4., 5., 6.]])))   # tensor([14. 77.])
print(energy.spec.text())
```

```
input x: real[2,3]
def t0[v0:2, v1:3] = x[v0, v1] * x[v0, v1]
def ret[v0:2] = sum[v1:3](t0[v0, v1])
output ret
```

That text is the **spec**: one equation per tensor, `def name[indices] = expression`. Nothing else is trusted to say what your program means.

Three consequences shape everything below:

- **Tensors are immutable values.** There are no views, no in-place ops, no aliasing.
- **Reductions have no order.** `sum` means "add these up", not "add them left to right".
- **Shapes are always known.** Lemma specializes on the shapes it sees (and on Python numbers you pass), so there are no data-dependent shapes.

## Set up

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python numpy pytest
PYTHONPATH=. .venv/bin/python examples/untyped.py
```

This needs no GPU. Without CUDA (or with `LEMMA_DEVICE=cpu`) every compiled function runs on Lemma's reference interpreter, which is slow but exact. Three environment variables are worth knowing:

| Variable | Effect |
|---|---|
| `LEMMA_DEVICE=cpu` | never use the GPU |
| `LEMMA_LLM=0` | never ask the LLM for CUDA; use cached candidates or the reference interpreter |
| `LEMMA_QUIET=1` | don't print the one-line `lemma: step: verified (...)` status |

The full install (CUDA, Bend, the LLM) is in the [README](../README.md) and [docs/README.md](README.md#running). Lemma is FP32 only.

## Tensors

### Make them

```python
import lemma as lm

a = lm.tensor([[1., 2., 3.], [4., 5., 6.]])   # floats make a real tensor
labels = lm.tensor([2, 0])                      # integers make an *index* tensor
z, o = lm.zeros(2, 3), lm.ones(2, 3)
lm.manual_seed(0)
r = lm.rand(2, 3)                               # uniform in [0, 1)

print(a.shape, a.ndim, labels.kind)             # (2, 3) 2 index
print(a.numpy().dtype)                          # float32
```

`lm.rand` is counter-based: element `i` is a pure function of a seed and `i`, so it never needs hidden random state. Index tensors hold natural numbers. They are class labels and positions, and they are how you look things up (see [Looking things up](#looking-things-up)). You can't do arithmetic on them.

### Arithmetic

```python
import lemma as lm
a = lm.tensor([[1., 2., 3.], [4., 5., 6.]])

b = (a + 1) * 2 - a / 4          # + - * / with numbers and tensors
c = a * lm.tensor([1., 0., 1.])  # broadcasting: right-aligned, size-1 axes stretch
d = a.exp().log().sqrt()         # also .relu()
e = -a
f = a @ lm.tensor([1., 0., 1.])  # vectors and matrices
print(f)                         # tensor([ 4. 10.])
```

No `**` and no comparisons (`>`, `==`): Lemma has no booleans on tensors yet. Use `x * x`, `.relu()`, or masks built from arithmetic.

### Reductions

```python
import lemma as lm
a = lm.tensor([[1., 2., 3.], [4., 5., 6.]])

print(a.sum())                       # tensor(21.)
print(a.sum(0), a.sum(1))            # tensor([5. 7. 9.]) tensor([ 6. 15.])
print(a.mean(1, keepdim=True).shape) # (2, 1)
```

`sum` and `mean` take one axis (or all of them) and `keepdim=True`. Softmax and log-softmax carry their own max-shift inside ([`nn.functional`](../lemma/nn/functional.py)).

### Indexing and reshaping

```python
import lemma as lm
from lemma import rearrange, einsum
a = lm.tensor([[1., 2., 3.], [4., 5., 6.]])

print(a[0])                 # row 0, shape (3,)
print(a[:, 1:])             # shape (2, 2): integers and step-1 slices only
print(a.select(1, 2))       # column 2
print(a.narrow(1, 0, 2))    # 2 columns starting at 0
print(a.flatten())          # shape (6,)
print(a.unflatten(1, (3, 1)).shape)  # (2, 3, 1)

print(rearrange(a, 'r c -> c r'))              # transpose
print(rearrange(a, 'r c -> (r c)'))            # flatten
print(einsum('i j, k j -> i k', a, a))          # a @ a.T: j is in two inputs, so it is summed
```

`rearrange` and `einsum` use einops-style strings. Every axis is named on the left of `->`, and `rearrange` never drops one. An `einsum` axis that disappears from the output is summed only if it appears in **two or more** inputs; for anything else, say what you mean with `.sum(...)`.

### Looking things up

An index tensor says *which* element to read. Two helpers use it:

```python
import lemma as lm
import lemma.nn.functional as F

table = lm.tensor([[10., 11.], [20., 21.], [30., 31.]])    # 3 rows
ids = lm.tensor([2, 0, 2])

print(F.embedding(table, ids))      # rows 2, 0, 2:  [[30,31],[10,11],[30,31]]

logits = lm.tensor([[0., 1., 2.], [2., 1., 0.]])
print(logits.pick(lm.tensor([2, 0])))   # logits[b, labels[b]] -> tensor([2., 2.])
```

Every lookup is checked to be in bounds, so there are no wild reads. An out-of-range index raises instead of reading garbage.

### Reading values out

`.numpy()`, `.item()`, `print(tensor)` and `bool(tensor)` give you Python values. They work in ordinary code, but not inside a compiled function (see [below](#what-you-can-write-inside-a-compiled-function)).

## Gradients

```python
import lemma as lm
from lemma import nn

lm.manual_seed(0)
layer = nn.Linear(3, 2)
x = lm.tensor([[1., 2., 3.]])

loss = (layer(x) * layer(x)).sum()
loss.backward()                       # loss must be a real scalar
print(layer.weight.grad.shape)        # (2, 3)
print(layer.bias.grad)
```

`loss.backward()` fills `.grad` for every **parameter** the loss depends on. A parameter is a tensor stored as an attribute of an `nn.Module` (a bare `lm.rand(...)` is just a value). Things to know:

- There is no `requires_grad`. Any tensor held by a module is a parameter.
- Gradients **accumulate** into `.grad`, so call `opt.zero_grad()` first, as in PyTorch.
- No operation has a hand-written backward. One transformation rule on the equations produces every gradient ([`grad.py`](../lemma/grad.py)), which is also what keeps the surface small.
- `loss.backward(check=True)` compares the result against two forward directional derivatives, which is useful when you add a new op.
- To tie weights, store the **same** `Tensor` object in both places: it is one parameter with one gradient.

## Modules

A module is a container of parameters and submodules with a `__call__`. There is no `forward`: PyTorch splits `forward` from `__call__` for hooks, and Lemma has no hooks.

```python
import lemma as lm
from lemma import nn
import lemma.nn.functional as F

class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)
        self.scale = lm.ones(width)               # a tensor attribute is a parameter too

    def __call__(self, x):
        return x + self.down(F.relu(self.up(x))) * self.scale

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [Block(8) for _ in range(2)]   # lists of modules work
        self.head = nn.Linear(8, 3)

    def __call__(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x)

net = Net()
print([name for name, _ in net.named_parameters()][:4])
# ['blocks.0.up.weight', 'blocks.0.up.bias', 'blocks.0.down.weight', 'blocks.0.down.bias']
print(len(net.parameters()), net(lm.ones(5, 8)).shape)   # 12 (5, 3)
```

What is included:

| Piece | What it is |
|---|---|
| `nn.Module` | `parameters()`, `named_parameters()`; no hooks, no `.to()`, no `train()/eval()` |
| `nn.Linear(i, o, bias=True)` | `x @ W.T + b`, weight stored `(out, in)` like PyTorch |
| `F.relu`, `F.silu` | activations (`Tensor.relu()` too) |
| `F.softmax`, `F.log_softmax` | max-shifted, along the last axis by default |
| `F.cross_entropy(logits, labels)` | mean over the batch of `-log softmax(logits)[label]` |
| `F.embedding(table, ids)`, `F.linear(x, W, b)` | lookups and the functional linear |
| `F.routed_linear`, `F.causal_attention_row` | building blocks for mixture-of-experts and attention |

Anything else is a few lines of Lemma. That is the point: `nn` and `F` are written in the same style as your code. Compare `F.silu` to what you'd write yourself:

```python
def silu(x):
    return x / (1.0 + (-x).exp())      # lemma/nn/functional.py
```

## Optimizers

```python
import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

lm.manual_seed(0)
model = nn.Linear(2, 1)
opt = optim.Adam(model.parameters(), lr=0.1)     # or optim.SGD(params, lr=...)

x = lm.tensor([[1., 0.], [0., 1.], [1., 1.]])
y = lm.tensor([[1.], [2.], [3.]])

for i in range(100):
    opt.zero_grad()
    err = model(x) - y
    loss = (err * err).mean()
    loss.backward()
    opt.step()
print(round(loss.item(), 4))                      # close to 0
```

`optim.SGD` and `optim.Adam` are ordinary Lemma code too ([`optim.py`](../lemma/optim.py)); Adam's step count is a tensor, so the whole update is a pure function. Under the hood `opt.step()` does `p.assign(p - lr * ...)`. `assign` rebinds the Python handle to a new immutable value, and that is the only mutation in the language.

## `@lm.compile`

The loop above is correct but slow: every line runs on the reference interpreter. Put the part you want fast in a function and mark it:

```python
import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

lm.manual_seed(0)
model = nn.Linear(2, 1)
opt = optim.Adam(model.parameters(), lr=0.1)

@lm.compile(model="ai-lab/model", effort="high")
def step(x, y):
    opt.zero_grad()
    err = model(x) - y
    loss = (err * err).mean()
    loss.backward()
    opt.step()
    return loss

x = lm.tensor([[1., 0.], [0., 1.], [1., 1.]])
y = lm.tensor([[1.], [2.], [3.]])
for i in range(100):
    loss = step(x, y)
print(round(loss.item(), 4), step.status)
```

A **compiled function is the unit that gets proven**. Everything you do outside it (data loading, the Python loop, printing, checkpointing) is ordinary Python that nobody verifies.

```
first call, new shapes                   later calls, same shapes
────────────────────────────────         ──────────────────────────
trace  → the spec (equations)            run the verified kernel
Pi     → check candidates and submit passing versions
finish → verify and install the latest submission
```

What the compiler does for you:

- **Captured tensors become inputs, re-assigned handles become outputs.** `model` and `opt` aren't arguments of `step`, but their tensors are read, so they're inputs. `opt.step()` re-assigns them, so they're outputs. The result is a pure function of (arguments + captured state), which is why `opt.step()` can look like PyTorch.
- **It specializes.** One kernel per set of argument shapes and per Python-number value. `step(x, y)` with a batch of 8 compiles again; a call with the same shapes reuses the kernel.
- **Pi can check and submit repeatedly.** The checker returns proof diagnostics. When Pi stops, Lemma installs the latest explicit submission. If Pi never submitted a passing kernel, the call raises `lemma.verify.Rejected`.
- **Offline, it still works.** With `LEMMA_LLM=0` and no cached candidate, the function runs exactly as written on the reference interpreter, on the CPU. Lemma has no CUDA of its own: the only CUDA that reaches a GPU is the LLM's, so with `LEMMA_DEVICE=gpu` the same call raises `lemma.verify.Rejected` instead.

Poke at it:

| | |
|---|---|
| `step.spec.text()` | the equations ([flat compilation](flat-compilation.md)) |
| `step.status` / `step.last.detail` | `"verified"`, `"reference"` (no candidate) or `"rejected"`, and why |
| `.lemma/step-<hash>/` | next to your file: `spec.lm`, `candidate.cu`, `PROOF.auto.bend`, `report.txt` |

`model=` and `effort=` are only for Pi. Leave them out and write the CUDA with your own coding agent instead (`lemma guide`, then `lemma verify SCRIPT CUDA --save`): Pi is then never asked, and need not be installed.

`lm.compile` is a plain decorator, so `fast = lm.compile(fn, model="ai-lab/model", effort="high")` works too. Calling one compiled function from another just inlines it.

### What you can write inside a compiled function

Straight-line tensor code, calls to modules and helper functions, Python `for` loops over `range(...)` or over a tensor's rows, `list.append`, tuples, and ordinary Python `if` on **Python values** (the trace specializes on them).

What you can't write is anything that needs a tensor's *value* during the trace:

<!-- skip -->
```python
@lm.compile(model="ai-lab/model", effort="high")
def bad(x):
    if x.sum() > 0:          # no comparisons, no `if` on tensor values
        return x
    return -x
```

Use arithmetic (`relu`, masks) for data-dependent behavior. Reading `.numpy()` or `.item()` inside the function raises `NotImplementedError`, with one exception: a `while` guard can read a scalar with `.item()` (see [loops](#loops)).

Two more rules:

- A compiled function returns a tensor, a tuple of tensors, or `None`. Index tensors can't be outputs.
- It must not `.assign()` to a tensor argument. Return the new value instead.
- Parameters enter a compiled call **without** gradients: call `opt.zero_grad()` at the top, as above.

## Loops

Loops and recursion stay loops in the spec: they do not unroll into one giant graph. What happens next depends on the loop.

**A loop whose iterations each compute their own row** is read once for all of them. Every tensor of the body gets the loop's counter as one more axis, and a sum over the rows seen so far becomes a sum whose length depends on that counter. The equations are the same at every input length, an LLM writes CUDA against them, and that CUDA goes through the same gate as any other function. [`replay`](../examples/transformer.py), which runs a transformer layer on every growing prefix, is read this way: 45 equations whether the input has 3 tokens or 96. This reading takes loops over `range(...)` or over rows that end by appending one value to a list, `sum(...)` and running maxima over a sequence, slices `x[:, :end]`, and a result returned as `tuple(...)`.

**A loop that carries a tensor from one iteration to the next**, like the filter below, is read as a recurrence: a tensor with a row for every iteration and one more, whose row t is what the name held on entry to iteration t. In the equations it reads `recur(row 0: state[v1]; row v0 + 1: 0.5 * prev[v1] + x[v0, v1])`. An LLM may carry such a value in a float through a loop of its kernel, and Bend checks by induction on the row that the kernel's float and the function's tensor agree at every row. This takes a name that held a real tensor before the outermost loop and is assigned in its body, where the update of one such name does not read another.

Other loops that carry state stay loops: a list that is read while it is appended to, a `while`, a loop inside a loop. Such a function runs as written on the CPU interpreter and the LLM is not asked for anything. To run it on the GPU today, compile with `loops=False`: it is unrolled at the called shape and the LLM writes CUDA for that trace.

```python
import lemma as lm

@lm.compile(model="ai-lab/model", effort="high")
def smooth(x, state):
    outputs = []
    for row in x:                      # a fold over the rows of x
        state = 0.5 * state + row
        outputs.append(state)
    return tuple(outputs)

rows = smooth(lm.ones(4, 3), lm.zeros(3))
print(rows[-1])                        # tensor([1.875 1.875 1.875])
print(smooth.spec.text())
```

```
def smooth(x, state)
  outputs = list(pack())
  fold row in x
    state = add(mul(0.5, state), row)
    outputs = append(outputs, state)
  return tuple(outputs)
```

Supported: `for` over `range(n)` or over a tensor, nested loops, `while` (its guard may read a scalar tensor with `.item()`), single-clause comprehensions, `if`/`break`/`continue`, pure helper functions and module methods, and recursion. A `while` example:

```python
import lemma as lm

@lm.compile(model="ai-lab/model", effort="high")
def halve_until_small(x):
    while x.sum().item() > 1.0:
        x = x * 0.5
    return x

print(halve_until_small(lm.ones(4)))   # tensor([0.25 0.25 0.25 0.25])
```

### One CUDA text for every length

CUDA that names its sizes runs at other shapes than the one it was written at. The text declares `// lemma: size n x 1` (n is the length of axis 1 of the input `x`), its kernels take `int n`, and its launch and shape lines use `n` in place of a number. At a new length Lemma finds the saved text, reads it with the new `n` and proves it again: the same bytes, a few seconds, no LLM. A text with the length written in as a number serves that length only. What Bend proves is that the outputs agree at every index inside them; a text that pads a tile by wrapping rows (`row % n`) is fine, since past the end of an output nothing reads it.

### A cache that takes one row per call

For a decode step, keep the cache as a tensor of fixed capacity and pass the position as an index tensor:

```python
import lemma as lm
import lemma.nn.functional as F
from examples.transformer import TransformerLayer

@lm.compile(model="openai/gpt-5.4", effort="high")
def decode_at(token, keys, values, position, layer):
    q, k, v = layer.project_qkv(token)
    keys, values = F.put_row(keys, position, k), F.put_row(values, position, v)
    attention = F.attention_upto(q, keys, values, position)
    return layer.finish_layer(token, attention), keys, values

layer = TransformerLayer(features=16, head=8, hidden=32)
keys, values = lm.zeros(8, 2, 8), lm.zeros(8, 2, 8)      # room for 8 tokens of 2 sequences
for t in range(3):
    out, keys, values = decode_at(lm.rand(2, 16), keys, values, lm.tensor([t]), layer)
print(out.shape)                       # (2, 16)
```

`F.put_row` replaces one row, and `F.sum_upto`, `F.max_upto` and `F.attention_upto` read the rows up to a position and nothing after it. The position is data, so one compiled function serves every position. CUDA for it may store the new row in place (`// lemma: update OUTPUT INPUT`). For that reason a compiled function that returns an argument with a row replaced **takes that argument's storage**: after `out, keys, values = decode_at(token, keys, values, position, layer)` use the tensors the call returned. The ones you passed in raise an error where they are read.

The loop capture reads your function's source, so define compiled functions in a `.py` file (not in `python -c` or a bare REPL). Code the structural capture doesn't understand falls back to the flat tracer, which unrolls it (or force that with `lm.compile(fn, model="openai/gpt-5.4", effort="high", loops=False)`). More on loops, and on the provers that compare two loop programs: [loops.md](loops.md).

## Axis types

Annotations are optional. Without them, the compiler still infers every shape. With them, a type checker (ty, pyright, mypy) and Lemma itself catch axis mix-ups for you:

```python
import lemma as lm
from lemma import nn, Tensor
import lemma.nn.functional as F

class MLP[In, Hid, Out](nn.Module):          # axes are inline type parameters (PEP 695)
    def __init__(self, i: int, h: int, o: int):
        super().__init__()
        self.l1: nn.Linear[In, Hid] = nn.Linear(i, h)
        self.l2: nn.Linear[Hid, Out] = nn.Linear(h, o)

    def __call__[B](self, x: Tensor[B, In]) -> Tensor[B, Out]:   # any batch axis B
        return self.l2(F.relu(self.l1(x)))

net = MLP(4, 8, 2)
print(net(lm.ones(5, 4)).shape)               # (5, 2)
```

The same program with `Tensor[B, T, D]`, `*Bs` batch dimensions, `einsum[B, T, S](q, k)`, `rearrange[B, Mul[H, W], C](x)` and `Index[Cls, B]` for labels is in [typing.md](typing.md). Types are checked assertions: sizes (`784 == 1 * 28 * 28`) are verified by the compiler, not by the type checker.

## Where to go next

| Example | Shows |
|---|---|
| [`examples/untyped.py`](../examples/untyped.py) | the README training run: MLP, Adam, cross entropy |
| [`examples/typed.py`](../examples/typed.py), [`mixed.py`](../examples/mixed.py) | the same, with full and partial types |
| [`examples/transformer.py`](../examples/transformer.py) | a causal transformer layer, prefill vs. decode vs. replay |
| [`examples/rolling_sum.py`](../examples/rolling_sum.py), [`causal_conv.py`](../examples/causal_conv.py) | sliding windows with slices and loops |
| [`examples/historical_*.py`](../examples) | MNIST MLP, ResNet and transformer in Lemma |
| [`examples/qwen.py`](../examples/qwen.py), [`granite.py`](../examples/granite.py) | pretrained models: [qwen.md](qwen.md), [granite.md](granite.md) |
| [`tests/test_nn_optim.py`](../tests/test_nn_optim.py), [`tests/test_grad.py`](../tests/test_grad.py) | the small behaviours, as tests |

Not sure why a call is slow or rejected? Read `.lemma/<name>-<hash>/report.txt`. For what a proof does and does not cover: [verification-boundaries.md](verification-boundaries.md).

## Cheat sheet

| PyTorch | Lemma |
|---|---|
| `torch.tensor(data)`, `torch.rand(...)` | `lm.tensor(data)` (ints give an index tensor), `lm.rand(...)` |
| `model.to("cuda")` | nothing: the compiler chooses |
| `forward` | `__call__` |
| `x.sum(dim)`, `x.mean(dim, keepdim=True)` | same |
| `x.view`, `x.reshape`, `x.transpose` | `x.flatten`, `x.unflatten`, `rearrange(x, '...')` |
| `x[:, 1:]`, `x[i]` | same, but step-1 slices and integers only |
| `torch.einsum` | `einsum('i j, j k -> i k', a, b)` |
| `W[idx]`, `gather` | `F.embedding(W, idx)`, `x.pick(idx)` |
| `x.requires_grad_()`, `torch.no_grad()` | nothing: every module attribute is a parameter |
| `x.detach()` | not needed |
| `x += 1`, `x[i] = v` | not allowed: values are immutable (`assign` only rebinds a handle) |
| `if x > 0:` on a tensor | not allowed inside `@lm.compile`; use arithmetic |
| `torch.float16`, dtype promotion | FP32 only |
| `torch.compile(fn)` | `lm.compile(fn, model="ai-lab/model", effort="high")`: also proven equal to your code |
