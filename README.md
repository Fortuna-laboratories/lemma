# lemma

**A tiny PyTorch-style ML library with an executable tensor specification. An optimizer proposes a faster program, and Lemma checks its equations before running it.**

Two workloads run today. The first is a complete MLP training step with a stable cross-entropy loss and Adam updates. The second computes row norms squared with a cooperative GPU reduction. [Examples](examples/)

## The idea

1. Write a model in ordinary Python using Lemma's tensor operations. The compiler can retain loops and recursive calls. The flat tracer records one equation per tensor for straight-line code.
2. An optimizer supplies a candidate computation. The MLP ships with optimized CUDA. The row-energy example can generate its fusion for each new shape.
3. Lemma lifts the candidate to tensor equations. Bend checks that each changed equation agrees with the traced specification under the stated real-algebra axioms. The GPU backend lowers the checked equations to CUDA.

This makes it possible to review the mathematical claim independently of the optimizer. The tracer, gradient construction, law generation and GPU lowering each have their own correctness requirements.

The literature calls this *translation validation*. Projects like Volta, LARK and ProofWright already verify single kernels against PyTorch references. `lemma` differs in two ways:

- **The specification is executable.** The same tensor equations drive the reference interpreter and the proof obligations.
- **The compilation unit can be a whole training step.** Its outputs include the updated weights and optimizer state.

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
# This stateful training step uses the flat tracer.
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
PYTHONPATH=. .venv/bin/python examples/row_energy.py --benchmark  # needs CUDA and Bend
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

`cupy` is optional (it compiles the kernels through NVRTC); without it, or with `LEMMA_DEVICE=cpu`, everything runs on the reference interpreter. Changed equations require [Bend](https://github.com/bendlang/bend). Identical equations pass by structural comparison.

### Keeping loops and recursion in the IR

```python
import lemma as lm

@lm.compile
def filter_rows(x, state):
    rows = []
    for row in x:
        state = 0.5 * state + row
        rows.append(state)
    return tuple(rows)

rows = filter_rows(lm.ones(8, 3), lm.zeros(3))
print(filter_rows.spec.text())
```

The IR contains one fold. Its body reads a row, updates the state, and appends the output. A `while` loop retains its guard, which can read a scalar tensor with `.item()`. Calls refer to function definitions by number, so a recursive function keeps its base case and recursive call. The interpreter saves pending work on an explicit stack for branching recursion and reuses the frame for tail calls. On a GPU the host runs the control flow and CuPy evaluates the tensor equations.

The backend keeps each loop in the executable graph and writes the structured specification to `control.lm`. When the verifier compares a loop with a transformed graph, Bend can check that they take equivalent steps along every finite path. A single certificate then covers every iteration count and every input value. A change to a guard, a live value, or a return edge can invalidate it.

Two independently compiled specifications can also be compared by importing `prove` from `lemma` and calling `prove.check(a.spec, b.spec)`. The checker pairs the entry arguments by position. For example, the verifier proves that repeated addition in a `while` loop returns the same tensor as a tail-recursive function that passes the accumulator and remaining count as arguments. It follows which values a step reads and carries into the next step. Algorithms that need a new algebraic invariant still need a proof of that invariant. [Executable examples and negative tests](tests/test_control.py)

Structural capture supports source-defined pure functions and module methods, local assignments and lists, nested loops, single-clause comprehensions, conditionals, `break`, and `continue`. Code with external mutation or other unsupported Python constructs goes through the flat tracer. Use `loops=False` to request that trace explicitly.

### Compiling a transformer inference loop

The one-layer transformer takes `x[batch, sequence, channel]`. Its Python spec recomputes the layer on every growing prefix.

```python
import lemma as lm
from examples.transformer import TransformerLayer

@lm.compile
def replay(x, layer):
    outputs = []
    for end in range(1, x.shape[1] + 1):
        outputs.append(layer(x[:, :end])[-1])
    return tuple(outputs)

layer = TransformerLayer(features=16, head=8, hidden=32)
outputs = replay(lm.rand(2, 8, 16), layer)
```

The compiler keeps the loop over `end`, the loop over query positions inside the layer, and the reductions over visible keys and values. The layer's weights remain tensor inputs to its projections. Replay runs the same 247-instruction graph at 3 and 8 tokens. A verifier test groups two iterations in the backend graph and checks one Bend certificate across both lengths. [Layer, replay and cached implementation](examples/transformer.py)

With a fresh cache, the structured optimizer can ask the configured Codex CLI for a replacement loop, an alignment between the two loops, and an invariant for each carried list. It sends the structured IR and proposal instructions. The reply is parsed as restricted syntax that can call existing IR helpers. Set `LEMMA_LLM=0` to run offline. A saved `candidate.loop.json` can still be checked in that mode.

In one live proposal, the model computed Q, K, and V for each new token and appended K and V to their respective lists. It proposed that every cached key and value equals the corresponding projection of its input row. At eight tokens this reduces the projected rows per sequence from 36 to 8 for each of K and V. [Actual optimizer reply](examples/proposals/transformer_replay_loop.json)

Lemma symbolically evaluates each loop with the proposed histories. It checks the initially empty lists, the row each loop appends at an arbitrary step, and the final output under the invariant. Bend checks the resulting equalities and an induction over the length of the accumulated histories. The Python translation from the IR to these obligations, including the rowwise tensor and sequence identities, is trusted. The supported domain is pure, shape-compatible real tensors with a single sequence input shaped `[batch, length, channels]` and append-only list state. The proof concerns values on defined executions. Kernel generation and floating-point rounding remain separate concerns. Tests exercise both a corrupted cache on an all-zero input and a different rowwise algorithm. [Integration tests](tests/test_relational.py) · [Induction theorem](lemma/bend/Relational.bend)

For a small GPU specialization, Lemma traces the **verified cached loop** at the concrete shape into tensor equations. A second optimizer request can send the dependency table and element counts and ask for a CUDA schedule. The model chooses the thread count and the stages between barriers. Lemma emits the element functions, packs their intermediate values into shared memory, and checks the expanded CUDA source before passing that exact source to NVRTC. The checker recovers each scalar equation, bounds every access, checks unique output ownership, and verifies that scratch reuse and dependencies respect the barriers. Bend checks the dependency-order certificate. The CUDA compiler, driver, hardware, and Python verifier are trusted. Each specialization records its `kernel.cu`, `spec.lm`, and `Schedule.bend`. [Actual model schedule](examples/proposals/transformer_replay_8.schedule) · [CUDA source checker](lemma/native_match.py)

At `[2, 8, 16]` with head width 8 and MLP width 32 on an RTX 5090, the model scheduled all 528 equations in a **single launch** with 32 threads and 50 barrier phases.

| Warm median per call | Time |
|---|---:|
| Lemma, verified model schedule | **0.2024 ms** |
| Lemma, verified compiler schedule | 0.1984 ms |
| PyTorch, `torch.compile(replay, fullgraph=True)` | 0.3913 ms |
| PyTorch, `torch.compile` on explicit KV caching | 0.4108 ms |
| PyTorch eager replay | 0.4871 ms |

The benchmark uses ten warmups and 51 distinct timed inputs. Lemma timing includes the public `lm.compile` call, packing and transferring the current float64 inputs and weights, the GPU launch, and returning the output tensors to the host. PyTorch uses float32, GPU-resident tensors, and synchronized timing. Model generation, proof checking, and compilation are outside the timed interval. Run `python -m examples.benchmark_transformer` to reproduce the comparison using the saved proposals offline. [Benchmark](examples/benchmark_transformer.py)

### Flat compilation

The flat pipeline for a function marked `@lm.compile` has six stages.

1. **Trace.** The first call runs the function as written and records it as a program in the core calculus: one equation per tensor, "element `[i, j]` equals ...". `opt.step()` is desugared on the way: every tensor read but not created becomes an input, every handle re-assigned becomes an output. Gradients come from one transformation rule on that calculus ([grad.py](lemma/grad.py)); no operation has a hand-written backward.
2. **Lower, naively.** [cuda.py](lemma/cuda.py) prints one `__global__` kernel per tensor. This is deliberately dumb: it is what the spec means as CUDA, and the thing a faster version has to beat.
3. **Propose.** On a cache miss, Lemma invokes the signed-in `codex` CLI and sends the decorated Python function (when its source is available), specialized equations and baseline CUDA. It asks for optimized CUDA and caches a verified reply as `candidate.cu`. Existing candidates take precedence. With `fuse=True`, Lemma tries its built-in fusion before calling Codex. Set `LEMMA_LLM=0` to compile offline. If Codex is unavailable or its proposal fails verification, the function can still run on the reference path.
4. **Lift.** A small strict front-end reads that CUDA back into the same calculus. It accepts a narrow subset (one guarded store per thread, accumulator loops, loads proven in bounds by interval arithmetic) and rejects everything else.
5. **Prove.** Lemma compares every declared output for the same inputs, including returned cache entries and updated state. It can split a proof at matching intermediates or unfold their definitions. For bounded fixed shapes it can also prove each output element using exact index arithmetic and symbolic input values. Private buffers may have different names, layouts and values. Bend independently checks the resulting certificate against the equations generated from both programs. Identical equations pass by structural comparison. You can inspect the accepted certificate in `PROOF.auto.bend` and the admission decision in `report.txt`. [Automatic prover](lemma/autoprove.py) · [Bend checker](lemma/prove.py)
6. **Execute.** The GPU backend emits fresh CUDA from the checked IR and compares every output against the eager result on the tracing batch. A failed proof or numerical mismatch sends subsequent calls to the reference interpreter. The tracing call itself returns the eager result.

Each specialization has a directory next to its source under `.lemma/<function>-<spec hash>/`. The shipped batch-4 MLP has 101 equations and an estimated 7,252,493 scalar operations per step. The candidate uses 29 kernels and 5,720,244 operations. On an RTX 5090 the two versions took 0.646 ms and 0.432 ms respectively on identical inputs, measured host to host with five warmups and 50 interleaved calls. Bend checks 20 equality obligations, including the sparse cross-entropy gradient and regrouped Adam updates. [MLP artifacts](examples/.lemma/step-98e8175e988e/)

The second workload computes the sum of squares in each of 2,048 rows of width 256. Fusion removes the intermediate array of squares. A further GPU optimization gives each row one block and uses a shared-memory tree to sum its elements. Bend checks the lane order and reassociation for widths 32, 64, 128 and 256. The CUDA template and barrier implementation are trusted. The benchmark compares both schedules on the same fused equation, alternates their timing order, and includes host transfers. Starting with an empty candidate cache on an RTX 5090, median time fell from 0.157 ms to 0.135 ms over 50 calls per schedule. [Row-energy example](examples/row_energy.py) · [Reduction theorem](lemma/bend/Reduction.bend)

For this specific tree there is also a floating-point error estimate. Starting from the float32 inputs on the device, each square rounds once and passes through `log2(width)` rounded additions. With round-to-nearest and every intermediate normal or exactly zero, each rounding contributes a relative factor within `1 ± 2^-24`. All terms are nonnegative, so for a nonzero row the relative error is at most `(1 + 2^-24)^(1 + log2(width)) - 1`, below `5.37e-7` at width 256. This estimate follows from the schedule and those arithmetic assumptions. The Bend theorem establishes its algebraic equality.

### Verification boundaries

For two normalized IR programs, `from lemma import prove` and `result = prove.check(spec_ir, candidate_ir)` run the same verification directly. Read `result.ok` for the verdict and `result.reason` for the explanation. Proof search is bounded. An open goal can also mean that an equivalent rewrite is outside the prover's rules.

- **Traced Python.** Shape, aliasing and supported Python settings specialize a trace. Scalar settings in closures, nested containers, and supported helpers take part in the cache key. Opaque dependencies use uncached execution. Pass external state such as file contents, clock readings or random choices as arguments. Tensor values must stay inside tensor operations while tracing.
- **Autodiff.** For indexed selection (`pick`), a Bend theorem establishes that the generated gradient sends each upstream value to the selected column. Its regression test checks the actual forward and reverse equations. For a general loss, `loss.backward(check=True)` compares new reverse gradients with two forward-mode directional derivatives at the current inputs before accumulating them. Inside a compiled function this numerical audit runs on the tracing call. [Indexed adjoint proof](lemma/bend/PickAdjoint.bend) · [Forward-mode audit](lemma/gradcheck.py)
- **Algebra and arithmetic.** The proofs use real-algebra laws and float32-rounded constants. Flat CUDA uses float32. Native structured-loop CUDA uses float64. Admission checks finite outputs within tolerance on the compilation input. A proof gives no uniform floating-point error bound on future inputs.
- **Checkers and code generation.** The MLP obligations use Bend's main checker. The reduction schedule, structured control-flow, and native dependency-order certificates use `bend --verdict`. The interpreter, normalizer, translator to Bend, CUDA emitter, launch geometry, CUDA toolchain and hardware remain part of the trust assumptions.
- **Supported GPU programs.** Candidate CUDA accepts one guarded store per thread and restricted accumulator loops. The backend also generates cooperative row reductions from checked schedules. General tiling, user-defined shared-memory programs and arbitrary barriers require further work.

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

Layers and optimizers compose tensor operations. For example, the linear layer uses a contraction and a bias:

```python
class Linear[I, O](nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.weight: Tensor[O, I] = (lm.rand(o, i) * 2 - 1) / i ** 0.5
        self.bias: Tensor[O] = lm.zeros(o)

    def __call__[*Bs](self, x: Tensor[*Bs, I]) -> Tensor[*Bs, O]:
        return einsum[*Bs, O](x, self.weight) + self.bias
```

Softmax and log-softmax subtract the maximum along the reduction axis before exponentiation. Log-softmax uses the centered logits directly, so a low-probability class can have a finite log probability even when its float32 probability underflows. The row shift stays in the forward graph and is held fixed for differentiation because any common shift leaves the result invariant. [Loss implementation](lemma/nn/functional.py)

## Open problems

- A formal semantics of the CUDA subset in Bend2. This is the real trusted base and most of the engineering.
- Expand the automatic prover's coverage of index arithmetic, loop transformations and nonlinear identities.
- Verified autodiff: proving an optimized backward pass equals the gradient of the spec.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## Next experiment

A tiled matrix multiplication would exercise shared input tiles, synchronization and reuse across output elements. The existing row-sum theorem covers independent blocks with a single reduction output each.
