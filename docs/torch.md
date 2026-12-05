# PyTorch programs

Lemma can prove a PyTorch function equal to another PyTorch function, or to a Lemma function.
Each side is exported with `torch.export`, decomposed to Core ATen, and read back into Lemma's
IR by [aten.py](../lemma/aten.py), the way the StableHLO reader reads JAX.

```python
import torch
import torch.nn.functional as F
from lemma import torch as lt

def naive(q, k, v):
    return torch.softmax(q @ k.transpose(-1, -2) * 0.25, -1) @ v

def fused(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)

q, k, v = (torch.randn(2, 8, 16) for _ in range(3))
lt.prove_pair(naive, fused, (q, k, v))      # raises verify.Rejected when not proved
```

From the command line, with the shapes in `INPUTS` in the reference file or as flags:

```bash
lemma equiv examples/equiv/torch_naive.py examples/equiv/torch_fast.py:attention
```

```bash
lemma equiv ref.py cand.py --input x=f32[4,10] --input y=i64[4]<10
```

The exit code is 0 when proved, 1 when refused, 2 when the reference could not be read.
`FILE.py:Name` may name an `nn.Module` class, which is made with no arguments.

The candidate's arguments are paired with the reference's by position, and both must take
their arguments and return their results in the same structure (the same keywords in the same
order, the same keys of a returned dict); otherwise the proof is refused.

Examples that share memory (one tensor given for two arguments, or a view of another) are
refused, since torch.export would read them as one input. They are not copied either: the
program is exported at the examples as given, with their strides, and the claim covers inputs
of the same shapes, element types and device. A program that checks its inputs' strides is
refused. Two arguments whose names become one identifier (`i` and `i_`) are refused, and so are
integers that a 32 bit index would wrap. When the files of `lemma equiv` import both PyTorch
and JAX, `--framework torch` or `--framework jax` says which to read; the verdict names it.

Two modules are compared as functions of the same weights. Their parameters and buffers are
bound by name and must hold equal values; otherwise the proof is refused. The command line
gives the candidate module the reference's weights. An index parameter or buffer must hold only indices below its bound. A tensor the function makes from numbers
(`torch.tensor(16.0)`) is part of the program, read as its value, and refused unless it is one
number repeated.

`lt.prove(spec, fn, args)` proves a PyTorch function or module equal to a traced Lemma
program (`compiled.last.ir`). A module's parameters and buffers are named as Lemma names a
module's tensors, so `self.fc.weight` is `self_fc_weight` on both sides.

Install with `pip install "lemma-ml[torch]"`.

## How it works

`torch.export` runs the function on fake tensors and records every ATen operation it calls,
with no graph breaks. `run_decompositions()` then rewrites the graph into Core ATen, the
stable set of about 180 operations that PyTorch's compilers consume. Lemma keeps
`scaled_dot_product_attention` whole, since its decomposition guards against rows that are
all `-inf` with comparisons of numbers.

The reader is a whitelist. Each operation has a reading, and every argument that the reading
does not use must have its default value. Element types are FP32 for numbers, int64 or int32
for indices, and booleans. An index input ranges over `[0, bound)`, so a lookup is read only
where every index it can see is inside the table.

The values, layouts, reductions and matrix products reuse the StableHLO reader's code. The
composites are read as the same definitions Lemma's own functions make, for example
`_softmax` as `lemma.nn.functional.softmax`. That way a PyTorch function and its Lemma spec
are compared definition for definition.

PyTorch computes `x @ w` for an `x` of shape `(b, t, m)` as a matrix product of `x` viewed
as `(b * t, m)`, then views the result back. `nn.Linear` on such an input is the same, with the
bias added (`addmm`). Batched products of 4-D tensors merge their batch
axes in the same way. The reader reads such a product over the axes before the merge, with no
index divided and taken modulo. Without that, the prover does not match the two sides of a
multi-head attention.

## What is trusted

- `torch.export` and its decompositions, which record what the function computes.
- PyTorch's ATen kernels, which compute those operations when the program runs. This is the
  same trust as XLA for JAX and nvcc for CUDA.
- [aten.py](../lemma/aten.py), the reader (Tier 2). [test_aten.py](../tests/test_aten.py)
  checks the readings against PyTorch's own result on small inputs, with index inputs at 0
  and at their largest value.

## What is read

| kind | operations |
|---|---|
| numbers | add, sub, mul, div (by a tensor or a number), neg, exp, log, sqrt, rsqrt, reciprocal, relu, clamp(min=0), sigmoid, tanh, gelu(approximate="tanh"), pow by 1, 2, 3, 0.5, -1, -0.5, maximum, where, full, full_like, scalar_tensor, _to_copy |
| indices | add and mul of natural numbers, comparisons (eq, ne, lt, le, gt, ge), logical_not, where |
| layout | view, reshape, permute, expand, unsqueeze, squeeze, slice, select, cat (only at a constant position along the joined axis), clone |
| reductions | sum, mean, amax, mm, bmm, addmm |
| lookups | embedding, gather, index (index tensors at adjacent axes), arange |
| composites | _softmax, _log_softmax, native_layer_norm, scaled_dot_product_attention (no mask, no dropout, not causal) |

## What is refused

- A causal mask or an attention mask, because the calculus cannot compare overlapping index
  ranges.
- GELU without `approximate="tanh"`, because the calculus has no erf.
- Dropout in training mode. Call `model.eval()` first.
- A comparison of numbers (`torch.where(x > 0, ...)`).
- Any float width other than FP32.
- A function that changes its inputs or buffers.
- An index whose bound is larger than the table it reads.

## Known false negatives

A refusal means "not proved", not "proved different".

- `exp(log_softmax(x))` against `softmax(x)`: the prover has no rule for `exp(a - log b) = exp(a) / b`.

## Why not StableHLO

The plan was to export to StableHLO and reuse the JAX reader with no new trusted code. Two
routes were measured on nine small models (2026-12-05):

- **torch_xla** is on PyPI only up to torch 2.9 and Python 3.13. In a separate environment,
  3 of 9 models were read. The rest needed new reader rules for int64 targets, `power`, a
  layout attribute on `transpose`, and LayerNorm lowered as `batch_norm_training`.
- **torch-mlir** works with torch 2.15, but only 2 of 9 models were read. It leaves `arith`
  constants and scalars of other widths in the output, and its default decomposition of
  LayerNorm computes the variance at a wider precision than FP32.

In both routes, PyTorch never runs the StableHLO that is read. A large lowering would
therefore be trusted only as a model of what ATen computes, and the reader still needed new
rules. Reading Core ATen directly trusts less.
