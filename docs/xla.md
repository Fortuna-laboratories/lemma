# XLA candidates

Lemma can prove a JAX function equal to a Lemma function, then run the JAX function as XLA
compiles it. The candidate is the StableHLO that `jax.jit` lowers, read back into Lemma's IR
the way the CUDA reader reads CUDA.

```python
import jax
import lemma.nn.functional as F
from lemma import xla

def mlp(x, w, b, v):                                   # the spec, in Lemma
    return F.softmax((x @ w + b).relu() @ v)

def mlp_jax(x, w, b, v):                               # the candidate, in JAX
    return jax.nn.softmax(jax.nn.relu(x @ w + b) @ v)

fast = xla.compile(mlp, mlp_jax)
fast(x, w, b, v)
```

The first call at a shape traces `mlp`, lowers `mlp_jax` at the same shapes, and asks Bend
for the claim that both compute the same reals. Then XLA compiles that same lowered module,
and later calls run it. A candidate that is not proved raises `verify.Rejected`. Nothing
unproved runs in its place.

`xla.prove(spec, jax_fn)` does the proof alone, against a traced program
(`compiled.last.ir`). `stablehlo.lift(text, spec, params)` reads StableHLO text you already
have.

Install with `pip install "lemma-ml[xla]"`. For XLA on an NVIDIA GPU, also install JAX's own
CUDA extra.

## Interface

The JAX function's parameters are named after the spec's inputs. A Lemma function's arguments
keep their names. Captured tensors use their path with `_` for `.`, so `self.fc.weight` becomes
`self_fc_weight`. Real inputs are FP32 arrays and index inputs are int32 arrays. The function
returns what the Lemma function returns, in the same order. A Lemma function that returns one
tuple of rows (`running.smooth`) is matched by a JAX function that returns those rows stacked.

## An LLM writes the JAX

`xla.compile(fn, model="openai-codex/gpt-6.2-sol")` asks the model, through pi, for a module that
defines `candidate(...)`, with the same check and submit tools as for CUDA. Each check runs the
module in a process of its own (`python -I`, without Lemma) only to lower it with `jax.jit`;
Lemma reads the StableHLO that process prints, proves it, and on success compiles that very
text with XLA. The model's Python never runs in Lemma's process. A proved candidate is saved
as `candidate.py` and `candidate.mlir` next to the spec, and proved again when a later process
loads it.

On 2026-12-05 gpt-6.2-sol (effort high) wrote JAX for all nine models of
[jax_architectures.py](../examples/jax_architectures.py), and every one was proved, the ResNet
and the transformer encoder included, between 9 s and 4 minutes each; XLA's outputs on the GPU
match the NumPy references to 5e-7. What it submitted is in
[examples/proposals/jax](../examples/proposals/jax).

## lemma.jax.jit: JAX as the front end

`lemma.jax.jit` is `jax.jit` with Lemma looking for a faster version. The reference is what
XLA compiles for the function itself, read into Lemma's IR. No Lemma code is written.

```python
import lemma.jax

@lemma.jax.jit(model="openai-codex/gpt-6.2-sol")
def step(params, x):
    ...
```

Calls run `jax.jit(step)` as before. On the first call at a signature, the function is
lowered (matrix products at HIGHEST) and its StableHLO is read. With a model, pi writes a
JAX `candidate(...)` in a background thread. Its arguments are the flattened arguments,
named by pytree path (`params['w']` is `params_w`). Bend must prove it equal to the
reference. From then on, calls at that signature run the proved StableHLO, compiled by XLA,
with results put back in the original pytree. `step.wait()` waits for pi, and
`step.status()` says what runs and why. Proved candidates are saved under `.lemma/jax/` and
proved again in a later process before they run. Without a model, only saved candidates
are used. A function whose StableHLO is not read stays `jax.jit`'s, with a warning.

An eager FP32 call inside `jax.sharding.set_mesh(mesh)` can install a saved `shard_map`
candidate on a concrete, single-host mesh. On the first call, `status()` shows where to save
`candidate.py` for that specialization. A fresh wrapper lowers that source on a virtual CPU
mesh of the same shape, checks it with Bend, and compiles the checked StableHLO for the
ordered devices of the actual mesh. Candidates refused by Bend or incompatible with that
mesh leave the reference in use. Pi does not generate candidates on a mesh yet. On the
mesh, JAX transformations such as `grad` and `jit` use the original function.

## Two JAX functions, no Lemma function

`lemma equiv` proves two JAX programs equal to each other. Neither side is a Lemma program.

### Two commands, run unchanged

Give it the command you run and the command for the optimized version, each quoted or not:

```bash
lemma python train.py model=naive -- --steps 10  python train.py model=fast
lemma equiv --fn attention "uv run naive.py" "uv run fast.py"
```

Without quotes, the second command starts at the next occurrence of the first one's first
word (`python`, `uv`, ...). Each command runs as it is (Hydra overrides, flags, pytrees of
parameters), with JAX told to dump every module it hands to XLA (`JAX_DUMP_IR_TO`) and to
lower matrix products at precision HIGHEST (`JAX_DEFAULT_MATMUL_PRECISION`). No line of
either program changes.

Each jitted function compiled by both runs is compared, matched by name; JAX's one-operation
helpers (`jnp.zeros` and the like) are skipped. `--fn NAME` compares one function and stops
each run as soon as it is compiled, so a training script does not train; `--fn REF:CAND`
pairs two names. Arguments are matched by position and named after their pytree path
(`params['w']` is `params_w`). An int32 argument holds indices and needs `--bound NAME=N`.

### Two functions in files

```bash
lemma equiv examples/equiv/naive.py examples/equiv/fast.py        # the functions
lemma python examples/equiv/naive.py python examples/equiv/fast.py   # the scripts, run
```

A file that defines one function can be named alone; otherwise write `FILE.py:FUNCTION`. The
shapes come from `--input` flags, or else from a dict `INPUTS = {name: shape}` in the
reference file (a string such as `"i32[16]<1000"` for an index input):

```bash
lemma equiv examples/jax_attention.py:naive examples/jax_attention.py:fast \
    --input x=f32[8,256,512] --input w_qkv=f32[512,1536] --input w_out=f32[512,512]
```

Both functions are lowered with `xla.lower` and read by the same reader. The `--input` flags
stand in for the spec: they give each argument's name, shape and kind (`f32[...]`, or
`i32[...]<BOUND` for indices below BOUND). The reference is read first. The candidate is then
read against the reference's program, so it takes none of the reference's names. Bend must
derive the usual claim: the two programs' outputs have the same value at every index, over
the reals, at those shapes. It does not promise the same FP32 bits. The exit code is 0 when
proved, 1 when the candidate is refused, and 2 when the reference cannot be read. `--save DIR`
writes both StableHLO texts, both programs as read, and `CLAIM.bend`.

[jax_attention.py](../examples/jax_attention.py) has a multi-head self-attention written
plainly (`naive`) and rewritten to do less work (`fast`). `fast` uses one fused QKV product,
puts the 1/8 scale on q instead of on the scores, and normalises after `p @ v`, so the T x T
probabilities are never formed. These are savings on paper: they have not been timed, and
XLA fuses both versions. `core.cost`, which counts reads too, does not show a saving. It is proved equal to `naive` in about a second. Three
one-line edits of `fast` are refused. `wrong_layout` reads the fused weights in Megatron's
(head, q/k/v, D) order. `wrong_axis` sums the softmax over queries. `wrong_scale` scales by
1/sqrt(M) instead of 1/sqrt(D).

Two limits of the proof search, both false negatives:

- **Direction.** With `fast` as the reference and `naive` as the candidate, the proof is not
  found. The claim is symmetric, but the proof search is not, and some facts the proof may
  assume (the `dm_` block facts) are chosen from the candidate side. If a pair is refused,
  try it the other way round.
- **A Python loop over heads.** `per_head_loop` adds each head's share of the output
  projection in an unrolled loop. It is refused against any version with the heads as an
  axis: the proof search finds no proof that the sum over the head axis is the loop's terms.
  It has a rule that unrolls a short sum a kernel writes out by hand (`float4`), but it does
  not get through this pair, at head widths 16 or 64, in either direction. This is a gap in
  the proof search, not in the reading.

The verifier does not care where the IR comes from, in this sense: the claim is built from
the two programs alone, and a Lemma trace, the CUDA reader and the StableHLO reader all
produce the same IR. What changes is the trust. Here the StableHLO reader is trusted on
both sides, and no Lemma tracer is involved. A reading mistake common to both sides could
make two different JAX programs read as equal. Which side is which matters only to whether
a proof is found, never to whether an accepted claim is true.

## Several devices

JAX hands XLA one of two kinds of multi-device program, and the reader reads both.

- **Sharding annotations** (`jax.jit(..., in_shardings=...)`, `NamedSharding`,
  `with_sharding_constraint`, `jax.sharding.reshard`, explicit sharding): the StableHLO is
  the single-device program plus `sdy.mesh`, `sdy.sharding` attributes and
  `sdy.sharding_constraint` operations, with no collective in it. These say where the blocks
  go and nothing about the values, so the reader passes over them and only the math remains.
  XLA's partitioner (Shardy) adds the collectives afterwards and is trusted, like XLA's other
  passes.
- **shard_map**: an `sdy.manual_computation` whose body is the code each device runs, with
  `all_reduce` (psum, pmax), `all_gather` and `reduce_scatter` (psum_scatter) written out
  over mesh axes. Here the scheduling does not disappear on its own: the reader reads the
  body for a device that stands for all of them, its mesh coordinates the leading axes of
  every definition, a psum the sum over those coordinates and a gather an index taken apart
  into a device and an offset. Bend then has to show that a sum split over devices is the
  sum, the same work it does for a tiled kernel.

A shard_map result that `out_specs` declares the same on every device along an axis is read
only if it does not depend on the device along that axis (with `check_vma=False`, JAX no
longer checks this). A missing psum, or a psum over the wrong axis, is refused there.

### Tested against Lemma

The ground truth is Lemma. tests/test_sharding.py has 16 Lemma functions
(tests/sharding_specs.py: elementwise, exp/log, matrix product, layer, MLP, column sums,
softmax, silu, cross-entropy, embedding, two losses, a mean and a variance over features,
attention, and a layer scanned along rows, which Lemma keeps as a loop) and 62 JAX programs
that compute them (tests/sharding_cases.py): jit shardings, sharding constraints, explicit
sharding, and shard_map for blocks, a contraction split with psum or psum_scatter, gathered
weights, FSDP over both axes, Megatron's MLP, data-parallel losses, vocabulary-parallel
softmax (with and without a pmax), a variance over sharded features, sharded ids, attention
with sharded queries, gathered keys or context parallel, blocks taken by axis_index, ppermute
shifts along either axis, all_to_all (over one axis or two, or returned as it is), a shard_map
over one of the mesh's axes, a shard_map inside a scan and a scan inside a shard_map, each with
and without a psum inside.

Each program runs on six meshes of virtual CPU devices, (data, model) = 2x3, 4x1, 1x4, 2x2,
3x2 and 2x4, with sizes that follow the mesh. On each, the reading must give what XLA
computes on the devices, and the program must be proved equal to its Lemma function exactly
when XLA's numbers are Lemma's; otherwise it is refused (by the reader, as a missing psum
is, or by Bend). All 405 checks pass, with no false negative left among them. Two of the
cases took more of the prover:

- a scan inside a shard_map body carries each device's block, a recurrence over (step,
  device, column), where the spec's is over (step, column). `recur.reshape` pairs the two by
  matching their bases, and the induction (`glue.in_lockstep`) is over the candidate's own
  axes, the spec's recurrence read at the mapped index;
- a psum written as a ring of ppermutes adds, on device v, the sums of devices v, v - 1, ...
  in that rotated order. `Lem.sum_rot` (a sum over n terms read u places further, cyclically,
  is the sum, proved in Bend by induction on u from `Lem.sum_cyc`) turns the n terms into the
  sum over the devices (`normal.rotations`); read on device 0, the blocks of rows at offsets
  0, b, 2b, ... are one sum (`normal.blocks`, `Lem.sum_append`).

The prover was extended for the cases that first failed (each step a proof Bend checks, or
a hypothesis that holds in the reals):

- a softmax that does not subtract the maximum (vocabulary-parallel softmax, context-parallel
  attention), and one that subtracts a pmax, against Lemma's softmax: `Lem.recip_exp` (1 /
  exp(k) is exp(j) where k + j = 0) moves the maximum out of the denominator, where it cancels;
- means of means (`pmean` of a local mean, 0.5 * sum(0.5 * ...) against 0.25 * sum(...)): `cm_`
  states a product of two constants that is a third, in exact rational arithmetic;
- psums over both mesh axes between local sums: sums exchanged twice, named for their depth;
- a psum_scatter over both axes, whose index is read back in three digits: `qq_a_b`, (k / a) /
  b is k / (a * b);
- a loss negated row by row inside a sum over devices: a negation moves out of a sum, and the
  sums are merged again after.

The constant products also prove the repository's ResNet against its JAX reference (one mean
over 36 against two over 6), which was refused before.

```bash
lemma python examples/sharding/one_device.py python examples/sharding/megatron.py
```

proves the Megatron-style MLP script equal to the one-device script, both run unchanged.

The reader reads device numbers literally and leaves their arithmetic to Bend. partition_id
is this device's number over the mesh, u0 * 3 + u1, and axis_index("data") is
(u0 * 3 + u1) // 3 % 2. A result declared the same on every device along an axis is read on
device 0 where its expression mentions that axis's coordinate, and is also one more output,
`<output>__on_devices[u, idx]`: the spec gets the same output, its own equation at every
device (`stablehlo.widen`), so the claim is that the value on every device is the spec's, and
Bend proves it does not depend on u. A missing psum is refused that way, by Bend. Shifts are
read one `(u + k) % n` per ppermute. `normal.simplify_index` brings these indices to fewer
remainders and quotients, each step a proof: `mm_n` ((x % n + y) % n = (x + y) % n), `mp_n`
((x + n) % n = x % n), `lo_n` (x % n = x below n), `dz_k` (x // k = 0 below k), and the bounds
from `ml_n` (x % n < n) and `dl_k_a` (below a * k, the quotient by k is below a). On the
reference side of a JAX-to-JAX proof nothing is proved, so there such a result is refused.

Read: partition_id (axis_index), collective_permute
as a cyclic shift along one axis (ppermute), all_to_all, a
shard_map over some of the mesh's axes, loops inside and around a shard_map. Not read: other
permutations (and devices a permute leaves without a source), parts of a mesh axis, unreduced
(partial-sum) shardings. `xla.compile_text` still runs on one device. To try multi-device
execution through `lemma.jax.jit`, run the example on six virtual CPU devices:

```bash
PYTHONPATH=. LEMMA_STRICT=1 python examples/sharding/run_verified.py
```

## What is trusted

- **The reader** (`lemma/stablehlo.py`, about 1,420 lines of code, 350 of them for several devices). It is a whitelist: any
  operation, attribute or element type it does not list is refused, with the reason.
- **MLIR's parser** from jaxlib, which turns the text into operations.
- **XLA** itself. The proof covers the StableHLO that JAX emits. XLA's fusion and algebraic
  passes run after it, the way nvcc runs after the CUDA reader.
- On several devices, XLA's partitioner (it adds the collectives that sharding annotations
  imply) and its collectives (an all_reduce sums what each device holds).

`xla.lower` lowers matrix products at precision HIGHEST. Without it, XLA may round FP32
inputs to TF32 on NVIDIA GPUs. The reader reads any precision, and any floating element type
(f32, f16, bf16, the FP8 types), as the same reals; a `convert` between floating types is the
identity. Rounding is not what the proof is about.

## What is read

| Kind | Operations |
|---|---|
| Numbers | constants (one number repeated), add, subtract, multiply, divide, negate, exp, log, sqrt, rsqrt, logistic, log1p, expm1, maximum (`max(x, 0)` is `relu`), select, convert |
| Indices | iota, add, multiply, divide and remainder by a constant, compare, select, clamp, maximum, minimum, and, or, not |
| Layout | broadcast_in_dim, reshape, transpose, slice, dynamic_slice, concatenate (only to build the index vectors of a lookup) |
| Reductions | reduce with add or maximum, dot_general, convolution (VALID, one group, any layout, stride and kernel dilation), reduce_window with add or maximum (pooling, VALID) |
| Lookups | gather, dynamic_update_slice, scatter (adding, or one overwrite) |
| Control | func.call (inlined), while as a counted loop (`fori_loop`, `scan`); a value the loop carries may read another, one way (a running sum reading a running maximum) |

Indices are natural numbers with an interval. An index input of the spec ranges over
`[0, bound)`. That lets the reader decide JAX's negative-index fix-up, and check that XLA's
clamping of a lookup never moves an index. A lookup whose index may leave the axis is
refused, and at run time an index input outside its bound raises `IndexError`, as on the CUDA
path. An index computation that could pass 2^31 - 1 (where int32 wraps) is refused.

A counted loop has the condition `counter < N`. Every value it carries is passed through, is
another counter, or is numbers. The reader reads numbers in one of two ways:

- A **stack**: `scan` writes the row for each iteration and never reads it back. Row t is
  what iteration t wrote.
- A **recurrence** (`core.Scan`): row t is the value on entry to iteration t.

The body is read once, for an iteration that stands for all of them. Bend proves a JAX
`scan` equal to a Lemma loop by induction.

## What is refused

- Comparisons of numbers, such as `jnp.where(x > 0, ...)`. The calculus has only `step`.
- tanh, sine, cosine, abs, power, minimum of numbers.
- Constant tables, meaning a constant tensor whose elements differ.
- Concatenating numbers, pad, reverse, sort, argmax (a reduce over two tensors), and
  custom_call.
- Padded (SAME) convolutions and pooling, grouped or depthwise convolutions, and transposed
  convolutions (an input dilation).
- Loops whose condition depends on data, nested loops, and two carried values that read each
  other.
- Lookups that promise sorted or unique indices, which Lemma cannot check. `jax.vmap` of a
  `dynamic_slice` makes such a promise.
- Overwriting scatters at several indices.
- Positions or indices turned into numbers (`jnp.arange(n).astype(float)`), except one integer
  constant (`pmean` divides by the number of devices so), and numbers rounded to integers.
  An integer input given a bound holds indices, of any width; index arithmetic that may pass
  the largest number its type holds is refused, since it wraps around to another element. An
  integer input given no bound holds numbers (quantized weights): it is read as reals, with
  add, subtract, multiply and negate, and a convert to a floating type is the identity.

## Same reals, or refused

Bend proves equality over the reals, so a JAX function must compute exactly the reals the spec
does, not numbers that are only close. Lemma's `mean` and `x / n` divide, as `jnp.mean` does.
`x.sum() * (1 / 3)` multiplies by the FP32 number nearest 1/3, a different real, and is
refused against a mean. A division by a power of two is the product it equals (`x / 4` is
`x * 0.25`) in every program, Lemma's, CUDA's and JAX's.

A reduction must start from its identity (0 for a sum, -inf for a maximum). StableHLO leaves
any other start to the implementation, and XLA on a GPU adds it once per block.

A refusal can also be the proof search giving up on a candidate that is right. The search
takes at most 2,048 steps per equation (`LEMMA_SEARCH` changes it). A JAX candidate names
none of the spec's tensors, so its whole output is one equation, and a deep model can need
more steps.

## The repository's models

[test_xla_architectures.py](../tests/test_xla_architectures.py) compiles each Lemma model of
the benchmarks against its JAX version in
[jax_architectures.py](../examples/jax_architectures.py):

| Model | As written | Why |
|---|---|---|
| linear_readout, residual_mlp, attention_pool, temporal_conv, streaming_sum_pool, mnist_mlp, lenet_mnist | proved | |
| image_resnet | refused | one `jnp.mean` over the 6x6 map divides by 36; the Lemma model divides by 6 twice, and the prover has no rule for 1/6 * 1/6 = 1/36. With two means: proved |
| transformer_encoder | refused | the proof search does not get through `jax.nn.dot_product_attention`. With the attention spelled with einsum: proved with 100 times the default search (24 s) |

Both refusals are false negatives of the proof search: the two compute the same reals. Each
proof takes under a second except the last. `jax.nn.dot_product_attention` is read
correctly (it is checked against XLA in test_stablehlo.py), but the encoder written with it
was not proved within 13 minutes at 100 times the default search. That is a limit of the
proof search, not a reading that is wrong.

JAX lowers some functions differently per platform, and the proof is about the text lowered
for the platform that runs it. On a GPU `jax.nn.sigmoid` (and so `jax.nn.silu`) branches on the
sign of its input, a comparison of numbers, which the reader refuses.

The JAX Qwen and Granite decoders in [jax_decoder.py](../examples/jax_decoder.py) are not
tried. Their rotary step joins two halves of a vector with `jnp.concatenate`, which the reader
refuses for numbers.
