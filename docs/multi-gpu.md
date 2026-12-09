# Several GPUs

This is the design for proving CUDA that runs on several GPUs equal to a one-device Lemma
spec. The spec is in. The reader, the prover's cuts over ranks and the launcher are the
steps listed at the end; until they land, nothing on this page runs.

The first target is one decoder layer of Llama-3-8B ([llama.py](../examples/llama.py)),
split over 2, 4 or 8 GPUs in Megatron-LM's tensor-parallel style:

- **Column-parallel** projections (Q, K, V; gate and up): every rank holds its own output
  rows of the weight and computes its own heads or hidden features. With 32 query heads over
  8 key/value heads, rank u of n holds key/value heads 8u/n ... and the 32/n query heads that
  use them, so attention needs no communication.
- **Row-parallel** projections (o_proj, down_proj): every rank holds a block of the
  contraction and computes a partial sum, and an all-reduce adds the partials.
- With **sequence parallelism**, the all-reduce becomes a reduce-scatter along the rows, and
  an all-gather brings the rows back before the next column-parallel projection.

## A candidate on several GPUs

One CUDA file holds the kernels that every rank runs and says, in `// lemma:` lines, how the
ranks hold the tensors and where they communicate. The MLP half of the layer on two ranks,
for 4 rows (kernel bodies left out):

```c
// lemma: ranks tp 2
// lemma: split w_gate 0 tp            rank u holds rows 7168u .. 7168u + 7167
// lemma: split w_up 0 tp
// lemma: split w_down 1 tp            rank u holds columns 7168u .. of (4096, 14336)
// lemma: launch norm2 grid 4 block 1024        every rank: z = rms_norm(x) * ln2
// lemma: launch gate_up grid 7168 block 128    every rank: its 7168 hidden features
// lemma: launch down grid 4096 block 128       every rank: part, its share of the sum
// lemma: all_reduce mlp_out part tp            every rank: mlp_out = part of rank 0 + part of rank 1
// lemma: launch residual grid 16 block 1024    every rank: ret = x + mlp_out
```

| Line | Meaning |
|---|---|
| `ranks AXIS N [AXIS N]` | The ranks form a mesh of one or two axes (`ranks dp 2 tp 4`). A rank's coordinates are u0, u1. |
| `split NAME AXIS MESHAXIS` | Buffer NAME holds, on rank u, block u along axis AXIS of the tensor (the split axis has `size / ranks` per rank). An input not split is whole on every rank. |
| `rank NAME [MESHAXIS]` | The kernel parameter `int NAME` is the rank's coordinate (along MESHAXIS on a mesh of two axes). |
| `all_reduce OUT IN MESHAXIS...` | On every rank, OUT holds the sum over the group of IN (the ranks that differ only along the mesh axes named). |
| `reduce_scatter OUT IN MESHAXIS` | On rank u, OUT holds block u along axis 0 of that sum. |
| `all_gather OUT IN MESHAXIS` | On every rank, OUT holds the group's INs joined along axis 0, in rank order. |
| `block NAME AXIS MESHAXIS` | A hint for the proof, on memory a launch writes: rank u's NAME is block u along AXIS of the spec's tensor NAME. It changes nothing in the reading (below). |

A collective writes a buffer of its own. `reduce_scatter` and `all_gather` work along the
first axis of the buffer's layout, because NCCL works on flat buffers in rank order:
`ncclAllGather` leaves in every rank's buffer "data from rank i at offset i*sendcount", and
after `ncclReduceScatter` "the recvbuff on rank i will contain the i-th block of the result"
(NCCL's API documentation). A kernel lays out a partial so that the axis to scatter comes
first.

## How it is read

- **One reading for every rank.** A launch is read once for a thread on a rank u, a variable
  below the rank count, as it is read once for a thread at position g. Everything the
  single-GPU reader does inside a launch is unchanged ([kernels.py](../lemma/kernels.py)).
- **Buffers.** A buffer exists on every rank.
  - An input that is not split is the spec's tensor on every rank.
  - On rank u, element i of a split input is the spec's input at u·b + i along the split
    axis (b is the block length). Loads are checked against the rank's own block, not the
    whole tensor.
  - Memory a launch writes, private to the candidate, has the rank as its leading axis
    where its value depends on the rank (`part[u, t, n]`), and not where it does not (the
    result of an all-reduce).
  - A split output is put together from the ranks' blocks, and every element has one
    writer. An output that is not split is held by every rank, and the claim is about every
    rank's copy (below).
- **Collectives** are definitions over ranks, with the meaning the shard_map reader gives
  XLA's (`stablehlo.py`):

  ```
  all_reduce       out[u, i]          = sum over v of in[v, i]
  reduce_scatter   out[u, i, ...]     = sum over v of in[v, u·b + i, ...]
  all_gather       out[u, v·b + i, ...] = in[v, i, ...]
  ```

  On a mesh of two axes, v runs over the group along the axes named; the rank's other
  coordinates are its own.
- **Order.** The lines give the order on every rank. A launch reads what the launches and
  collectives before it on its own rank wrote, as a single-GPU launch does. A collective
  reads what the launches before it wrote on every rank of its group. No kernel reads
  another rank's memory.
- **The rank in code.** `int r` declared with `rank` is the variable u. Index arithmetic
  with it is read like any index. A branch on it is refused.
- **Decode.** A key/value cache split along its heads axis is updated in place on every
  rank (`// lemma: update`): rank u writes its heads of the row at `position` into its own
  block, and the cache put together from the blocks is the spec's.

## What is proved

The claim is the usual one, read over ranks: Bend derives that every output of the
candidate equals the spec's. For an output that is not split, the candidate's value on rank
u is one more output, `out__on_devices[u, ...]`, and the spec gets its own equation for it
at every u (`stablehlo.widen`, moved to a module both readers use). u is a variable, so the
claim holds for every rank, not for rank 0 alone.

The proof is the one a tiled kernel needs, with the ranks as one more axis. The MLP's
column-parallel and row-parallel products on two ranks are

```
h[u, t, k]        = relu(sum over i < 4096 of z[t, i] · w_up[7168u + k, i])
part[u, t, n]     = sum over k < 7168 of h[u, t, k] · w_down[n, 7168u + k]
mlp_out[t, n]     = sum over v < 2 of part[v, t, n]
```

and Bend joins the two sums into one over 14336 terms. [test_rank_sums.py](../tests/test_rank_sums.py)
writes these equations by hand, as the reader is to give them, at Llama-3-8B's size: they
derive the claim in about 0.15 s on 2 and on 4 ranks. A missing all-reduce, and a partial
multiplied by the rank count instead of summed, are refused (0.4 s each). Lanes that each
add a contiguous chunk of the rank's private `h` are refused too, wrongly: with `h` an input
the same lanes prove, so the cuts below are expected to close it. The test keeps it as an
expected failure.

A layer is proved in pieces. Memory named after a tensor of the spec is a cut, a tensor both
programs have, so that each kernel is proved against the spec's equation for it. On several
ranks such memory is one of two kinds:

- a copy every rank holds of the spec's tensor (after an all-reduce): `X[u, i] = X[i]` for
  every u;
- rank u's block of it (a column-parallel projection's heads): `X[u, i] = X[u·b + i]`,
  named by a `block` line.

A partial sum is no tensor of the spec, and it is folded into the collective that adds it.
Cuts only split the proof; the claim is about the outputs. A `block` line therefore changes
nothing in what is read, unlike `split`, which says where the launcher puts an input and is
trusted. A wrong cut makes Bend reject the proof, never accept a wrong program.

## What is trusted

On top of what [verification-boundaries.md](verification-boundaries.md) lists for one GPU:

- **Placement.** The launcher puts block u of a split input on rank u and the whole of an
  input that is not split on every rank. It puts a split output together from the ranks'
  blocks in rank order, and takes an output that is not split from rank 0 (the proof covers
  every rank's copy).
- **The launcher.** Every rank runs the same launches in the order of the lines, rank u is
  passed u for a `rank` parameter, and each collective runs after the launches before it and
  before the launches after it on every rank of its group. A mesh of two axes has one NCCL
  communicator per group, and in it rank u has NCCL's rank index u (NCCL orders the blocks of
  a gather or scatter by that index, not by device).
- **NCCL's collectives**, as NCCL's documentation states them: an all-reduce gives every rank
  out[i] = in0[i] + ... + in(k-1)[i], a reduce-scatter gives rank i the i-th block of that sum,
  an all-gather gives every rank the blocks in rank order. The order in which the
  floating-point additions happen is not part of the proof, which is about the reals.
- **The reader's new lines** in [clang.py](../lemma/clang.py) and [kernels.py](../lemma/kernels.py).

## What is refused

Each of these has a test, in the step that adds what it needs:

| Wrong program | Refused by | Step |
|---|---|---|
| No all-reduce after o_proj or down_proj | Bend: the output depends on the rank | 2 |
| The all-reduce after the residual add (x counted once per rank) | Bend | 2 |
| The all-reduce over dp instead of tp, on a dp × tp mesh | Bend | 2 |
| A rank's partial scaled by the rank count instead of summed | Bend | 2 |
| A shard offset off by one that leaves the rank's block | the reader (bounds per rank) | 2 |
| A shard offset off by one inside a tensor every rank holds whole | Bend | 2 |
| Two writers to one element of a split output | the reader | 2 |
| A branch on the rank | the reader | 2 |
| Rank u computing heads u, u + n, ... while its block holds heads b·u ... | Bend | 3 |
| A query head paired with the wrong key/value head (h % 8 instead of h / 4) | Bend | 3 |
| The fused QKV weight read as [Q, K, V] blocks instead of per group | Bend | 3 |
| Rotary positions t instead of u·T/n + t on rows split over ranks | Bend | 4 |

Under Megatron's sequence parallelism, rotary embedding runs after the all-gather, on the
whole sequence. Rows stay split through it when attention itself is split by rows (context
parallelism), which is where the last case is tested.

## Megatron's layouts

[llama.py](../examples/llama.py) also takes the layer's weights the way Megatron-LM fuses
them. `linear_qkv` holds, for each key/value group, its query heads, then its key head and its
value head (`q1 q2 q3 q4 k1 v1 | q5 q6 q7 q8 k2 v2 | ...`; Megatron views it as
`[sq, b, ng, (np/ng + 2) · hn]` in `SelfAttention.get_query_key_value_tensors`).
`linear_fc1` holds the gate and then the up projection (`torch.chunk(x, 2, dim=-1)`), and each
rank keeps its own rows of both. As tensors of shape (8, 6, 128, 4096) and (2, 14336, 4096),
both are split along an ordinary axis. With more ranks than key/value heads (above 8),
Megatron gathers and slices the groups instead; that is not covered.

## Steps

1. This design and the spec: [llama.py](../examples/llama.py), prompt and decode, in Hugging
   Face's and Megatron's layouts, checked against a NumPy layer computed Hugging Face's way
   ([test_llama.py](../tests/test_llama.py)).
2. The reader: ranks, split buffers, the rank parameter and the three collectives, on meshes
   of one and two axes. Proved: the MLP half at Llama-3-8B's size on 1, 2 and 4 ranks.
3. Cuts over ranks in the prover, then the attention half: column-parallel QKV, grouped
   queries, rotary embedding, causal attention and the row-parallel o_proj.
4. The whole layer over a prompt, on 2 and 4 ranks, with sequence parallelism.
5. Decode with the key/value cache split by heads.
6. The launcher on several GPUs: kernels through Lemma's runtime, NCCL through a small
   ctypes binding (proposed; cupy's NCCL module is the alternative), run on two H100s.
7. The LLM picks the sharding: `lm.compile(fn, ranks=n)` asks for the kernels and the lines
   above, and the proof decides.

The kernels in steps 2 to 5 are written by hand and say so; in step 7 the LLM writes them.
Later, an all-reduce written in CUDA through peer pointers, after the host synchronizes the
ranks, can be proved like any kernel, which takes NCCL out of what is trusted.
