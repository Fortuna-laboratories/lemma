# Several GPUs

This is the design for proving CUDA that runs on several GPUs equal to a one-device Lemma
spec, and how far it has got. The spec and the reader are in (steps 1 and 2 at the end): the
MLP half of the layer, split over ranks with its all-reduce in CUDA, is read and proved. The
prover's cuts over ranks, the rest of the layer and the launcher are the later steps; nothing
runs on several GPUs yet.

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

Everything is CUDA, the communication included: an all-reduce is a kernel that reads the
other ranks' partials where they are, through peer pointers (NVLink or PCIe), and Lemma reads
and proves it like any kernel. No collective library is trusted.

## A candidate on several GPUs

One CUDA file holds the kernels that every rank runs and says, in `// lemma:` lines, how the
ranks hold the tensors and which memory of other ranks a kernel reads. The MLP half of the
layer on two ranks, for 4 rows (all kernel bodies but the all-reduce left out):

```c
// lemma: ranks tp 2
// lemma: split w_gate 0 tp            rank u holds rows 7168u .. 7168u + 7167 of (14336, 4096)
// lemma: split w_up 0 tp
// lemma: split w_down 1 tp            rank u holds columns 7168u .. 7168u + 7167 of (4096, 14336)
// lemma: peers parts part tp          parts[v] is `part` on the rank whose tp coordinate is v
// lemma: launch rms grid 64 block 256          every rank: z = rms_norm(x) * ln2
// lemma: launch gate_up grid 112 block 256     every rank: its 7168 hidden features
// lemma: launch down grid 64 block 256         every rank: part, its share of the down projection
// lemma: launch reduce grid 64 block 256       every rank: ret = x + the parts of all ranks

__global__ void reduce(float* ret, const float* x, const float* const* parts) {
    int p = blockIdx.x * 256 + threadIdx.x;
    float s = 0.0f;
    for (int v = 0; v < 2; v++) s += parts[v][p];
    ret[p] = x[p] + s;
}
```

| Line | Meaning |
|---|---|
| `ranks AXIS N [AXIS N]` | The ranks form a mesh of one or two axes (`ranks dp 2 tp 4`). A rank's coordinates are u0, u1. |
| `split NAME AXIS MESHAXIS` | Input or output NAME is held, on rank u, as block u along axis AXIS (`size / ranks` elements along it). An input not split is whole on every rank. |
| `rank NAME [MESHAXIS]` | The kernel parameter `int NAME` is the rank's coordinate (along MESHAXIS on a mesh of two axes). |
| `peer NAME BUFFER AXIS=EXPR ...` | The kernel parameter `const float* NAME` points at BUFFER on another rank: its coordinate along AXIS is EXPR (digits, mesh axis names for this rank's coordinates, `+ * / %`), along the axes not named this rank's. |
| `peers NAME BUFFER MESHAXIS` | The kernel parameter `const float* const* NAME` is a table: `NAME[v]` points at BUFFER on the rank whose coordinate along MESHAXIS is v. |
| `block NAME AXIS MESHAXIS` | A hint for the proof, on memory a launch writes: rank u's NAME is block u along AXIS of the spec's tensor NAME. It changes nothing in the reading (below). |

A reduce-scatter is the same kernel where each rank adds only its own block of the partials;
an all-gather copies the other ranks' blocks. Peer memory is read, never written.

## How it is read

- **One reading for every rank.** A launch is read once for a thread on a rank u, a variable
  below the rank count, as it is read once for a thread at position g. Everything the
  single-GPU reader does inside a launch is unchanged ([kernels.py](../lemma/kernels.py)).
- **Buffers.** A buffer exists on every rank.
  - An input that is not split is the spec's tensor on every rank.
  - On rank u, element i of a split input is the spec's input at u·b + i along the split
    axis (b is the block length). Loads are checked against the rank's own block, not the
    whole tensor.
  - Memory a launch writes is the rank's own: a tensor with the rank's coordinates as its
    leading axes where its value depends on them (`part[u, t, n]`), without them where it
    does not.
  - A split output is put together from the ranks' blocks, and every element has one
    writer. An output that is not split is held by every rank, and the claim is about every
    rank's copy (below).
- **Peer reads.** Element i of `parts[v]` is `part[v, i]`, rank v's memory, the same
  tensor the rank's own launches wrote there (every rank runs the same launches, so every
  rank's memory has the same layout). A peer line names a rank that exists for every rank;
  a table is read only at positions below its rank count. A launch that reads another
  rank's copy of a buffer does not write that buffer, in any phase.
- **Order.** The lines give the order on every rank. The launcher has every rank finish the
  launches before one that reads peer memory before any rank starts it, and every rank
  finish it before the next one starts. A launch then reads what the launches before it
  wrote, on its own rank and on the others.
- **The rank in code.** `int r` declared with `rank` is the variable u. Index arithmetic
  with it is read like any index. A branch on it is refused.
- **Decode.** A key/value cache split along its heads axis is updated in place on every
  rank (`// lemma: update`): rank u writes its heads of the row at `position` into its own
  block, and the cache put together from the blocks is the spec's.

## What is proved

The claim is the usual one, read over ranks: Bend derives that every output of the
candidate equals the spec's. For an output that is not split, the candidate's value on rank
u is one more output, `out__on_devices[u, ...]`, and the spec gets its own equation for it
at every u (`devices.widen`, which both readers of programs over several devices use). u is
a variable, so the claim holds for every rank, not for rank 0 alone.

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

The CUDA reader gives exactly this form. [test_multi_gpu.py](../tests/test_multi_gpu.py) has
the MLP half of the layer (RMSNorm, gate and up, down, the all-reduce through a table of peer
pointers, the residual) as one thread per element, and at Llama-3-8B's size (4 rows) Bend
derives the claim on 1, 2 and 4 ranks and on a 2 x 2 mesh (dp splitting the rows), in about
0.5 s each. So does the same program with w_gate whole on every rank and each rank picking its
rows by its `rank` parameter, and, at a toy size, an RMSNorm through `__shared__` memory and a
barrier. The five wrong programs of step 2 below are refused by Bend (0.4 s each), and the
reader refuses the rest. The same test checks, at a toy size, that the reading is what the
CUDA computes: every rank's launches run on one GPU with memory of their own, and the
program read gives the same numbers.

An all-reduce written with one pointer per rank, `x[p] + (p0[p] + p1[p])`, or with pointers
to the next ranks, is read as what it computes, but the prover does not join the ranks' sums
into one (not even at a toy size), where it does join one sum over the ranks; nor does it when
the neighbour's partial is first copied into the rank's own memory. That is a false
negative, kept as an expected failure; the loop over a table is the form that proves.

A layer is proved in pieces. Memory named after a tensor of the spec is a cut, a tensor both
programs have, so that each kernel is proved against the spec's equation for it. On several
ranks such memory is one of two kinds:

- a copy every rank holds of the spec's tensor (after an all-reduce): `X[u, i] = X[i]` for
  every u;
- rank u's block of it (a column-parallel projection's heads): `X[u, i] = X[u·b + i]`,
  named by a `block` line.

A partial sum is no tensor of the spec, and it is folded into the all-reduce that adds it.
Cuts only split the proof; the claim is about the outputs. A `block` line therefore changes
nothing in what is read, unlike `split`, which says where the launcher puts an input and is
trusted. A wrong cut makes Bend reject the proof, never accept a wrong program.

## What is trusted

On top of what [verification-boundaries.md](verification-boundaries.md) lists for one GPU:

- **Placement.** The launcher puts block u of a split input on rank u and the whole of an
  input that is not split on every rank. It puts a split output together from the ranks'
  blocks in rank order, and takes an output that is not split from rank 0 (the proof covers
  every rank's copy).
- **The launcher.** Every rank runs the same launches in the order of the lines, and rank u
  is passed u for a `rank` parameter. A peer pointer is the named rank's buffer, and entry v
  of a table is rank v's. Around a launch that reads peer memory, the host synchronizes the
  ranks as above.
- **Peer memory.** After that synchronization, a load through a peer pointer returns what
  the other rank's earlier launches stored (CUDA's peer access, over NVLink or PCIe). The
  kernels hold no flags and no spin-waits; the host does the waiting.
- **The reader's new lines** in [clang.py](../lemma/clang.py) and [kernels.py](../lemma/kernels.py), about
  300 of them.

## What is refused

Each of these has a test, in the step that adds what it needs:

| Wrong program | Refused by | Step |
|---|---|---|
| No all-reduce after o_proj or down_proj | Bend: the output depends on the rank | 2 |
| The all-reduce after the residual add (x counted once per rank) | Bend | 2 |
| The all-reduce over dp instead of tp, on a dp × tp mesh | Bend | 2 |
| A rank's partial scaled by the rank count instead of summed | Bend | 2 |
| A shard offset off by one that leaves the rank's block | the reader (bounds per rank) | 2 |
| Another rank's block of a weight every rank holds whole (an offset off by one block) | Bend | 2 |
| Peer memory read by the launch that writes it, or a peer outside the mesh | the reader | 2 |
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
2. The reader: ranks, split buffers, the rank parameter, peer pointers and tables, on meshes
   of one and two axes. Proved: the MLP half at Llama-3-8B's size on 1, 2 and 4 ranks and a
   2 x 2 mesh, with its all-reduce in CUDA. Done.
3. Cuts over ranks in the prover, then the attention half: column-parallel QKV, grouped
   queries, rotary embedding, causal attention and the row-parallel o_proj.
4. The whole layer over a prompt, on 2 and 4 ranks, with sequence parallelism.
5. Decode with the key/value cache split by heads.
6. The launcher on several GPUs: kernels through Lemma's runtime on each GPU, peer access
   enabled, the host synchronizing the ranks around peer reads; run on two H100s.
7. The LLM picks the sharding: `lm.compile(fn, ranks=n)` asks for the kernels and the lines
   above, and the proof decides.

The kernels in steps 2 to 5 are written by hand and say so; in step 7 the LLM writes them.
Later, for speed, a kernel may wait for its peers itself (flags written with release and read
with acquire at system scope, as fast all-reduce kernels do) instead of the host; reading that
needs the GPU's memory model across devices, which this design leaves out.
