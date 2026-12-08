# Several GPUs, step 1: peer memory with host synchronization

A PTX kernel may read another GPU's memory through a peer pointer (NVLink or PCIe peer
access). In this step the GPUs synchronize only on the host, between launches (CUDA
events or a device sync), so a kernel has no `.sys` flag, no fence and no spin-wait. A read
from a peer is an ordinary `ld.global` whose pointer the directives tag with the peer's
rank. Both targets below prove with Bend under `LEMMA_STRICT=1`. Nothing is checked
numerically, and no GPU is needed: NVRTC compiles the CUDA to PTX for `compute_90` (H100)
on the CPU.

## Directives

```
// lemma: ranks 2                          every launch runs on ranks u0 = 0, 1
// lemma: sharded part                     part's leading axis splits into one block per rank
// lemma: peer peer part rank (u0+1)%2     pointer parameter `peer` is the other rank's block of part
// lemma: peer x rank 1                    short form: parameter x, buffer x, rank 1
```

The grammar is in `lemma/directives.py` (`devices`, `rank_expr`). A rank is an index
expression over u0 (digits, `u0`, `+ * // %`, parentheses), checked to stay below the rank
count. A pointer to a sharded buffer with no peer line points at the launching rank's own
block. A buffer that is not sharded is replicated: one tensor, with the same values on every
rank. The single-GPU readers refuse these lines: `clang` as unknown lines, and the PTX
binder (`run_parity.bind`) explicitly.

## The device variable

u0 is the variable the shard_map reader uses for a device's mesh coordinate
(`stablehlo.define_on_devices`, [docs/xla.md](../../docs/xla.md)). The program each rank
runs is written the same way. A rank's own definition has u0 as its leading axis, and a sum
over ranks is a sum over that axis:

```
def part[u0:2, i:4, n:4096] = sum[k:4096](hT[u0 * 4096 + k, i] * w2[u0 * 4096 + k, n])
def y[u0:2, i:4, n:4096]    = sum[v:2](part[v, i, n])
```

A sharded input is a full tensor whose leading-axis blocks the ranks hold, as the reader
reads a device's block of a global array (`u0 * 4096 + k`).

## Two Bend proofs (`multi_gpu.py`)

1. **Launches = sharded program.** `vc.verify_launches(..., devices=[vc.Devices(...)])`
   verifies each launch as a single launch whose threads have one more coordinate, u0
   (`vc.device_axis`). The address of a sharded pointer is the buffer's base plus
   `rank(u0)` blocks. u0 is symbolic, so one Bend claim per store covers every rank. A peer
   load reads `part[(u0 + 1) % 2, i, n]`. The usual single-writer check runs across all
   ranks' threads. Because the host orders the launches, a launch reads what every rank's
   earlier launches stored, as a later launch reads an earlier one's proved buffer.
2. **Sharded program = one-device reference** (`multi_gpu.compose`). Each output that every
   rank holds (leading u0) is compared with the reference's output on every rank, like
   `stablehlo.widen`'s `__on_devices`. Bend then proves that the split sum is the sum.

Both proofs use the same program: the author's, with every index in `ints`' normal form
(`canonical_program`). Bend's prover does not reorder an index sum (`v0 * 4096 + v3` and
`v3 + 4096 * v0` are different to it), so `ints.to_iexpr` writes a term in u0 first, var
before stride (`u0 * 4096 + (8 * m + 1)`). This matches how a spec writes a rank's block and
how a peeled sum substitutes its index. Indices without u0 print as before.

## Results (NVRTC 13.5, `compute_90`, Bend 2.0.40, `LEMMA_STRICT=1`)

`python -m pytest test_multi_gpu.py`: 15 tests, about 3 minutes on CPU.

| kernel module | launches (Bend claims per launch) | composition | time |
|---|---|---|---|
| Target 1, Megatron row-parallel second half: `row_partial` (part = hᵤ W2ᵤ, M=4, F=8192, N=4096), then `allreduce_add` (y = part + peer) | proved (3, 1) | proved (1) | 13 s |
| Target 2, Llama-8B MLP 4096 → 14336 → 4096, 2 ranks: `up_proj` (h = relu(x W1ᵤᵀ)), `down_proj` (part = hᵤ W2ᵤ), `allreduce_add` | proved (3, 3, 1) | proved (1) | 40 s |

The three claims of a loop launch are its loop entry, its step and its store.

Refused (each by Bend unless noted):

| negative | refused by | reason |
|---|---|---|
| T1, peer pointer at its own rank (`rank u0`): 2·part[u0] | launch 2 claim | `store_0: bend rejected` |
| T1, peer pointer at a fixed rank (`rank 1`): right on rank 0, part[1]+part[1] on rank 1 | launch 2 claim | `store_0: bend rejected` |
| T2, peer pointer at its own rank | launch 3 claim | `store_0: bend rejected` |
| T1, kernel drops the peer's partial (y = part) | launch 2 claim | `store_0: bend rejected` |
| T1, kernel and sharded program both drop the peer (y[u0] = part[u0]): launches prove | composition | `bend rejected the proof of eq_y` |
| T2, the same at the Llama shape | composition | `bend rejected the proof of eq_y` |
| one launch stores its partial and reads the peer's (no host sync between them) | VC (before Bend) | `part is read and written by the kernel` |
| output not sharded: every rank writes one tensor | VC | `16384 written twice` (duplicate writers) |

## Trusted, beyond the single-GPU gate

* The directives: which rank each pointer points at, that a replicated buffer holds the same
  values on every rank, and that the host waits for every rank to finish a launch before any
  rank starts the next.
* Coherence of a peer load after that host synchronization: an `ld.global` through a peer
  pointer returns what the peer's earlier, completed launch stored. CUDA guarantees this once
  the stream or event has synchronized and the next launch starts. In both targets, NVRTC
  emits only `ld.global.f32` and `st.global.f32` for these accesses, with no `.sys`,
  `fence` or `atom` (checked on the `.target sm_90` PTX).
* `ints`' normal form of the sharded program's indices: commutativity and associativity of
  index `+` and `*`. Both Bend proofs are about the normalized program, so nothing relies on
  the author's form being equal to it.

## Choices and limits of this step

* A sharded buffer must be split along its leading axis into contiguous blocks. Megatron's
  column-parallel W1 is therefore stored as PyTorch stores a Linear weight, (out, in) =
  (F, D), and the row-parallel W2 as (F, N). A shard that is a strided slice of the full
  tensor (W1 as (D, F) split by columns) would need an address map that is not
  base + offset. Target 1's activations arrive feature-major, hT (F, M), for the same
  reason.
* Llama's MLP gate is SwiGLU. Target 2 uses ReLU at Llama's shape, because `expf`
  compiles to `ex2.approx` plus bit tricks, which the gate cannot yet read as exp
  (README: `expf`).
* Scratch buffers, in-place updates and `// lemma: shape` lines are refused in a module on
  several GPUs.
* The proposer (`infer_loops`) assumes 4-byte elements for a rank's block offset. A buffer
  of another width gets no proposal, which leads to a refusal, never to a wrong proof.

## Open questions (out of scope: step 2 and later)

1. **Flags inside a kernel.** These are `st.release.sys` / `st.relaxed.sys` +
   `fence.sc.sys` on the writer and `ld.acquire.sys` on the reader. A proof needs the
   PTX memory model's release/acquire at system scope across two GPUs, over NVLink and
   PCIe. Which subset of the PTX memory model should the VC state, and how does a
   flag's acquire become the "earlier launch" relation that peer loads use here?
2. **Spin-waits.** A `ld.acquire.sys` loop until a flag reaches a value is a loop with no
   trip count. Its proof is a liveness argument (the peer eventually stores the flag) plus a
   safety one (after the loop exits, the data is visible). The cutpoint verifier proves only
   loops with a known trip count. A wait needs a different kind of cutpoint: an invariant
   that holds on every trip and an exit condition taken from the flag.
3. **Generation counters and reuse.** Real all-reduces (NCCL's LL/LL128, the
   one-shot/two-shot kernels in TensorRT-LLM and vLLM) reuse flag buffers across calls with
   epoch counters. Proving that one call does not read a flag value left over from an
   earlier call is a claim about many launches, not one.
4. **More than 2 ranks and other rings.** The binder and the device axis are for N ranks,
   and `(u0+k)%N` ranks are read. Only 2-rank sums are proved here. An N-term rotated sum
   needs `Lem.sum_rot`-style proof search on the PTX side, as the shard_map reader does for
   ppermute rings.
5. **Peer stores.** A store through a peer pointer ("push" all-reduce) passes the
   single-writer check across ranks, but no target exercises it yet.
6. **Replicated inputs.** Equal copies on every rank are trusted. A broadcast launch could
   prove them instead.
