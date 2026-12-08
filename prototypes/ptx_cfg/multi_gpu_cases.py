"""CUDA modules on 2 GPUs, their sharded programs (shard_map convention, u0 the rank) and
one-device references, for multi_gpu.py. Every module is synchronized by the host between
launches: no `.sys` flag, fence or spin-wait in any kernel.

Layouts. A sharded tensor is split along its leading axis into one contiguous block per
rank. Weights are stored so that Megatron's split is along that axis: the column-parallel
W1 as PyTorch stores a Linear's weight, (out, in) = (F, D), so rank u holds hidden units
u * F / 2 .. on its own; the row-parallel W2 as (F, N), rank u holding the same hidden
units' rows. Target 1's activations come in feature-major, hT (F, M), split the same way.
A rank's own intermediate (`h`, `part`) and every rank's copy of the result (`y`) have
the rank u0 as their leading axis.
"""
from dataclasses import dataclass
from typing import Callable

from lemma.core import Add, Def, Fn, IBin, IConst, IVar, Input, Mul, Program, Read, Sum

U = IVar("u0")
RANKS = 2


def _at(u, block, k):
    """Element k of rank u's block of `block` elements: u * block + k."""
    return IBin("+", IBin("*", u, IConst(block)), k)


def _peer():
    return IBin("%", IBin("+", U, IConst(1)), IConst(RANKS))


@dataclass
class Module:
    name: str
    source: str
    spec: Callable[[], Program]          # the sharded program (what each rank computes)
    reference: Callable[[], Program]     # the one-device Lemma program


# --- Target 1: the second half of a Megatron row-parallel MLP ----------------------------
#
# Rank u holds its hidden units' activations hT[u * F/2 + k, i] and W2's rows for them.
# Launch 1 (each rank): the partial product part[u] = h_u @ W2_u. Launch 2 (each rank, after
# the host synchronized): y = local partial + the peer rank's partial, read over the peer
# pointer.

T1 = dict(M=4, F=8192, N=4096)


def row_parallel_source(M=T1["M"], F=T1["F"], N=T1["N"], *, peer_rank="(u0+1)%2", add_peer=True,
                        peer_line=True):
    Fl = F // RANKS
    total = f"part[j] + peer[j]" if add_peer else "part[j]"
    peer = f"// lemma: peer peer part rank {peer_rank}\n" if peer_line else ""
    return f"""// lemma: ranks {RANKS}
// lemma: sharded hT
// lemma: sharded w2
// lemma: sharded part
// lemma: sharded y
{peer}// lemma: launch row_partial grid {M * N // 256} block 256
// lemma: launch allreduce_add grid {M * N // 256} block 256
extern "C" __global__ void row_partial(float* part, const float* hT, const float* w2) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * N}) return;
  int i = j / {N}, n = j % {N};
  float acc = 0.0f;
  for (int k = 0; k < {Fl}; ++k) acc += hT[k * {M} + i] * w2[k * {N} + n];
  part[j] = acc;
}}
extern "C" __global__ void allreduce_add(float* y, const float* part, const float* peer) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * N}) return;
  y[j] = {total};
}}
"""


def row_parallel_spec(M=T1["M"], F=T1["F"], N=T1["N"], *, psum=True):
    Fl = F // RANKS
    i, n, k, v = IVar("i"), IVar("n"), IVar("k"), IVar("v")
    part = Def("part", ("u0", "i", "n"), (RANKS, M, N),
               Sum("k", Fl, Mul(Read("hT", (_at(U, Fl, k), i)), Read("w2", (_at(U, Fl, k), n)))))
    # psum: the sum over the ranks' partials, on every rank
    y = Def("y", ("u0", "i", "n"), (RANKS, M, N),
            Sum("v", RANKS, Read("part", (v, i, n))) if psum else Read("part", (U, i, n)))
    return Program([Input("hT", (F, M)), Input("w2", (F, N))], [part, y], ["y"])


def row_parallel_reference(M=T1["M"], F=T1["F"], N=T1["N"]):
    i, n, f = IVar("i"), IVar("n"), IVar("f")
    y = Def("y", ("i", "n"), (M, N), Sum("f", F, Mul(Read("hT", (f, i)), Read("w2", (f, n)))))
    return Program([Input("hT", (F, M)), Input("w2", (F, N))], [y], ["y"])


# --- Target 2: a 2-rank all-reduce on a Llama-8B MLP shape, 4096 -> 14336 -> 4096 -------
#
# x (M, 4096) on both ranks. Launch 1: the column-parallel up projection, h_u =
# relu(x @ W1_u^T) over rank u's 7168 hidden units. Launch 2: the row-parallel down
# projection's partial, part_u = h_u @ W2_u. Launch 3: the all-reduce, y = part_u + part
# of the peer. (Llama's gate is SwiGLU; this MLP has ReLU, whose PTX the gate reads exactly:
# see MULTI_GPU_REPORT.md.)

T2 = dict(M=4, D=4096, F=14336, N=4096)


def llama_mlp_source(M=T2["M"], D=T2["D"], F=T2["F"], N=T2["N"], *, peer_rank="(u0+1)%2", add_peer=True):
    Fl = F // RANKS
    total = "part[j] + peer[j]" if add_peer else "part[j]"
    return f"""// lemma: ranks {RANKS}
// lemma: sharded w1
// lemma: sharded w2
// lemma: sharded h
// lemma: sharded part
// lemma: sharded y
// lemma: peer peer part rank {peer_rank}
// lemma: launch up_proj grid {M * Fl // 256} block 256
// lemma: launch down_proj grid {M * N // 256} block 256
// lemma: launch allreduce_add grid {M * N // 256} block 256
extern "C" __global__ void up_proj(float* h, const float* x, const float* w1) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * Fl}) return;
  int i = j / {Fl}, k = j % {Fl};
  float acc = 0.0f;
  for (int d = 0; d < {D}; ++d) acc += x[i * {D} + d] * w1[k * {D} + d];
  h[j] = fmaxf(acc, 0.0f);
}}
extern "C" __global__ void down_proj(float* part, const float* h, const float* w2) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * N}) return;
  int i = j / {N}, n = j % {N};
  float acc = 0.0f;
  for (int k = 0; k < {Fl}; ++k) acc += h[i * {Fl} + k] * w2[k * {N} + n];
  part[j] = acc;
}}
extern "C" __global__ void allreduce_add(float* y, const float* part, const float* peer) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * N}) return;
  y[j] = {total};
}}
"""


def _mlp_inputs(M, D, F, N):
    return [Input("x", (M, D)), Input("w1", (F, D)), Input("w2", (F, N))]


def llama_mlp_spec(M=T2["M"], D=T2["D"], F=T2["F"], N=T2["N"], *, ranks_summed=RANKS):
    Fl = F // RANKS
    i, n, k, d, v = (IVar(c) for c in "inkdv")
    h = Def("h", ("u0", "i", "k"), (RANKS, M, Fl),
            Fn("relu", Sum("d", D, Mul(Read("x", (i, d)), Read("w1", (_at(U, Fl, k), d))))))
    part = Def("part", ("u0", "i", "n"), (RANKS, M, N),
               Sum("k", Fl, Mul(Read("h", (U, i, k)), Read("w2", (_at(U, Fl, k), n)))))
    y = Def("y", ("u0", "i", "n"), (RANKS, M, N),
            Sum("v", ranks_summed, Read("part", (v, i, n))) if ranks_summed > 1 else Read("part", (U, i, n)))
    return Program(_mlp_inputs(M, D, F, N), [h, part, y], ["y"])


def llama_mlp_reference(M=T2["M"], D=T2["D"], F=T2["F"], N=T2["N"]):
    i, n, f, d = (IVar(c) for c in "infd")
    y = Def("y", ("i", "n"), (M, N),
            Sum("f", F, Mul(Fn("relu", Sum("d", D, Mul(Read("x", (i, d)), Read("w1", (f, d))))),
                            Read("w2", (f, n)))))
    return Program(_mlp_inputs(M, D, F, N), [y], ["y"])


TARGETS = [
    Module("megatron_row_parallel", row_parallel_source(), row_parallel_spec, row_parallel_reference),
    Module("llama8b_mlp_allreduce", llama_mlp_source(), llama_mlp_spec, llama_mlp_reference),
]
