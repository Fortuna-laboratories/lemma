"""Multi-GPU step 2 (MULTI_GPU_STEP2.md): one fused launch on 2 ranks that synchronizes
inside the kernel through a flag per thread. Thread t of rank u0 computes its partial,
stores it, raises its flag (a release at system scope), waits for the same thread's flag
on the peer rank (an acquire at system scope, in a spin-wait), and adds the peer's partial,
read through the peer pointer.

The flag accesses are inline asm with "memory" clobbers, as vLLM's custom all-reduce
writes them. Each variant below changes one thing, for the negatives.

Layouts as Target 1 of step 1 (multi_gpu_cases.py): hT (F, M) and w2 (F, N), both split
along their leading axis, rank u holding hidden units u * F/2 .. .
"""
from lemma.core import Def, IVar, Input, Mul, Program, Read, Sum

from multi_gpu_cases import RANKS, U, _at

SMALL = dict(M=2, F=64, N=64)

_ASM = r"""
__device__ __forceinline__ void st_release(unsigned* f, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(f), "r"(v) : "memory"); }
__device__ __forceinline__ void st_release_gpu(unsigned* f, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(f), "r"(v) : "memory"); }
__device__ __forceinline__ void st_relaxed(unsigned* f, unsigned v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(f), "r"(v) : "memory"); }
__device__ __forceinline__ void fence_acq_rel(void) {
  asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_acq_rel_gpu(void) {
  asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
__device__ __forceinline__ unsigned ld_acquire(const unsigned* f) {
  unsigned r; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(f) : "memory");
  return r; }
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* f) {
  unsigned r; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(f) : "memory");
  return r; }
"""

# The writer's flag release, after `part[j] = acc;` (or before it: "early").
WRITERS = {
    "release": "  part[j] = acc;\n  st_release(flag + j, 1u);\n",
    "fence": "  part[j] = acc;\n  fence_acq_rel();\n  st_relaxed(flag + j, 1u);\n",
    "early": "  st_release(flag + j, 1u);\n  part[j] = acc;\n",
    "plain": "  part[j] = acc;\n  flag[j] = 1u;\n",
    "gpu": "  part[j] = acc;\n  st_release_gpu(flag + j, 1u);\n",
    "fence_gpu": "  part[j] = acc;\n  fence_acq_rel_gpu();\n  st_relaxed(flag + j, 1u);\n",
}

# The reader's wait for the peer's flag, then the read of the peer's partial.
READERS = {
    "acquire": "  while (ld_acquire(flag_peer + j) != 1u) {}\n  float p = peer[j];\n",
    "first": "  unsigned r = ld_acquire(flag_peer + j);\n  while (r != 1u) r = ld_acquire(flag_peer + j);\n"
             "  float p = peer[j];\n",
    "volatile": "  while (*(volatile const unsigned*)(flag_peer + j) != 1u) {}\n  float p = peer[j];\n",
    "plain": "  while (flag_peer[j] != 1u) {}\n  float p = peer[j];\n",
    "own": "  while (ld_acquire(flag + j) != 1u) {}\n  float p = peer[j];\n",
    "early": "  float p = peer[j];\n  while (ld_acquire(flag_peer + j) != 1u) {}\n",
    "gpu": "  while (ld_acquire_gpu(flag_peer + j) != 1u) {}\n  float p = peer[j];\n",
}


def fused_source(M=SMALL["M"], F=SMALL["F"], N=SMALL["N"], *, writer="release", reader="acquire",
                 add_peer=True, restrict=False, unroll=True, flag_rank="(u0+1)%2", epoch=None):
    """`epoch`: None (the host resets the flags before every call, the value is 1), "epoch"
    (`epoch e`, the value is the parameter e) or "literal" (`epoch e`, the value still 1)."""
    Fl = F // RANKS
    total = "acc + p" if add_peer else "acc"
    peer = "const float* __restrict__ peer" if restrict else "const float* peer"
    pragma = "" if unroll else "#pragma unroll 1\n  "
    value = "e" if epoch == "epoch" else "1u"
    epoch_line, epoch_param = (" epoch e", ", unsigned e") if epoch else ("", "")
    return f"""// lemma: ranks {RANKS}
// lemma: sharded hT
// lemma: sharded w2
// lemma: sharded part
// lemma: sharded y
// lemma: peer peer part rank (u0+1)%2
// lemma: flag flag {M * N} init 0{epoch_line}
// lemma: peer flag_peer flag rank {flag_rank}
// lemma: launch fused grid 1 block {M * N}
{_ASM}
extern "C" __global__ void fused(float* y, float* part, {peer}, unsigned* flag, const unsigned* flag_peer,
                                 const float* hT, const float* w2{epoch_param}) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * N}) return;
  int i = j / {N}, n = j % {N};
  float acc = 0.0f;
  {pragma}for (int k = 0; k < {Fl}; ++k) acc += hT[k * {M} + i] * w2[k * {N} + n];
{WRITERS[writer].replace("1u", value)}{READERS[reader].replace("1u", value)}  y[j] = {total};
}}
"""


def fused_spec(M=SMALL["M"], F=SMALL["F"], N=SMALL["N"]):
    Fl = F // RANKS
    i, n, k, v = IVar("i"), IVar("n"), IVar("k"), IVar("v")
    part = Def("part", ("u0", "i", "n"), (RANKS, M, N),
               Sum("k", Fl, Mul(Read("hT", (_at(U, Fl, k), i)), Read("w2", (_at(U, Fl, k), n)))))
    y = Def("y", ("u0", "i", "n"), (RANKS, M, N), Sum("v", RANKS, Read("part", (v, i, n))))
    return Program([Input("hT", (F, M)), Input("w2", (F, N))], [part, y], ["y"])


def fused_reference(M=SMALL["M"], F=SMALL["F"], N=SMALL["N"]):
    i, n, f = IVar("i"), IVar("n"), IVar("f")
    y = Def("y", ("i", "n"), (M, N), Sum("f", F, Mul(Read("hT", (f, i)), Read("w2", (f, n)))))
    return Program([Input("hT", (F, M)), Input("w2", (F, N))], [y], ["y"])


# --- Two calls of the fused kernel on one flag buffer --------------------------------------
#
# The fused kernel twice, `fused` then `fused2` (the same body, its own part2, y2 and peer2),
# both passed the one flag buffer. The host orders them as it orders any two launches.
# With an epoch, `// lemma: epoch e+1 for fused2` says the host passes e + 1 to fused2:
# launch 1 releases e into every flag, so launch 2's release of e + 1 is fresh, and every
# flag is at most e + 1 when the module returns. Without the epoch line, or with a literal,
# launch 2 releases a value every flag already holds: refused.

def two_calls_source(*, epoch="epoch", step=1, values=("1u", "1u")):
    """`epoch`: "epoch" (both kernels release their parameter e; the epoch line passes
    fused2 e + `step`, no line when `step` is 0), "literal" (`epoch e` declared, the
    kernels release `values`) or None (no epoch: the host resets the flags before every
    call; the kernels release `values`)."""
    one = fused_source(epoch=epoch)
    head, kernel = one.split('extern "C"', 1)
    kernel = 'extern "C"' + kernel
    if epoch != "epoch":
        kernel = kernel.replace("1u", "@VALUE@")
    second = kernel
    for a, b in [("void fused(", "void fused2("), ("float* y,", "float* y2,"), ("float* part,", "float* part2,"),
                 ("const float* peer,", "const float* peer2,"), ("part[j]", "part2[j]"), ("peer[j]", "peer2[j]"),
                 ("y[j]", "y2[j]")]:
        assert a in second, a
        second = second.replace(a, b)
    if epoch != "epoch":
        kernel, second = kernel.replace("@VALUE@", values[0]), second.replace("@VALUE@", values[1])
    lines = ("// lemma: sharded part2\n// lemma: sharded y2\n// lemma: peer peer2 part2 rank (u0+1)%2\n")
    head = head.replace("// lemma: peer flag_peer", lines + "// lemma: peer flag_peer")
    launch = f"// lemma: launch fused grid 1 block {SMALL['M'] * SMALL['N']}\n"
    assert launch in head
    head = head.replace(launch, launch + launch.replace("fused", "fused2") +
                        (f"// lemma: epoch e+{step} for fused2\n" if epoch == "epoch" and step else ""))
    return head + kernel + second


def two_calls_spec():
    p = fused_spec()
    part, y = p.defs
    i, n, v = IVar("i"), IVar("n"), IVar("v")
    part2 = Def("part2", part.vars, part.shape, part.body)
    y2 = Def("y2", y.vars, y.shape, Sum("v", RANKS, Read("part2", (v, i, n))))
    return Program(list(p.inputs), [part, y, part2, y2], ["y", "y2"])


def two_calls_reference():
    r = fused_reference()
    (y,) = r.defs
    return Program(list(r.inputs), [y, Def("y2", y.vars, y.shape, y.body)], ["y", "y2"])

# --- T3 at the Llama-8B shape: up_proj, then one fused launch ---------------------------
#
# Step 1's Target 2 (multi_gpu_cases.llama_mlp_*): x (M, 4096) on both ranks; launch 1 is
# the column-parallel up projection h_u = relu(x W1_u^T) over rank u's 7168 hidden units.
# Launch 2 replaces step 1's down_proj and allreduce_add: part = h_u W2_u, st.global part,
# release the flag, spin on the peer's flag, y = acc + the peer's part.

LLAMA = dict(M=4, D=4096, F=14336, N=4096)


def llama_fused_source(M=LLAMA["M"], D=LLAMA["D"], F=LLAMA["F"], N=LLAMA["N"], *, epoch=None, add_peer=True):
    Fl = F // RANKS
    total = "acc + p" if add_peer else "acc"
    value = "e" if epoch == "epoch" else "1u"
    epoch_line, epoch_param = (" epoch e", ", unsigned e") if epoch else ("", "")
    return f"""// lemma: ranks {RANKS}
// lemma: sharded w1
// lemma: sharded w2
// lemma: sharded h
// lemma: sharded part
// lemma: sharded y
// lemma: peer peer part rank (u0+1)%2
// lemma: flag flag {M * N} init 0{epoch_line}
// lemma: peer flag_peer flag rank (u0+1)%2
// lemma: launch up_proj grid {M * Fl // 256} block 256
// lemma: launch fused grid {M * N // 256} block 256
{_ASM}
extern "C" __global__ void up_proj(float* h, const float* x, const float* w1) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * Fl}) return;
  int i = j / {Fl}, k = j % {Fl};
  float acc = 0.0f;
  for (int d = 0; d < {D}; ++d) acc += x[i * {D} + d] * w1[k * {D} + d];
  h[j] = fmaxf(acc, 0.0f);
}}
extern "C" __global__ void fused(float* y, float* part, const float* peer, unsigned* flag, const unsigned* flag_peer,
                                 const float* h, const float* w2{epoch_param}) {{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= {M * N}) return;
  int i = j / {N}, n = j % {N};
  float acc = 0.0f;
  for (int k = 0; k < {Fl}; ++k) acc += h[i * {Fl} + k] * w2[k * {N} + n];
  part[j] = acc;
  st_release(flag + j, {value});
  while (ld_acquire(flag_peer + j) != {value}) {{}}
  float p = peer[j];
  y[j] = {total};
}}
"""
