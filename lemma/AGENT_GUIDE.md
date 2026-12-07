# Using Lemma from a coding agent

Lemma proves a CUDA kernel equal to a Python function, over real numbers, with Bend. These
commands let any agent (Claude Code, Codex, ...) write the CUDA itself and ask Lemma whether
it is proved. Lemma calls no LLM here and does not compile, run or time anything on the GPU:
time kernels in your own harness.

## 1. Write the function in Lemma

Lemma's surface is PyTorch-style. Write the function, compile it, and call it once at the
shapes you care about. The call is what produces the spec.

```python
# scores.py
import lemma as lm
import lemma.nn.functional as F

@lm.compile                 # no model: Lemma never asks pi, your agent writes the CUDA
def scores(x, w):
    return F.softmax(x @ w, -1)

scores(lm.rand(16, 64), lm.rand(64, 32))
```

Tracing runs the function once with these inputs on the CPU, so keep them small. Use the
shapes the CUDA must handle, because the spec and the proof are for those shapes. Functions
that keep Python loops are read once for all iterations where Lemma can. Otherwise they are
listed as "control flow" with no spec to prove against. Compile those with `loops=False`.

## 2. Read the spec

```bash
lemma spec scores.py                   # every kernel the script traces
lemma spec scores.py --kernel scores   # print one spec and stop the script there
```

Each kernel is `NAME-HASH`, where HASH is the sha256 of its spec. Its directory is
`.lemma/NAME-HASH/`, next to the file that defines the function, and holds `spec.lm`. A spec
is a list of tensor equations:

```
input w: real[64,32]
input x: real[16,64]
def t0[v0:16, v1:32] = sum[v2:64](x[v0, v2] * w[v2, v1])
def t1[v0:16, v1:1] = max[v2:32](init=t0[v0, 0], t0[v0, v2])
...
def ret[v0:16, v1:32] = t3[v0, v1] / t4[v0, 0]
output ret
```

Your CUDA must compute every `output` from the `input`s. `lemma rules` prints the CUDA Lemma
can read back and the rewrites its proof follows (fusion, tiles in shared memory, split
sums, float4 reads, carried loops, ...). Read it before writing the kernel. A private buffer
that holds one of the spec's tensors should take that tensor's name and shape, because the
proof splits there.

There are two forms. In the plainest, each kernel is named after the buffer it writes, stores
it as `out[i]` with one thread per element, and names its other parameters after the
buffers it reads:

```cuda
__global__ void ret(float* out, const float* x, const float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3) return;
    out[i] = y[i] + x[i];
}
```

CUDA that states its own launches (`// lemma: launch ...` lines) is read with clang instead.
There every parameter is named after the buffer it is bound to: a spec input, a spec
output, or private memory. Use this form for several kernels, shared memory or blocks.
In this form a buffer or a value may also be `__half` or `__nv_bfloat16`
(`#include <cuda_fp16.h>` and `<cuda_bf16.h>` are allowed): every floating type is read as
the same reals, and `__half2float`, `__float2half`, `__hadd`, `__hmul`, `hexp` and the like
as the float operations they round. An index buffer may hold `signed char`, `unsigned char`,
`short` or `unsigned short` elements when they hold every index below its bound. Lemma's own
launcher still runs only float and int buffers.

## 3. Prove your CUDA

```bash
lemma verify scores.py scores.cu --kernel scores
```

The exit code is 0 when the CUDA is proved, 1 when it is refused, and 2 when nothing could be
decided (Bend missing, no such kernel, the script failed). `verify` traces the script again
each time, so the proof is always against the spec the Python gives now. It never uses a
file in `.lemma/` as the spec.

After a refusal the output gives the stage (`front-end`: the CUDA could not be read back;
`prove`: Bend refused an equation, shown as the spec's side and yours; `claim`: the
equations were checked but the claim that the programs are equal was not derived). The
kernel directory then also holds `candidate.lm` (your CUDA as read back), `LAWS.bend` and
`PROOF.skeleton.bend`.

`--save` copies a proved file to `.lemma/NAME-HASH/candidate.cu`. A normal run of the script
proves it again and runs it. pi is never asked, and need not be installed.

Arguments after `--` are passed to the script: `lemma verify run.py k.cu -- --layers 2`.

## 4. When you think the verifier is wrong

A refusal can be a false negative: the CUDA is equal to the spec, but the automatic prover
cannot follow the rewrite. There are three ways forward.

1. Rewrite the CUDA closer to the spec: keep each sum as one loop, and name private buffers
   after spec tensors.
2. Write the proof yourself. Copy `PROOF.skeleton.bend` to `PROOF.bend` in the kernel
   directory and fill it in. `lemma verify` replays it through Bend against a claim it
   regenerates itself.
3. Teach the prover:

   ```bash
   lemma prover init                       # copies the 9 editable prover files to .lemma/prover/
   # edit .lemma/prover/*.py or .lemma/prover/bend/{Lemmas,LoopLemmas}.bend
   lemma verify scores.py scores.cu --prover .lemma/prover
   lemma prover diff                       # the change as a patch against Lemma
   ```

   The overlay is used only with `--prover` or `LEMMA_PROVER_DIR`, and never just because
   the directory exists. Its Python runs in a separate process that returns proof text
   only. Lemma builds the claim itself, screens the Bend it gets back, and runs Bend. An
   edit can therefore make a proof fail, but it cannot make a wrong kernel pass. If the
   edit is general, `lemma prover diff` is a Tier 1 pull request (see CONTRIBUTING.md).

## Other commands

- `lemma doctor` lists which outside tools are found: Bend proves, libclang reads CUDA, and
  cupy runs kernels.
- `lemma rules` prints the CUDA subset and the rewrites the proof follows.
- `lemma guide` prints this file.
- `lemma python run.py ARGS python fast_run.py ARGS` (each command quoted or not;
  `lemma equiv --fn NAME ...` for one function) runs both commands unchanged and proves each
  function the second compiles with JAX equal to the first's.
- `lemma equiv REF.py CAND.py` (or `FILE.py:FN`, with `--input x=f32[8,128] ...` or a dict
  `INPUTS = {name: shape}` in the reference file) proves two JAX functions
  compute the same reals at those shapes, with no Lemma function: both are lowered with
  jax.jit and read by the StableHLO reader (docs/xla.md). Exit 0 proved, 1 refused, 2 when
  the reference cannot be read. Index arguments are `ids=i32[16]<BOUND`.
