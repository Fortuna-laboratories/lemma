<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/flare-regular-dark.png">
    <img src="docs/logo/flare-regular-light.png" alt="Lemma" width="360">
  </picture>
</p>

# Lemma: A Fast and Stochastically-Compiled ML-library

**Lemma is a tiny PyTorch-style ML library. It uses an LLM as a stochastic compiler that writes optimized kernels and it formally verifies the correctness**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.svg">
    <img src="docs/speedup-light.svg" alt="Median FP32 latency for nine benchmarks on an RTX 5090, comparing Lemma, torch.compile, PyTorch eager and jax.jit. The tables below give the timings." width="640">
  </picture>
</p>


> [!CAUTION]
> This is not a production-ready ML library, it's just a proof of concept I made for fun. Consult a priest before deploying Lemma code in your datacenter


```bash
# Code to install lemma
pip install "lemma[cuda] @ git+https://github.com/Francesco215/lemma"
```

## The idea: LLMs as stochastic compilers

Compilers are cool, but if you want to sqeeze as much compute from your hardware you need to write low-level code. 

### Today we can use LLMs as stochastic compilers of write low-level code.
But how do we trust the code they write? *Formal verification!*

1. You write the python code with Lemma (it's similar to PyTorch)
2. It gets compiled twice:
    - An inefficient intermediate representation (IR)
    - A CUDA kernel (written by the LLM)
3. Pi calls `check_kernel` to verify a candidate against the IR. It can revise and check the CUDA as often as its budget allows.
4. Pi calls `submit_kernel()` to save its latest passing candidate. It can keep working and submit again. When Pi stops, Lemma verifies and installs the last explicit submission.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
    <img src="docs/pipeline-light.png" alt="Lemma lowers the Python code and the candidate CUDA to IR and checks their equivalence. After the Pi session ends, the verified submission can run on the GPU." width="890">
  </picture>
</p>

The literature calls this *translation validation*: proving that the optimized code is equivalent to the spec it was compiled from.

> [!NOTE]
> There are other translation verifiers out there such as [Volta](https://arxiv.org/abs/2511.12638), [LARK](https://arxiv.org/abs/2611.02028) and [ProofWright](https://arxiv.org/abs/2511.12294), check them out! They verify GPU kernels one at a time, each against its own spec. Lemma instead is an ML library that compiles with an LLM and formally verifies the correctness. 

# The Verifier

The verifier is the heart of this project.

In Lemma we use [Bend](https://github.com/bendlang/bend) as the programming language to formally verify the equivalence of two different scripts. Proofs are over real ($\mathbb{R}$) arithmetic, not floating point arithmetic. What stays trusted is in [docs/verification-boundaries.md](docs/verification-boundaries.md).

The verifier proves that the LLM's CUDA computes the same function as your Lemma code, for the shapes it was compiled with. Pi can check kernels and submit passing versions throughout a session. When Pi stops, Lemma installs the last explicit submission. If Pi finishes without one, compilation raises `lemma.verify.Rejected`.

### How it does it

Both sides are translated into the same small language, the **IR**. An IR program is a list of equations, one per tensor, saying what element `[i, j]` equals. There are no loops, threads or memory in it, only *what* is computed, never *how*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/ir-translation-dark.png">
    <img src="docs/ir-translation-light.png" alt="Lemma code is lowered naively to an inefficient IR. The LLM's CUDA is parsed by clang into a syntax tree, and a lifter written in Python turns the tree into an efficient IR. Bend proves the two IRs equal." width="890">
  </picture>
</p>

- **Your Lemma code** becomes IR through Lemma's own naive lowering.
- **The LLM's CUDA** is parsed by [clang](https://clang.llvm.org/), the usual C/CUDA front end. Here it compiles nothing, it only builds a syntax tree. A small *lifter* (about 1,800 lines of Python) then reads that tree and writes the IR.
- The **Bend** verifier proves that the two IRs are equal.

### What is verifiably correct

Turns out it is possible to verify the verifier!

A proof checker is only as good as its rules, so the rules themselves are proved in Bend, once, for every program and every model of the real numbers, not just for the programs we happen to try!

So:
- **No false positives.** The verifier can never prove a false statement: if it says two IRs are equal, they are.
- **False negatives are possible.** The verifier may fail to prove a statement that is true, and then it rejects a correct kernel. That can waste a good kernel, but it can never let a wrong one through.

> Over time the hope is to slowly bring the rate of false negative as close as possible to zero. This part of the development process can likely be fully automated and crowd-sourced thanks to formal verification.

Being able to verify instead of having to "trust" is quite awesome, but some other parts of the code need to be trusted

### What is trusted
Right now we have to trust that both the compilation to the IR are correct

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/trust-dark.png">
    <img src="docs/trust-light.png" alt="A chain of six boxes. Your Lemma code is assumed correct. The tracer and lowering are trusted. The Bend proof is the only proved step. The clang and lifter reading of the CUDA is trusted. The CUDA kernel is written by the LLM and only checked. NVRTC, the driver and the GPU are trusted." width="890">
  </picture>
</p>

Bend never sees the CUDA itself. It sees the equations the lifter read from it, so:

- **If the CUDA -> IR compiler makes a mistake**, for this to happen there must be a mistake in the clang compiler or in the ~1800 lines of python code lifter
- **If the Lemma -> IR compiler makes a mistake**, however this step is kept deliberately naive: each Lemma operation is written straight down as its own equation, with no optimisation and no clever rewriting, so it is short and easy to check by hand.

| Proved by Bend | Trusted: code and tools | Not covered |
|---|---|---|
| CUDA equations match the spec at every index inside each output, allowing reordered sums, fused steps and padded tiles. | Clang, the ~1,800-line CUDA lifter, translation to Bend, NVRTC, the driver, and hardware. | Floating point arithmetic rounding, Lemma's gradient rules |

### Reviewing a PR that contains Pi's CUDA

When Pi writes a kernel during `lm.compile`, the result is cached next to your file as `.lemma/<name>-<hash>/candidate.cu` (with `spec.lm`; the examples keep theirs under `examples/.lemma/`). Those files are what shows up in a PR.

- **The `candidate.cu` is untrusted.** It is exactly the text Pi submitted, not Lemma output. Reading it line by line is not how it is validated: the Bend proof is the gate. Lemma re-checks a cached candidate before running it, and a candidate it cannot lift or prove is refused and never runs.
- **The last submission lands, not the last check.** `check_kernel` only tests a snapshot. `submit_kernel()` saves the latest passing check, and when Pi stops Lemma verifies and installs the last explicit submission. With no submission, compilation raises `lemma.verify.Rejected`.
- **Proof output is regenerated.** `PROOF.auto.bend`, `LAWS.bend` and `report.txt` are git-ignored, so the PR carries the CUDA and the spec, not the proof. The session transcript (`candidate.session`, `pi-sessions/`) is also kept out of git.
- **Review the trusted code for real.** A new or changed kernel cannot make a wrong result pass, but a change to the code that reads or proves it can: the CUDA reader in [lemma/kernels.py](lemma/kernels.py) (and `clang.py`, `libclang_tree.py`), the tracer and lowering that produce the spec IR, and the Bend rules in `lemma/bend/`. The list is in [docs/verification-boundaries.md](docs/verification-boundaries.md).
- **A proof is not a performance or rounding claim.** It covers the compiled shapes over the reals. Rounding is not covered, and the numeric comparison on the tracing inputs only warns.

This section describes how the code behaves; the tiers below are the merge policy.

### A repo that aims to improve itself

Lemma is meant to be improved by LLM agents as well as people, and formal verification is what makes that safe: a bug in the *untrusted* parts can make Lemma reject a good kernel, never accept a bad one. So some PRs can in principle be merged straight away, because Bend and a few mechanical checks already did the review. PRs fall in two tiers (full rules in [CONTRIBUTING.md](CONTRIBUTING.md)):

- **Tier 1: untrusted prover, Bend lemmas and false-negative tests.** The PR touches only the proof search (`autoprove.py`, `normal.py`, `algebra.py`, ...), the proved lemma libraries (`Lemmas.bend`, `LoopLemmas.bend`) and `tests/false_negatives/`. It cannot change the claim or the Bend checker, CI audits it against the unmodified `main`, Bend must check every lemma with no axioms or holes, and it must come with a regression test for a kernel Lemma used to reject. When the checks pass CI labels it `tier-1-verified`, and the maintainer only has to glance at it before merging.
- **Tier 2: everything else, the trusted base.** The CUDA reader, claim generation, the admission gate, the trusted Bend semantics, the tracer and `.github/`. A bug here can make the verifier accept a wrong kernel, so a maintainer always reviews it by hand.

Pi's `candidate.cu` files are neither tier: they are untrusted data, checked by the proof every time they run.




# A very simple training run
Here is a very simple mock training run (adapted from the tinygrad README example)

```python
import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    # __call__, not forward
    def __call__(self, x):   
        x = F.relu(self.l1(x.flatten(1)))
        return self.l2(x)

model = LinearNet()    # no .to(device): the llm figures out what device to use
opt = optim.Adam(model.parameters(), lr=0.001)

# The unit that gets compiled to GPU code and proven equal to what's written here.
@lm.compile(model="ai-lab/model", effort="high")
def step(x, y):
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

# Out here is ordinary Python: it runs as usual and is not part of any proof.
x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])   
for i in range(10):
    print(i, step(x, y).item())
```
That's because the Lemma code is just a spec-- a constraint that the efficient CUDA code must follow, but all the LLM optimizations are left to the harness.
That's why for example you don't need to specify the device. The LLM figures that out.

> [!NOTE]
> I only have one GPU for now, but multi-GPU is where Lemma should shine: you write the Lemma code, the LLM picks the sharding, and the verifier proves it correct. Multi-GPU support isn't ready yet. 

### But how fast is Lemma?
All four backends train on the same initial weights and batch. Time per step is the median after the first step, with the Adam update complete and the loss on the host.

| Test done on a 5090 | Lemma | PyTorch eager | `torch.compile` | `jax.jit` |
|---|---:|---:|---:|---:|
| Time per step | **0.060 ms** | 0.252 ms | 0.188 ms | 0.130 ms |
| Loss after 10 steps | 0.401115 | 0.401108 | 0.401114 | 0.401114 |
| Loss after 1000 steps | 5.81e-5 | 5.82e-5 | 5.82e-5 | 5.81e-5 |

[Benchmark](examples/benchmark_training.py) · [The LLM's CUDA](examples/.lemma/step-98e8175e988e/candidate.cu)

> You can also use types to statically analyze the code, this way your LSP can catch the errors before you even run the code! See [docs/typing.md](docs/typing.md) for the same example written strongly typed and mixed.

### Example Compiling a toy transformer inference loop
As instructive example, here is a purpusly badly written transformer inference code.
```python
import lemma as lm
from examples.transformer import TransformerLayer

@lm.compile(model="ai-lab/model", effort="high")
def replay(x, layer):
    outputs = []
    for end in range(1, x.shape[1] + 1):
        outputs.append(layer(x[:, :end])[-1])
    return tuple(outputs)

layer = TransformerLayer(features=16, head=8, hidden=32)
outputs = replay(lm.rand(2, 8, 16), layer)
```

The code above has an $O(N^3)$ complexity as written. The goal is for the LLM to find a faster algorithm and for the verifier to prove it equal to the code above.

The CUDA timed below was written by pi (`openai-codex/gpt-6.2-sol`, effort high) inside `lm.compile`, in one session of 16 minutes, and proved by Bend. It is the $O(N^2)$ algorithm in one launch: each output row computes only its own attention over the rows seen so far. It recomputes keys and values in every block instead of storing them once, so it is not a shared KV cache. The text names its length (`// lemma: size n x 1`), so the same bytes are read and proved again at each new length, with no new LLM session. It holds at most 16 rows: it is proved at every length from 1 to 16; above 16 the reader refuses it. Below 16 tokens the kernel fills its tile by repeating rows, so it differs from the spec past the end of the output; the claim Bend checks covers each output only inside its axes.

| Test done on a 5090, ms per call | 1 token | 8 tokens | 16 tokens |
|---|---:|---:|---:|
| Lemma, CUDA written by pi and proved | 0.085 | **0.091** | **0.098** |
| `torch.compile` | **0.069** | 0.363 | 0.813 |
| `torch.compile`, explicit KV cache | 0.071 | 0.429 | 0.969 |
| PyTorch eager | 0.070 | 0.482 | 1.060 |

Every row moves the same data: the input goes up, the outputs come down, the weights stay on the GPU. Lemma and PyTorch agree to 1.2e-6. [Benchmark](examples/benchmark_transformer.py) (`--tokens` sets the length).

Decode, one token at a time against a cache of fixed capacity, is [`decode_at`](examples/transformer.py): the token's key and value go into the cache row at `position`, given as data, and the token attends to rows 0..position. pi wrote its CUDA in one session of 9 minutes and Bend proved it. pi's kernel writes the whole cache out with the new row (16 rows here); it does not use the in-place row update Lemma can also read and prove.

| Test done on a 5090, ms per decode step, cache of 16 rows | Time |
|---|---:|
| Lemma, CUDA written by pi and proved | 0.107 |
| `torch.compile` | **0.086** |
| PyTorch eager | 0.101 |

The token and position go up, the output comes down, the cache and weights stay on the GPU. [Benchmark](examples/benchmark_decode.py)

A value carried from one iteration of a loop to the next, a running total or a running filter, is proved by induction over the loop, at any length. For a cumulative sum over 16,384 rows of 256 channels, pi (`openai-codex/gpt-6.2-astra`, effort xhigh) wrote one launch that adds up chunks of rows in shared memory and then carries a total through each chunk. Bend proved it at 64, 256 and 1,024 rows. At 4,096 and 16,384 rows the same text was timed only: proving it there again is heavy for the CPU. Kernel alone, the data already on the GPU:

| Test done on a 5090, ms per call, 256 channels | 1,024 rows | 4,096 rows | 16,384 rows |
|---|---:|---:|---:|
| Lemma, CUDA written by pi and proved | **0.010** | **0.019** | **0.058** |
| `torch.compile` | 0.018 | 0.032 | 0.088 |
| `jax.jit` | 0.031 | 0.045 | 0.067 |
| PyTorch eager | 0.137 | 0.530 | 2.105 |

[Function](examples/running.py) · [Benchmark](examples/benchmark_running.py) · [The LLM's CUDA](examples/proposals/recurrence/cumsum_astra.cu)

### Inference benchmarks

Median latency in milliseconds on an RTX 5090, in FP32, at batch size 1. For the three small models, inputs and weights are already on the GPU; Lemma returns the output to the host, while JAX and PyTorch leave it on the GPU and synchronize. For Qwen and Granite each timed call ends when the next token ID reaches the host.

Five smaller models and layers are left out: the MNIST MLP, a linear readout, a residual MLP, an attention pool and a temporal convolution. In PyTorch their GPU kernels take 1 to 6 microseconds a call, so those timings mostly measure each framework's per-call host overhead. The three kept here run 20 to 41 microseconds of kernels a call. [`examples/benchmark_torch_compile.py`](examples/benchmark_torch_compile.py) still times all of them.

| Model | Workload | Lemma | `torch.compile` | PyTorch eager | `jax.jit` |
|---|---|---:|---:|---:|---:|
| LeNet-style CNN<br>[model](examples/historical_mnist.py#L44) · [benchmark](examples/benchmark_torch_compile.py) | Per call | **0.049** | 0.112 | 0.082 | 0.090 |
| Small ResNet<br>[model](examples/historical_resnet.py#L32) · [benchmark](examples/benchmark_torch_compile.py) | Per call | **0.039** | 0.116 | 0.086 | 0.101 |
| Transformer encoder<br>[model](examples/historical_transformer.py#L21) · [benchmark](examples/benchmark_torch_compile.py) | Per call | **0.055** | 0.154 | 0.116 | 0.097 |
| Qwen2.5-0.5B<br>[model](examples/qwen.py#L165) · [benchmark](examples/benchmark_qwen.py) | Generation per token | **1.93** | 1.94 | 5.03 | 2.06 |
| | 24-token prompt | 2.80 | 3.10 | 4.93 | **2.74** |
| Granite 3.1 1B-A400M<br>[model](examples/granite.py#L147) · [benchmark](examples/benchmark_granite.py) | Generation per token | 2.10 | 2.31 | 6.19 | **2.07** |
| | 24-token prompt | 5.86 | **5.37** | 6.93 | 5.49 |

The JAX figures are the median of three separate runs of JAX 0.10.1 with the highest matmul precision. [Reproduce the benchmarks](docs/README.md#running)

Claude wrote the Qwen and Granite CUDA kernels in interactive sessions with profiling. These benchmarks used that CUDA after Bend verified it. The `lm.compile` proposer was not used for either model, so the timings do not measure what it finds on its own. [Qwen details](docs/qwen.md) · [Granite details](docs/granite.md)

## Open problems

- A formal semantics of the CUDA subset in Bend2. Today the code that reads the LLM's CUDA into equations is trusted Python (clang's syntax tree, then about 1,800 lines in `lemma/kernels.py`); with a semantics in Bend it would only have to write proofs. This is the real trusted base and most of the engineering.
- Expand the automatic prover's coverage of index arithmetic, loop transformations and nonlinear identities. Division and remainder are the nearest gap: the prover knows that a number is its quotient times the divisor plus its remainder, and little else about them.
- Verified autodiff, the rest of it. The reverse rules and the one-axis scatter are proved once for every expression without a maximum ([what is proved and what is trusted](docs/verification-boundaries.md)); still open is one theorem for the composition over a whole program, and for reads at computed indices.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## Next experiment

A tiled matrix multiplication is now read and proved, over a row of strips and over a two-dimensional grid of tiles: tiles of both operands in shared memory, a barrier inside the loop over tiles, threads addressed by the row and column of their lane, and several outputs kept in each thread's own array ([how](docs/qwen.md)). One product of the prompt pass now runs that way. At 256 rows, timed alone, it takes 103 microseconds where cuBLAS takes 68 to 90; a prompt that long has not been run yet. The next step is tensors sharded across devices, which have the same shape: device c holds positions `c * b + r`.
 
