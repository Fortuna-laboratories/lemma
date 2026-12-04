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
    <img src="docs/speedup-light.svg" alt="Median FP32 latency for eight benchmarks on an RTX 5090, comparing Lemma, torch.compile, PyTorch eager and jax.jit, each framework at its default settings. The tables below give the timings." width="640">
  </picture>
  <br><sub>RTX 5090, FP32, median ms, data already on the GPU. Each framework runs the code a user writes in it, at default settings, one size per model. Prompt passes are in the tables below.</sub>
</p>


> [!CAUTION]
> This is not a production-ready ML library, it's just a proof of concept. Consult a priest before deploying Lemma code in your datacenter


```bash
# Code to install lemma
pip install "lemma[cuda] @ git+https://github.com/Fortuna-laboratories/lemma"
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

The code above has an $O(N^3)$ complexity as written. The LLMs is capable of finding the $O(N^2)$ solution, and verifier is able to prove it equal to the code above.

| Test done on a 5090, ms per call | 8 tokens | 16 tokens | 16 tokens, data on the GPU |
|---|---:|---:|---:|
| Lemma, CUDA written by pi and proved | **0.091** | **0.098** | **0.078** |
| `torch.compile` | 0.363 | 0.813 | 0.789 |
| PyTorch eager | 0.482 | 1.060 | 1.028 |
| `jax.jit` | | | 0.154 |

With the data on the GPU, Lemma's kernel itself takes 0.0072 ms; the rest is the Python call and bringing the rows back. At this toy size the frameworks spend most of their time launching kernels, and Lemma runs one.

### Loops that carry a state through time

Spiking neurons, recurrent cells and state-space scans carry a state from one step to the next. PyTorch and JAX run them one step at a time, so the state goes back to memory after every step. Lemma's kernel keeps it in a register for the whole loop. Each framework below runs the code a user would write in it, with its default settings.

```python
def lif(current, v):                        # leaky integrate-and-fire neurons
    outputs = []
    for row in current:
        v = 0.9 * v + row - (v - 1.0).step()    # a neuron that fired drops by the threshold
        outputs.append(v)
    return tuple(outputs)
```

| 1,024 steps x 65,536 channels, ms, data on the GPU | Lemma | `torch.compile` | PyTorch eager | `jax.jit` |
|---|---:|---:|---:|---:|
| Spiking neurons | **0.377** | 11.8 | 17.3 | 4.87 |
| Gated linear scan | **0.533** | 12.6 | 9.00 | 5.02 |

The Lemma CUDA here is hand-written and proved by Bend at the size timed. The benchmark script also times versions of the PyTorch and JAX code tuned by hand. PyTorch 2.15, JAX 0.10.1.

[Benchmark](examples/benchmark_recurrences.py) · [Functions](examples/neurons.py) · [The CUDA](examples/proposals/recurrence/lif_wide.cu)

### More benchmarks

The models below spend most of their time in matrix products, where cuBLAS and cuDNN are already tuned by hand.

| Model | Workload | Lemma | `torch.compile` | PyTorch eager | `jax.jit` |
|---|---|---:|---:|---:|---:|
| LeNet-style CNN<br>[model](examples/historical_mnist.py#L44) · [benchmark](examples/benchmark_torch_compile.py) | Per call | **0.049** | 0.112 | 0.082 | 0.090 |
| Small ResNet<br>[model](examples/historical_resnet.py#L32) · [benchmark](examples/benchmark_torch_compile.py) | Per call | **0.039** | 0.116 | 0.086 | 0.101 |
| Transformer encoder<br>[model](examples/historical_transformer.py#L21) · [benchmark](examples/benchmark_torch_compile.py) | Per call | **0.055** | 0.154 | 0.116 | 0.097 |
| Qwen2.5-0.5B<br>[model](examples/qwen.py#L165) · [benchmark](examples/benchmark_qwen.py) | Generation per token | **1.93** | 1.94 | 5.03 | 2.06 |
| | 24-token prompt | 2.80 | 3.10 | 4.93 | **2.74** |
| Granite 3.1 1B-A400M<br>[model](examples/granite.py#L147) · [benchmark](examples/benchmark_granite.py) | Generation per token | 2.10 | 2.31 | 6.19 | **2.07** |
| | 24-token prompt | 5.86 | **5.37** | 6.93 | 5.49 |
| Transformer decode step, cache of 16 rows<br>[function](examples/transformer.py) · [benchmark](examples/benchmark_decode.py) | Per step | 0.107 | **0.086** | 0.101 | – |
| Cumulative sum, 256 channels<br>[function](examples/running.py) · [benchmark](examples/benchmark_running.py) · [the LLM's CUDA](examples/proposals/recurrence/cumsum_astra.cu) | 1,024 rows | **0.010** | 0.018 | 0.137 | 0.031 |
| | 4,096 rows | **0.019** | 0.032 | 0.530 | 0.045 |
| | 16,384 rows | **0.058** | 0.088 | 2.105 | 0.067 |

But honeslty the numbers don't matter. You are looking at custom-made CUDA kernel vs torch and jax. As models get better lemma will get even faster than jax and torch.

# Vision

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/vision-dark.png">
    <img src="docs/vision-light.png" alt="A box of Lemma code points down to an LLM, which writes the kernels, the sharding and the schedule. Five arrows lead from the LLM to NVIDIA GPU (tested), AMD GPU, TPU, Apple silicon and many GPUs (all planned)." width="890">
  </picture>
</p>

The goal is a hardware-agnostic ML library that runs on any device and any number of devices. The LLM handles the multi-GPU sharding and scheduling, and every kernel is still proved. Today Lemma is tested only on one RTX 5090.

# A self-improving repository

Because parts of Lemma can be proven verifiably correct, we can in principle crowdsource the development of the repo.

- **Checked by the proof:** anything the proof covers, such as a CUDA kernel Pi writes or a better proof search, can be accepted on the proof's say-so.
- **Safe failure:** a bug there can make Lemma reject a good kernel, but it can never make it accept a bad one.
- **Reviewed by hand:** only changes to the small trusted base (the CUDA reader, claim generation, the admission gate, the Bend semantics) need a maintainer to read them line by line.
- **Details:** the merge rules are in [CONTRIBUTING.md](CONTRIBUTING.md) and the list of trusted code is in [docs/verification-boundaries.md](docs/verification-boundaries.md).

**Whenever your agent gets a good kernel refused, make it open a PR.** A kernel Lemma wrongly rejects is a bug in the untrusted prover, and an agent can fix it and ship a regression test for it.

> [!WARNING]
> The self-improvement of this repo is still in beta. The goal is to make the entire repository fully verifiable and safely remove the human from the loop