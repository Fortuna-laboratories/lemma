<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/flare-regular-dark.svg">
    <img src="docs/logo/flare-regular-light.svg" alt="Lemma" width="360">
  </picture>
</p>

# Lemma: A Fast and Stochastically-Compiled ML-library

**Lemma is a tiny PyTorch-style ML library. It uses an LLM as a stochastic compiler that writes optimized kernels and it formally verifies the correctness**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.svg">
    <img src="docs/speedup-light.svg" alt="Bar chart of ten benchmarks on an RTX 5090: Lemma is 1.5× to 3.1× faster than torch.compile, and faster than PyTorch eager on nine of them, by up to 4.2×; on the smallest, a single linear layer, eager is faster" width="640">
  </picture>
</p>


> [!CAUTION]
> This is not a production-ready ML library, it's just a proof of concept I made for fun. Consult a priest before deploying Lemma code in your datacenter


## The idea: LLMs as stochastic compilers

Compilers are cool, but if you want to sqeeze as much compute from your hardware you need to write low-level code. 

### Today we can use LLMs as stochastic compilers of write low-level code.
But how do we trust the code they write? *Formal verification!*

1. You write the python code with Lemma (it's similar to PyTorch)
2. It gets compiled twice:
    - An inefficient intermediate representation (IR)
    - A CUDA kernel (written by the LLM)
3. A proof checker makes sure that the two algorithms are equivalent
4. If they are provably equivalent the code is sent to the gpu

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.svg">
    <img src="docs/pipeline-light.svg" alt="Lemma code is lowered naively to an inefficient IR; an LLM writes CUDA that is lifted to an efficient IR; the verifier proves the two equal; the LLM's CUDA then runs on the GPU as written." width="890">
  </picture>
</p>

The literature calls this *translation validation*: proving that the optimized code is equivalent to the spec it was compiled from.

> [!NOTE]
> There are other translation verifiers out there such as [Volta](https://arxiv.org/abs/2511.12638), [LARK](https://arxiv.org/abs/2611.02028) and [ProofWright](https://arxiv.org/abs/2511.12294), check them out! They verify GPU kernels one at a time, each against its own spec. Lemma instead is an ML library that compiles with an LLM and formally verifies the correctness. 

# The Verifier

The verifier is the heart of this project.

In Lemma we use [Bend](https://github.com/bendlang/bend) as the programming language to formally verify the equivalence of two different scripts. Proofs are over real ($\mathbb{R}$) arithmetic, not floating point arithmetic. What stays trusted is in [docs/verification-boundaries.md](docs/verification-boundaries.md).

The verifier proves that the LLM's CUDA computes the same function as your Lemma code, for the shapes it was compiled with. If it cannot prove it, the kernel never runs and the LLM is asked again.

### How it does it

Both sides are translated into the same small language, the **IR**. An IR program is a list of equations, one per tensor, saying what element `[i, j]` equals. There are no loops, threads or memory in it, only *what* is computed, never *how*.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/ir-translation-dark.svg">
    <img src="docs/ir-translation-light.svg" alt="Lemma code is lowered naively to an inefficient IR. The LLM's CUDA is parsed by clang into a syntax tree, and a lifter written in Python turns the tree into an efficient IR. Bend proves the two IRs equal." width="890">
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
    <source media="(prefers-color-scheme: dark)" srcset="docs/trust-dark.svg">
    <img src="docs/trust-light.svg" alt="A chain of six boxes. Your Lemma code is assumed correct. The tracer and lowering are trusted. The Bend proof is the only proved step. The clang and lifter reading of the CUDA is trusted. The CUDA kernel is written by the LLM and only checked. NVRTC, the driver and the GPU are trusted." width="890">
  </picture>
</p>

Bend never sees the CUDA itself. It sees the equations the lifter read from it, so:

- **If the CUDA -> IR compiler makes a mistake**, for this to happen there must be a mistake in the clang compiler or in the ~1800 lines of python code lifter
- **If the Lemma -> IR compiler makes a mistake**, however this step is kept deliberately naive: each Lemma operation is written straight down as its own equation, with no optimisation and no clever rewriting, so it is short and easy to check by hand.

| Proved by Bend | Trusted: code and tools | Not covered |
|---|---|---|
| The CUDA's equations equal the spec's. A dropped term or a wrong index is rejected. Reordered sums and fused steps are accepted. | The CUDA reader (clang plus the ~1,800-line lifter), the translation to Bend, NVRTC, driver, hardware. | float32 rounding (a mismatch with the eager result only warns). Gradient rules (checked numerically, proved only for `pick`). Shapes it was not compiled for. Speed. |



# Get started

```bash
pip install "lemma[cuda] @ git+https://github.com/Francesco215/lemma"
```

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
@lm.compile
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
Very fast! here is the training run above against PyTorch 
|Test done on a 5090 | Lemma | PyTorch eager | `torch.compile` |
|---|---:|---:|---:|
| Time per step | **0.060 ms** | 0.252 ms | 0.188 ms |
| Loss after 10 steps | 0.401115 | 0.401108 | 0.401114 |
| Loss after 1000 steps | 5.81e-5 | 5.82e-5 | 5.82e-5 |

[Benchmark](examples/benchmark_training.py) · [The LLM's CUDA](examples/.lemma/step-98e8175e988e/candidate.cu)

> You can also use types to statically analyze the code, this way your LSP can catch the errors before you even run the code! See [docs/typing.md](docs/typing.md) for the same example written strongly typed and mixed.

### Example Compiling a toy transformer inference loop
As instructive example, here is a purpusly badly written transformer inference code.
```python
import lemma as lm
from examples.transformer import TransformerLayer

@lm.compile
def replay(x, layer):
    outputs = []
    for end in range(1, x.shape[1] + 1):
        outputs.append(layer(x[:, :end])[-1])
    return tuple(outputs)

layer = TransformerLayer(features=16, head=8, hidden=32)
outputs = replay(lm.rand(2, 8, 16), layer)
```

The code above has an $O(N^3)$ complexity if compiled naively. The Lemma compiler however finds the optimization (KV-caching) and the verifier correctly verifies that the new $O(N^2)$ algorithm is a valid solution.

| Test done on a 5090 | Time | Lemma speedup |
|---|---:|---:|
| Lemma | **0.172 ms** | — |
| `torch.compile` | 0.382 ms | 2.2× |
| PyTorch eager | 0.500 ms | 2.9× |

[Benchmark](examples/benchmark_transformer.py) code

### Example: small models

Four classifiers and four single layers, batch 1. The LLM writes CUDA for each whole function, Bend proves it equal to the Lemma code, and that CUDA is what runs. [The LLM's CUDA](examples/proposals/codex/) · [Benchmark](examples/benchmark_torch_compile.py)

| Model | Lemma | `torch.compile` | PyTorch eager |
|---|---:|---:|---:|
| MNIST MLP | **0.023** | 0.052 | 0.026 |
| LeNet-style CNN | **0.049** | 0.112 | 0.082 |
| Small ResNet | **0.039** | 0.116 | 0.086 |
| Transformer encoder | **0.055** | 0.154 | 0.116 |
| Linear readout | 0.016 | 0.025 | **0.011** |
| Residual MLP | **0.018** | 0.047 | 0.023 |
| Attention pool | **0.018** | 0.040 | 0.021 |
| Temporal conv | **0.018** | 0.028 | 0.023 |

Median ms per call on the RTX 5090, FP32, with the input and weights already on the GPU. Lemma still copies the output back to the host; PyTorch doesn't. On models this small plain PyTorch is faster than `torch.compile`, and on the single linear layer it is faster than Lemma too.



### Example: a real pretrained transformer

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), 494M parameters, with the weights from Hugging Face. The compiled unit is one transformer block: all 24 layers are the same Lemma code, so the CUDA for one block is written once, Bend proves it once, and every layer runs it. Lemma generates exactly the tokens that Hugging Face's own implementation generates.

| Test done on a 5090 | Lemma, CUDA written in a session | `torch.compile` | PyTorch eager | Hugging Face |
|---|---:|---:|---:|---:|
| Generating, per token | **1.88 ms** | 1.95 ms | 5.05 ms | 4.97 ms |
| Reading a 24-token prompt | 3.29 ms | **3.10 ms** | 4.87 ms | 5.74 ms |

Generating a token is mostly reading 2 GB of weights, and the proved kernels read them as fast as cuBLAS does. Reading a whole prompt is a matrix product, where PyTorch is still ahead. Without that CUDA, Lemma's own naive lowering takes 24 ms per token.

**These kernels did not come from the compiler.** `lm.compile` did not ask its proposer for them: Claude wrote them in an interactive session, over a day, with a profiler and many attempts, and the verifier was extended along the way so that it could prove them. Bend proves each one and that text is what runs, so the table shows what proved CUDA reaches on this model. What the compiler finds on its own here has not been measured.

219 kernel launches per token instead of 1,720. [The model](examples/qwen.py) · [The CUDA](examples/.lemma/decode-c09f7328d604/candidate.cu) · [Benchmark](examples/benchmark_qwen.py) · [How it works and where the time goes](docs/qwen.md)

### Example: a pretrained mixture of experts

[Granite 3.1 1B-A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) from IBM, 1.33B parameters: every block has 32 experts and a router that picks 8 of them for each token. Picking the 8 highest scores happens in Python between two compiled functions, and the experts are read by their numbers like rows of an embedding. Lemma generates exactly the tokens that Hugging Face's own implementation generates.

| Test done on a 5090 | Lemma, CUDA written in a session | `torch.compile` | PyTorch eager | Hugging Face |
|---|---:|---:|---:|---:|
| Generating, per token | 2.74 ms | **2.31 ms** | 6.31 ms | 11.7 ms |
| Reading a 24-token prompt | 13.7 ms | **5.37 ms** | 6.89 ms | 19.1 ms |

Here `torch.compile` is ahead. Reading a prompt applies all 32 experts to every token, in two kernels that are not yet written as tiled matrix products. As for Qwen, this CUDA was written by Claude in an interactive session and proved by Bend; the compiler's proposer was not asked for it. [The model](examples/granite.py) · [The CUDA](examples/.lemma/experts-c3a836ce4929/candidate.cu) · [Benchmark](examples/benchmark_granite.py) · [How it works and where the time goes](docs/granite.md)

## Open problems

- A formal semantics of the CUDA subset in Bend2. Today the code that reads the LLM's CUDA into equations is trusted Python (clang's syntax tree, then about 1,800 lines in `lemma/kernels.py`); with a semantics in Bend it would only have to write proofs. This is the real trusted base and most of the engineering.
- Expand the automatic prover's coverage of index arithmetic, loop transformations and nonlinear identities. Division and remainder are the nearest gap: the prover knows that a number is its quotient times the divisor plus its remainder, and little else about them.
- Verified autodiff, the rest of it. The reverse rules and the one-axis scatter are proved once for every expression without a maximum ([what is proved and what is trusted](docs/verification-boundaries.md)); still open is one theorem for the composition over a whole program, and for reads at computed indices.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## Next experiment

A tiled matrix multiplication is now read and proved, over a row of strips and over a two-dimensional grid of tiles: tiles of both operands in shared memory, a barrier inside the loop over tiles, threads addressed by the row and column of their lane, and several outputs kept in each thread's own array ([how](docs/qwen.md)). One product of the prompt pass now runs that way. At 256 rows, timed alone, it takes 103 microseconds where cuBLAS takes 68 to 90; a prompt that long has not been run yet. The next step is tensors sharded across devices, which have the same shape: device c holds positions `c * b + r`.
 