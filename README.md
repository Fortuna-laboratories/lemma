<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/flare-regular-dark.svg">
    <img src="docs/logo/flare-regular-light.svg" alt="Lemma" width="360">
  </picture>
</p>

# Lemma: A stochastically-compiled ML-library

**Lemma is a tiny PyTorch-style ML library. It uses an LLM as a stochastic compiler that writes optimized kernels and it formally verifies the correctness**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/speedup-dark.svg">
    <img src="docs/speedup-light.svg" alt="Bar chart: Lemma is 1.3× to 3.3× faster than torch.compile and PyTorch eager across ten benchmarks on an RTX 5090" width="640">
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

In Lemma we use [Bend](https://github.com/bendlang/bend) as the programing language to formally verify the equivalence of two different scripts. Proofs are over real $ (\R) $ arithmetic, not float32; what stays trusted is in [docs/verification-boundaries.md](docs/verification-boundaries.md).

> [!NOTE]
> There are other translation verifiers out there such as [Volta](https://arxiv.org/abs/2511.12638), [LARK](https://arxiv.org/abs/2611.02028) and [ProofWright](https://arxiv.org/abs/2511.12294), check them out! They verify GPU kernels one at a time, each against its own spec. Lemma instead is an ML library that compiles with an LLM and formally verifies the correctness. 

Setup, design notes, the compilation pipeline and the trust boundaries are in [docs/](docs/README.md).

# Get started

One script installs what Lemma needs outside Python and checks it:

```bash
curl -fsSL https://raw.githubusercontent.com/Francesco215/lemma/main/install.sh | sh
```

Run it inside a uv project and it offers to add Lemma to it. Otherwise add Lemma to a project with [uv](https://docs.astral.sh/uv/):

```bash
uv init my-project && cd my-project
uv add "lemma[cuda] @ git+https://github.com/Francesco215/lemma"
```

`[cuda]` brings cupy, NVRTC and the CUDA runtime from pip (about 400 MB), so only an NVIDIA driver is needed. Use `[cuda12]` for a driver that only supports CUDA 12, or leave it out on a machine without a GPU. Lemma needs Python 3.12 or newer, which uv fetches if needed.

What the script installs, if it is not there already:

| Tool | What Lemma uses it for | Installed by the script |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python, the environment, Lemma itself | yes |
| [Bend](https://github.com/bendlang/bend) | Proves the CUDA's equations equal to your code's | yes |
| [pi](https://pi.dev) | Asks the LLM of your choice to write the CUDA | yes, with pi's own installer, which also offers to install Node |
| [clang](https://clang.llvm.org/) | Reads the LLM's CUDA into a syntax tree. Any recent version, no CUDA SDK needed | it asks, then uses your package manager (`sudo apt install clang`) |

pi works with most providers. Its installer offers to start it, where `/login` signs in with a Claude, ChatGPT or Copilot subscription; an API key such as `ANTHROPIC_API_KEY` works too. `LEMMA_LLM_MODEL` picks the model, otherwise pi's default is used.

The script ends with `lemma doctor`, which you can run again any time (`uv run lemma doctor`):

```console
$ uv run lemma doctor
  ✓ numpy  numpy 2.5.5
  ✓ cupy   cupy 14.2.0, NVIDIA GeForce RTX 5090, NVRTC compiled and ran a test kernel
  ✓ clang  clang version 22.1.4
  ✓ bend   bend 2.0.40 (/home/you/.bend/bin/bend)
  ✓ pi     pi 1.7.0, asking its default model
```

Nothing missing is ever worked around. Without pi or Bend no CUDA can be written and proved, so compiling a function raises an error that says which one is missing. `LEMMA_LLM=0` runs your code on Lemma's own reference interpreter instead.

Save the training run below as `train.py` and run `uv run train.py`. The first call asks the LLM for CUDA and proves it, which takes a minute or two (and another try if the first CUDA is refused). The proved CUDA is cached in `.lemma/` next to your script, so later runs skip the LLM and start in seconds, and `LEMMA_LLM=0` runs offline from that cache.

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

I only have one GPU for now, but multi-GPU is where Lemma should shine: you write the Lemma code, the LLM picks the sharding, and the verifier proves it correct. Multi-GPU support isn't ready yet. 

### But how fast is Lemma?
Very fast! here is the training run above against PyTorch 
|Test done on a 5090 | Lemma | PyTorch eager | `torch.compile` |
|---|---:|---:|---:|
| Time per step | **0.075 ms** | 0.249 ms | 0.185 ms |
| Loss after 10 steps | 0.401115 | 0.401108 | 0.401114 |
| Loss after 1000 steps | 5.81e-5 | 5.82e-5 | 5.82e-5 |

[Benchmark](examples/benchmark_training.py) · [The LLM's CUDA](examples/.lemma/step-98e8175e988e/candidate.cu)

> [!NOTE]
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

The code above an $ O(N^3) $ complexity if compiled naiively. The Lemma compiler however finds the optimization (KV-caching) and the verifier correctly verifies that the new $ O(N^2) $ algorithm is a valid solution.

| Test done on a 5090 | Time | Lemma speedup |
|---|---:|---:|
| Lemma | **0.153 ms** | — |
| `torch.compile` | 0.392 ms | 2.6× |
| PyTorch eager | 0.507 ms | 3.3× |

[Benchmark](examples/benchmark_transformer.py) code

### Example: small models

Four classifiers and four single layers, batch 1. The LLM writes CUDA for each whole function, Bend proves it equal to the Lemma code, and that CUDA is what runs. [The LLM's CUDA](examples/proposals/codex/) · [Benchmark](examples/benchmark_torch_compile.py)

| Model | Lemma | `torch.compile` |
|---|---:|---:|
| MNIST MLP | **0.026** | 0.053 |
| LeNet-style CNN | **0.070** | 0.114 |
| Small ResNet | **0.051** | 0.118 |
| Transformer encoder | **0.130** | 0.174 |
| Linear readout | **0.018** | 0.025 |
| Residual MLP | **0.020** | 0.047 |
| Attention pool | **0.021** | 0.038 |
| Temporal conv | **0.020** | 0.028 |

Median ms per call on the RTX 5090, FP32, with the input and weights already on the GPU. Lemma still copies the output back to the host; PyTorch doesn't.



### Example: a real pretrained transformer

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), 494M parameters, with the weights from Hugging Face. The compiled unit is one transformer block: all 24 layers are the same Lemma code, so the LLM writes CUDA for one block, Bend proves it once, and every layer runs it. Lemma generates exactly the tokens that Hugging Face's own implementation generates.

| Test done on a 5090 | Lemma | `torch.compile` | PyTorch eager | Hugging Face |
|---|---:|---:|---:|---:|
| Generating, per token | **1.87 ms** | 1.95 ms | 5.05 ms | 4.99 ms |
| Reading a 24-token prompt | 3.66 ms | **3.11 ms** | 4.96 ms | 5.78 ms |

Generating a token is mostly reading 2 GB of weights, and the proved kernels read them as fast as cuBLAS does. Reading a whole prompt is a matrix product, where PyTorch is still ahead. Without the LLM's CUDA, Lemma's own naive lowering takes 24 ms per token.

The CUDA here was written by Claude: 219 kernel launches per token instead of 1,720. [The model](examples/qwen.py) · [The LLM's CUDA](examples/.lemma/decode-c09f7328d604/candidate.cu) · [Benchmark](examples/benchmark_qwen.py) · [How it works and where the time goes](docs/qwen.md)

## Open problems

- A formal semantics of the CUDA subset in Bend2. Today the code that reads the LLM's CUDA into equations is trusted Python (clang's syntax tree, then about 1,400 lines in `lemma/kernels.py`); with a semantics in Bend it would only have to write proofs. This is the real trusted base and most of the engineering.
- Expand the automatic prover's coverage of index arithmetic, loop transformations and nonlinear identities. Division and remainder are the nearest gap: a sum taken in blocks is proved only when the tensors under it are read at the block position, or along the two axes that position splits into.
- Verified autodiff: proving an optimized backward pass equals the gradient of the spec.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## Next experiment

A tiled matrix multiplication would exercise shared input tiles, synchronization and reuse across output elements. The existing row-sum theorem covers independent blocks with a single reduction output each.
 