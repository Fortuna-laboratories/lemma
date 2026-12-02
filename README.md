# Lemma

**Lemma is a tiny PyTorch-style ML library. It uses an LLM as a stochastic compiler that writes optimized kernels and it formally verifies the correctness**


> [!WARNING]
> This is not a production-ready ML library; it's just a proof of concept I made for fun.


## The idea

Compilers are very complicated pieces of software because translating high-level code into very efficient low-level code is hard. Because of this, if you really want to squeeze as much performance from the hardware you have, often times you need to write lower level code. 

This has historically been very expensive to do, but *today we can use LLMs as stochastic compilers*. However this stochasticity means that there is always a non-zero chance that the output code is not really equivalent to the given spec.
To solve this problem you need a way to formally prove the equivalence between the spec given and the optimized code.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.svg">
    <img src="docs/pipeline-light.svg" alt="Lemma code is lowered naively to an inefficient IR; an LLM writes CUDA that is lifted to an efficient IR; the verifier proves the two equal; the LLM's CUDA then runs on the GPU as written." width="890">
  </picture>
</p>

The literature calls this *translation validation*: proving that the optimized code is equivalent to the spec it was compiled from. Projects like [Volta](https://arxiv.org/abs/2511.12638), [LARK](https://arxiv.org/abs/2611.02028) and [ProofWright](https://arxiv.org/abs/2511.12294) already do this for single kernels, using PyTorch code as the spec. `lemma` differs in two ways:

- **The Lemma code itself can run.** The same Lemma code runs directly (without the LLM), and is lowered to the inefficient IR that the verifier proves equal to the LLM's CUDA.
- **The LLM can compile a whole training step, not just a single kernel.** The verifier then proves that the LLM's CUDA computes the same updated weights and optimizer state as the Lemma code.

Setup, design notes, the compilation pipeline and the trust boundaries are in [docs/](docs/README.md).

# Results

## What the Lemma code looks like

The classic tinygrad README example (an MLP on fake MNIST), written three ways. Comments only mark places that would surprise a PyTorch user.

```python
import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def __call__(self, x):                # __call__, not forward: there are no hooks
        x = F.relu(self.l1(x.flatten(1)))
        return self.l2(x)

model = LinearNet()                      # no .to(device): there are no devices
opt = optim.Adam(model.parameters(), lr=0.001)

# The unit that gets compiled to GPU code and proven equal to what's written here.
# This stateful training step uses the flat tracer.
@lm.compile
def step(x, y):
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

# Out here is ordinary Python: it runs as usual and is not part of any proof.
x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])   # no dtype: the compiler picks
for i in range(10):
    print(i, step(x, y).item())
```
As you can see, you don't need to specify the device or how the tensors ought to de sharded accross multiple devices (although multi-device verification is not ready yet). That's because the Lemma code is just a spec-- a constraint that the efficient cuda code must follow, but all the hardware optimizations are left to the harness.

You can also use types to statically analyze the code, this way your LSP can catch the errors before you even run the code! See [docs/typing.md](docs/typing.md) for the same example written strongly typed and mixed.



### Example Compiling a toy transformer inference loop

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

The Lemma code above is quite inefficient. it has an $O(N^3)$ complexity if compiled naiively. The Lemma compiler however finds the optimization (KV-caching) and the verifier correctly verifies that the new $O(N^2)$ algorithm is a valid solution.

Here is a comparison with the torch compiler with a tensor of shape `[2, 8, 16]`, on the RTX 5090, warm median per call:

| | Time | Lemma speedup |
|---|---:|---:|
| Lemma, verified model schedule | **0.155 ms** | — |
| `torch.compile(replay, fullgraph=True)` | 0.368 ms | 2.4× |
| `torch.compile`, hand-written KV cache | 0.439 ms | 2.8× |
| PyTorch eager | 0.454 ms | 2.9× |

FP32, median of three runs (10 warmups, 51 inputs each). Every call uploads the input and weights and copies the outputs back. With PyTorch's tensors already on the GPU, `torch.compile` takes 0.340 ms. Proposal, proof and compile time are excluded. [Benchmark](examples/benchmark_transformer.py)

### Example: historical classifiers

Four small classifiers, batch 1: an MNIST MLP, a LeNet-style CNN, a two-block ResNet and a one-block Transformer encoder. Lemma first lowers each one naively, one CUDA kernel per tensor. The LLM then rewrites the CUDA, and the verifier proves the rewrite equal to the Lemma code. [The LLM's CUDA](examples/proposals/historical/)

| Classifier | CUDA launches, naive → LLM | Naive | LLM, verified | `torch.compile` |
|---|---:|---:|---:|---:|
| MNIST MLP | 6 → 2 | 0.113 ms | 0.104 ms | **0.098 ms** |
| LeNet-style CNN | 17 → 7 | 0.224 ms | 0.197 ms | **0.173 ms** |
| Small ResNet | 22 → 7 | 0.199 ms | **0.152 ms** | 0.157 ms |
| Transformer encoder | 46 → 22 | 0.410 ms | 0.382 ms | **0.306 ms** |

Same measurement as above. Lemma can't yet keep weights on the GPU between calls. With its weights resident, `torch.compile` takes 0.056, 0.116, 0.120 and 0.149 ms. [Benchmark](examples/benchmark_torch_compile.py)

### Example: small layers

Five single layers. No LLM proposals yet: three run Lemma's naive kernels, the linear readout uses Lemma's built-in fusion, and the streaming sum pool runs a verified loop rewrite as one kernel. [Layers](examples/small_architectures.py) · [PyTorch versions](examples/torch_small.py)

| Layer | Lemma path | CUDA launches | Lemma | `torch.compile` |
|---|---|---:|---:|---:|
| Linear readout | built-in fusion | 1 | 0.043 ms | **0.040 ms** |
| Residual MLP | naive | 5 | 0.072 ms | **0.070 ms** |
| Attention pool | naive | 8 | 0.069 ms | **0.053 ms** |
| Temporal conv | naive | 11 | 0.080 ms | **0.043 ms** |
| Streaming sum pool | verified loop rewrite | 1 | **0.044 ms** | 0.058 ms |

Same measurement as above. Run `python -m examples.benchmark_torch_compile --suite small --backend lemma` (or `--backend torch`).


## Open problems

- A formal semantics of the CUDA subset in Bend2. This is the real trusted base and most of the engineering.
- Expand the automatic prover's coverage of index arithmetic, loop transformations and nonlinear identities.
- Verified autodiff: proving an optimized backward pass equals the gradient of the spec.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## Next experiment

A tiled matrix multiplication would exercise shared input tiles, synchronization and reuse across output elements. The existing row-sum theorem covers independent blocks with a single reduction output each.
