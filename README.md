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

### Example: the training step above, against PyTorch

The LLM compiles the whole `step` (forward, backward and the Adam update) into 4 CUDA launches, and Bend proves them equal to the Lemma code. PyTorch runs the same training from the same initial weights and batch.

| | Lemma, verified (4 launches) | PyTorch eager | `torch.compile` |
|---|---:|---:|---:|
| Time per step | **0.075 ms** | 0.249 ms | 0.236 ms (best run 0.185) |
| Loss after 10 steps | 0.401115 | 0.401108 | 0.401114 |
| Loss after 1000 steps | 5.81e-5 | 5.82e-5 | 5.82e-5 |
| First step, CUDA cached | 3.5 s | 0.1 s | 0.7 s |

FP32 on the RTX 5090, TF32 off. Median time per step over 1000 steps, then the median of ten runs, alternating the three; Lemma stayed within 0.074–0.076 ms, `torch.compile` varied between 0.18 and 0.27 ms from run to run. Every step reads the loss back with `.item()`, as the example does. The weights and the Adam moments a step returns stay on the GPU, and the next step reads them where they are; only the loss comes back. Per step the GPU spends 13 µs in Lemma's 4 kernels and 23 µs in the 17 of `torch.compile`; the rest is host time on both sides. Lemma reuses its walk of the Python state the step reads (`model`, `opt`, their settings) while every object it read is unchanged, so a changed `opt.lr` still makes a new trace. The first step re-runs the Bend proof (about 3 s); with an empty cache it also waits for the LLM, about a minute. [Benchmark](examples/benchmark_training.py) · [The LLM's CUDA](examples/.lemma/step-98e8175e988e/candidate.cu)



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
| Lemma, verified model schedule | **0.153 ms** | — |
| `torch.compile(replay, fullgraph=True)` | 0.392 ms | 2.6× |
| `torch.compile`, hand-written KV cache | 0.455 ms | 3.0× |
| PyTorch eager | 0.507 ms | 3.3× |

FP32, median of three runs (10 warmups, 51 inputs each). Every call uploads the input and weights and copies the outputs back. With PyTorch's tensors already on the GPU, `torch.compile` takes 0.360 ms. Proposal, proof and compile time are excluded. [Benchmark](examples/benchmark_transformer.py)

### Example: historical classifiers

Four small classifiers, batch 1: an MNIST MLP, a LeNet-style CNN, a two-block ResNet and a one-block Transformer encoder. Lemma first lowers each one naively, one CUDA launch per tensor. The LLM then writes its own CUDA for the whole function: a few launches, `__shared__` memory and `__syncthreads()` inside a block, long sums spread over several threads. Lemma reads that CUDA back into equations, Bend proves them equal to the Lemma code, and the LLM's text is what runs on the GPU. [The LLM's CUDA](examples/proposals/codex/)

Median time per call in ms, on the RTX 5090. *Host*: every call uploads the input and the weights and copies the output back. *Resident*: the input and the weights are already on the GPU.

| Classifier | CUDA launches, naive → LLM | Host: naive | Host: LLM, verified | Host: `torch.compile` | Resident: LLM, verified | Resident: `torch.compile` |
|---|---:|---:|---:|---:|---:|---:|
| MNIST MLP | 6 → 2 | 0.075 | **0.058** | 0.095 | **0.026** | 0.053 |
| LeNet-style CNN | 17 → 7 | 0.105 | **0.089** | 0.171 | **0.070** | 0.114 |
| Small ResNet | 22 → 5 | 0.095 | **0.063** | 0.150 | **0.051** | 0.118 |
| Transformer encoder | 46 → 7 | 0.309 | **0.211** | 0.352 | **0.130** | 0.174 |

FP32, median of three runs with Lemma and PyTorch alternating (10 warmups, 51 inputs each). Lemma's resident figure still copies the output back to the host; PyTorch's leaves it on the GPU. Proposal, proof and compile time are excluded. The LeNet row uses the LLM's reply in the [older format](examples/proposals/historical/), one kernel per tensor: its reply in the new format computes the right values but is not proved yet. [Benchmark](examples/benchmark_torch_compile.py) · [Hand-written kernels for the same functions](examples/proposals/fused/)

### Example: small layers

Five single layers. The LLM's CUDA computes each of the first four in a single launch. The streaming sum pool runs a verified loop rewrite as one kernel; that path uploads its input on every call, so it has no resident figure. [Layers](examples/small_architectures.py) · [PyTorch versions](examples/torch_small.py)

| Layer | CUDA launches, naive → LLM | Host: naive | Host: LLM, verified | Host: `torch.compile` | Resident: LLM, verified | Resident: `torch.compile` |
|---|---:|---:|---:|---:|---:|---:|
| Linear readout | 1 → 1 | 0.023 | **0.023** | 0.036 | **0.018** | 0.025 |
| Residual MLP | 5 → 1 | 0.034 | **0.026** | 0.064 | **0.020** | 0.047 |
| Attention pool | 8 → 1 | 0.040 | **0.026** | 0.050 | **0.021** | 0.038 |
| Temporal conv | 11 → 1 | 0.044 | **0.025** | 0.039 | **0.020** | 0.028 |
| Streaming sum pool | 1 (verified loop rewrite) | | **0.042** | 0.055 | | 0.028 |

Same measurement as above. The linear readout's naive column is Lemma's built-in fusion. Run `python -m examples.benchmark_torch_compile --backend lemma --variant model --candidate-dir examples/proposals/codex` (add `--suite small` for the layers; use `--candidate-dir examples/proposals/historical --case lenet_mnist` for LeNet, and `--backend torch` for PyTorch).

This is the residual MLP as the LLM wrote it: the hidden layer goes to shared memory, a barrier, then the output.

```c
// lemma: shape t2 3 7
// lemma: launch residual_mlp grid 1 block 21
__global__ void residual_mlp(float* ret, const float* x, const float* up,
                             const float* bias, const float* down) {
    __shared__ float t2[21];
    int i = threadIdx.x;
    int row = i / 7;
    int hidden = i % 7;

    float s = 0.00000000f;
    for (int k = 0; k < 4; k++) {
        s += x[row * 4 + k] * up[k * 7 + hidden];
    }
    t2[i] = fmaxf(s + bias[hidden], 0.00000000f);
    __syncthreads();

    if (i < 12) {
        int out_row = i / 4;
        int col = i % 4;
        float v = 0.00000000f;
        for (int k = 0; k < 7; k++) {
            v += t2[out_row * 7 + k] * down[k * 4 + col];
        }
        ret[i] = x[i] + v;
    }
}
```

The accepted CUDA and what makes reading it sound are described in [lemma/kernels.py](lemma/kernels.py).


## Open problems

- A formal semantics of the CUDA subset in Bend2. Today the code that reads the LLM's CUDA into equations is trusted Python (clang's syntax tree, then about 1,400 lines in `lemma/kernels.py`); with a semantics in Bend it would only have to write proofs. This is the real trusted base and most of the engineering.
- Expand the automatic prover's coverage of index arithmetic, loop transformations and nonlinear identities. Division and remainder are the nearest gap: a sum taken in blocks is proved only when the tensors under it are read at the block position, or along the two axes that position splits into.
- Verified autodiff: proving an optimized backward pass equals the gradient of the spec.
- Above the kernel: fusion across ops and memory planning.
- Floating-point error bounds for reordered reductions.
- Static typing gaps: no checker accepts `...` as a type (use `*Etc`), and ty does not yet report axis conflicts across arguments (it unions them instead). We expect checker support to catch up.

## Next experiment

A tiled matrix multiplication would exercise shared input tiles, synchronization and reuse across output elements. The existing row-sum theorem covers independent blocks with a single reduction output each.
