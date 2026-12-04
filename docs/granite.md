# Running a pretrained mixture of experts: Granite 3.1 1B-A400M

[Granite 3.1 1B-A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) is a 1.33B-parameter decoder from IBM: 24 pre-norm blocks of width 1024 with RMSNorm, rotary positions and grouped-query attention (16 query heads over 8 key/value heads), and in place of one MLP a mixture of 32 experts, each a gated SiLU MLP of width 512. A router scores the experts for every token, the 8 with the highest scores run, and their outputs are added with the softmax of those 8 scores as weights. A token therefore uses about 400M of the parameters. It is the smallest pretrained mixture-of-experts language model I found that standard `transformers` runs, and in FP32 it takes 5.3 GB. [The model in Lemma](../examples/granite.py) · [The same model in PyTorch](../examples/torch_granite.py)

This page follows [the one on Qwen](qwen.md), which has the parts the two models share: positions as data, the key/value cache of fixed length, the rotary halves, and how the kernels read weights.

## Choosing experts

Choosing the 8 highest of 32 scores turns numbers into indices. The calculus Lemma compiles to has index inputs, which is how token ids reach an embedding, but no way to compute an index from a real number. What it can compute is the number of each chosen expert, as a number:

```python
def choose(self, scores):                           # scores (rows, 32) -> the chosen experts (rows, 8)
    mine, other = scores.unflatten(-1, (32, 1)), scores.unflatten(-1, (1, 32))
    higher, lower = (other - mine).step(), (mine - other).step()
    rank = (higher + (1.0 - higher - lower) * self.before).sum(-1)      # how many experts come first
    away = rank.unflatten(-1, (1, 32)) - self.place.unflatten(0, (8, 1))
    here = (0.5 - away.relu() - (-away).relu()).step()                  # 1 where the rank is this place
    return einsum("t j e, e -> t j", here, self.number)
```

An expert comes after every expert that scores higher, and after the lower-numbered ones that score the same (`before[e, f]` is 1 where f is below e). So its rank is a count, and the expert in place j of the choice is the one whose rank is j: the sum of the experts' numbers, each times 1 where its rank is j. `step` is 1 above zero and 0 elsewhere. Every value on the way is a small whole number, which float32 holds exactly.

This is part of the compiled attention function and of its proof. A block is still two compiled functions, because the experts read their weights at an index, and between the two one cast turns the numbers into indices:

```python
x, z, scores, numbers = attend(x, cos, sin, mask)   # attention, the norm the experts read, the 32 scores, the 8 chosen
chosen = numbers.as_index(32)                       # numbers to indices, where they are
x = experts(x, z, scores, chosen)                   # those 8 experts and their mixture
```

`Tensor.as_index(bound)` rounds every number to the nearest whole number and keeps it inside the axis. It is not compiled and no proof covers it. On the GPU it is a kernel of a few lines in the runtime (`lemma_as_index` in [gpu.py](../lemma/gpu.py)), trusted the way the copies to and from the device are, and a test holds it to the NumPy definition. Whatever it is given, what comes out is inside the axis, which is what a kernel that reads at those indices assumes. Nothing comes to the host. Before this the choice was a line of NumPy between the two functions, and the host waited for the GPU 24 times a token.

What the proof says is that the kernel computes the specification's `choose`. That `choose` picks the 8 highest scores is a property of the model as written; a test checks it against a sort, equal scores included.

`chosen` is an index input of `experts`. The experts' weights are a stack of 32 matrices, and the specification reads it at `chosen[t, j]`:

```
def t0[v0:1, v1:8, v2:1024] = sum[v3:1024](layer_gate_up[chosen[0, v1], v2, v3] * z[0, v3])
def t9[v0:1, v1:8] = scores[0, chosen[0, v1]]
```

The weights of the mixture, the softmax over the 8 chosen scores, are computed inside the compiled function from `scores` and `chosen`.

New in the library for this: `F.routed_linear`, a linear layer picked by index from a stack of them; `F.embedding` for tables of any shape; `Tensor.pick` with one lookup for every element of an index tensor; `Tensor.step`. They lower to constructs the calculus already had. Nothing was added to the calculus, to the CUDA reader or to the prover. `Tensor.as_index` and its kernel are new in the runtime.

## The CUDA and its proof

As for Qwen, Claude wrote CUDA for each whole function in an interactive session; `lm.compile` did not ask its proposer for it, and what it would find on its own has not been measured. The front end reads the CUDA back into equations and Bend derives the claim that they equal the specification's. [Candidates](../examples/.lemma/), in the directories `arrive-b67d*`, `attend_decode-*`, `experts-*`, `logits-0f4e*` and `logits-c79f*`, `embed-361c*` and `attend-*`.

| Unit | Tensors in the specification | Launches, one per tensor → the LLM's |
|---|---:|---:|
| `arrive`: one token's embedding and position rows | 8 | 8 → 1 |
| `attend_decode`: attention, the router and the choice, one token against a 128-row cache | 82 | 82 → 8 |
| `experts`: the 8 chosen experts of one token | 18 | 18 → 3 |
| `logits`: final norm and the output layer | 10 | 10 → 2 |
| `attend`: attention, the router and the choice over a 24-token prompt | 73 | 73 → 9 |
| `experts`: the chosen experts of 24 tokens | 18 | 18 → 5 |

A decode step is 267 launches of proved kernels and 24 casts; the naive lowering would take 2,418 launches.

**One token.** `experts` is three launches. `hidden` gives a block to every (chosen expert, hidden unit): the unit's gate row and up row are 512 rows apart in that expert's matrix, and 32 lanes read both, each taking every 32nd term. `weigh` is the softmax of the 8 chosen scores. `mixture` gives a block to every output: lane (j, r) takes every 32nd term of expert j's row, 8 lanes add an expert's partial sums, and one lane mixes the 8. The kernels read the weights at `chosen[j] * 1024 + ...`, and the reader takes `chosen` for what it is, an index input with values below 32. The choice is the last launch of `attend_decode`: 32 threads each count the experts that come before their own, and after a barrier 8 of them find the expert whose rank is their place.

**A prompt.** Each token chooses its own 8 experts, so there is no single weight matrix for the 24 rows to share. Kernels written like the ones for one token would read a matrix for every (token, expert) pair: 192 matrices where the block has 32. So `experts` applies every expert to every token, which reads each matrix once, and the mixture then reads the results at the chosen experts only:

```c
for (int j = 0; j < 8; j++) {
    float s = 0.0f;
    for (int p = 0; p < 2; p++) s += pd[p * 786432 + (t * 32 + chosen[t * 8 + j]) * 1024 + n];
    total += t14[t * 8 + j] * s;
}
```

`pd` holds the way back from every expert for every token, in two parts that this loop adds. That is four times the arithmetic, for a sixth of the weights read (32 matrices in place of 192). Which of the two forms is faster has not been timed. To the prover the results for the experts nobody chose are private values that nothing reads: it unfolds `pd` at `chosen[t, j]` and arrives at the specification's sum.

Both products are tiled, the form [Qwen's page](qwen.md) describes: a block computes a 24 by 64 tile of one expert's outputs from half of the terms, with tiles of both operands in shared memory, and every thread keeps 24 sums of its own. For the hidden layer a second launch adds the two halves and applies SiLU. For the way back the mixture adds them, for the chosen experts only.

What decides the speed is how a tile of weights gets into shared memory. Laid out term by term, as in the Qwen kernels, each thread of a warp reads a different row of the matrix, and the launch moves about 0.5 TB of weights a second whatever the tile size. Here the rows of a tile are 33 floats apart: 32 terms and one float of padding. A warp then loads 32 neighbours from memory and stores them in 32 different banks of shared memory, and later reads a column of the tile from 32 different banks. Timed alone, with the weights of 8 blocks in rotation:

| One block, microseconds | Sums over lanes | Tiled, term by term | Tiled, padded rows | cuBLAS, the product alone |
|---|---:|---:|---:|---:|
| Hidden layers: 24 × 32,768 outputs of 1,024 terms | 196 | 262 | 125 | 107 |
| Way back: 24 × 32,768 outputs of 512 terms | 320 | 126 | 64 | 184 |

A slot of shared memory that is never written is not a tensor, and the reader refuses it. So the padding float is written too, with a second copy of the row's first term: slot s holds term `s % 32`. Unfolding the tile under the sum over 32 terms leaves a read at `q % 32` with q below 32. Seeing that this is q needed one more fact in the claim, that a number below b is its own remainder by b; [Verification boundaries](verification-boundaries.md) says where it is stated.

Each candidate lifts in a few hundredths of a second and is proved in 0.1 to 5.5 seconds with `LEMMA_STRICT=1`.

## Checking it

`examples/torch_granite.py --reference` runs Hugging Face's own implementation in FP32 on a fixed 24-token prompt and checks the PyTorch twin against it (logits within 2.4e-5, the same greedy tokens). Lemma, on the GPU with the proved kernels and the pretrained weights, is checked against the same numbers:

- next-token logits of the prompt pass within 4.2e-5 of Hugging Face's, at a largest logit of 31;
- 24 greedily generated tokens identical: after "The Eiffel Tower is in Paris. Big Ben is in London. The Brandenburg Gate is in" all three continue " Berlin. The Eiffel Tower is in Paris. The Brandenburg Gate is in Berlin.";
- no unit raises the numeric cross-check's warning on either path.

```bash
hf download ibm-granite/granite-3.1-1b-a400m-base    # 2.7 GB, into the Hugging Face cache
PYTHONPATH=. .venv/bin/python -m examples.granite     # generate with the proved CUDA and compare the tokens
PYTHONPATH=. .venv-torch/bin/python -m examples.torch_granite --reference /tmp/granite.npz   # needs transformers
```

Before the weights were there, the same was checked with random ones: at toy size the model equals Hugging Face's `GraniteMoeForCausalLM` loaded with the same weights (logits within 5e-8) and an independent NumPy model in the tests; at the real widths the proved kernels are within 6e-7 (one token) and 1.5e-5 (a 24-token prompt) of that NumPy model, with the same experts chosen in every block.

Starting up is slow for a prompt: the first call traces each of the 24 blocks on the reference interpreter, which for 24 rows takes about a minute. Decoding starts in 12 seconds. Either takes 8 GB of host memory: the model's 5.3 GB once, since a large input now goes to the GPU straight from its array instead of through a page-locked copy. The prompt-pass kernels are written for exactly 24 tokens.

## Timings

RTX 5090, FP32, TF32 off. Each entry is the median of three run medians. Lemma and PyTorch ran in alternating processes. Hugging Face ran in the earlier rounds of the same benchmark, and JAX 0.10.1 ran separately on the same GPU. Each timed call ends when the next token ID reaches the host. Decode generates 24 tokens after the 24-token prompt using a 128-row cache (47 steps per sequence, 141 timed steps per run). The prompt pass uses 50 timed calls. [Benchmark](../examples/benchmark_granite.py)

| | Lemma, proved CUDA | Lemma, naive lowering | `torch.compile` | PyTorch eager | Hugging Face | `jax.jit` |
|---|---:|---:|---:|---:|---:|---:|
| Decode, per token | **2.04 ms** | 17.0 ms | 2.31 ms | 6.32 ms | 11.7 ms | 2.12 ms |
| 24-token prompt, one pass | 6.16 ms | 32.9 ms | **5.36 ms** | 6.91 ms | 19.1 ms | 5.52 ms |

The JAX baseline compiles routing, expert evaluation and greedy token selection together. Decode gathers the eight selected experts and updates one row of the KV cache. The prompt pass evaluates all 32 experts. [JAX implementation](../examples/jax_decoder.py)

`torch.compile` and PyTorch eager run the twin in `examples/torch_granite.py`, with the same fixed-length cache as Lemma. The `torch.compile` figure is the better of its default mode and `reduce-overhead` (2.44 and 2.31 ms per token, 5.52 and 5.36 ms for the prompt). For one token the twin gathers the 8 chosen experts' matrices; applying all 32 instead is slower there (4.04 ms compiled, 6.79 eager). For a prompt it applies all 32. Hugging Face is `transformers`' own implementation, which loops over the experts that some token chose.

**Decode.** Lemma takes 12% less time than `torch.compile` and 4% less than `jax.jit`, and is ahead of eager PyTorch (3.1 times) and of Hugging Face (5.7 times). A token is 267 launches of proved kernels and 24 casts, and the host waits for the GPU once, for the token. It was 2.74 ms with the experts chosen on the host: the 24 choices cost 0.3 ms of NumPy a token, and each made the host wait for the GPU. With fixed experts a token takes 1.89 ms, so choosing on the GPU costs 0.15 ms, a launch and a cast per block. Timed one launch at a time before that change, the experts take the most: 28 microseconds for the hidden layers of the 8 chosen experts and 17 for the mixture, per block, then 14 for the three projections of attention.

**Prompt pass.** Lemma is 15% behind `torch.compile` and 12% behind `jax.jit`, and ahead of eager PyTorch. It was 13.7 ms with sums spread over lanes and the choice on the host: 12.5 with the choice on the GPU, 9.5 with the way back tiled term by term, 6.2 with padded tiles for both products. Those two products are still about 190 microseconds a block, 4.5 of the 6.2 ms. What the timings above leave to gain: the padded loads straddle rows, because the padding float is loaded like the others (left unwritten, which the reader refuses, the hidden layers measure 114 microseconds), and cuBLAS takes 107. Whether reading only the chosen experts, a matrix per (token, expert) pair, would be faster than applying all 32 has not been timed.
