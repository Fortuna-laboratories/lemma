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

| Unit | Tensors in the specification | Launches, naive → LLM |
|---|---:|---:|
| `arrive`: one token's embedding and position rows | 8 | 8 → 1 |
| `attend_decode`: attention, the router and the choice, one token against a 128-row cache | 82 | 82 → 8 |
| `experts`: the 8 chosen experts of one token | 18 | 18 → 3 |
| `logits`: final norm and the output layer | 10 | 10 → 2 |
| `attend`: attention, the router and the choice over a 24-token prompt | 73 | 73 → 9 |
| `experts`: the chosen experts of 24 tokens | 18 | 18 → 4 |

A decode step is 267 launches of proved kernels and 24 casts; the naive lowering would take 2,418 launches.

**One token.** `experts` is three launches. `hidden` gives a block to every (chosen expert, hidden unit): the unit's gate row and up row are 512 rows apart in that expert's matrix, and 32 lanes read both, each taking every 32nd term. `weigh` is the softmax of the 8 chosen scores. `mixture` gives a block to every output: lane (j, r) takes every 32nd term of expert j's row, 8 lanes add an expert's partial sums, and one lane mixes the 8. The kernels read the weights at `chosen[j] * 1024 + ...`, and the reader takes `chosen` for what it is, an index input with values below 32. The choice is the last launch of `attend_decode`: 32 threads each count the experts that come before their own, and after a barrier 8 of them find the expert whose rank is their place.

**A prompt.** Each token chooses its own 8 experts, so there is no single weight matrix for the 24 rows to share. Kernels written like the ones for one token would read a matrix for every (token, expert) pair: 192 matrices where the block has 32. So `experts` applies every expert to every token, which reads each matrix once, and the mixture then reads the results at the chosen experts only:

```c
for (int j = 0; j < 8; j++) total += t14[t * 8 + j] * ed[(t * 32 + chosen[t * 8 + j]) * 1024 + n];
```

That is four times the arithmetic, for a sixth of the weights read (32 matrices in place of 192). Which of the two forms is faster has not been timed. To the prover the results for the experts nobody chose are private values that nothing reads: it unfolds `ed` at `chosen[t, j]` and arrives at the specification's sum.

The way back to the model width is a tiled product, the form [Qwen's page](qwen.md) describes: a block computes a 24 by 32 tile of one expert's outputs, with tiles of both operands in shared memory, and every thread keeps 24 sums of its own. The hidden layer is sums spread over lanes.

Each candidate lifts in a few hundredths of a second and is proved in 0.1 to 5.4 seconds with `LEMMA_STRICT=1`.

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

Not yet re-measured together since the experts are chosen on the GPU and the way back is tiled: Lemma alone now measures 2.04 ms a token and 9.5 ms for the prompt pass. The table and the two paragraphs under it are from before those changes.

RTX 5090, FP32, TF32 off. Each entry is the median of three run medians. Lemma and PyTorch ran in alternating processes, and JAX 0.10.1 ran separately on the same GPU. Each timed call ends when the next token ID reaches the host. Decode generates 24 tokens after the 24-token prompt using a 128-row cache (47 steps per sequence, 141 timed steps per run). The prompt pass uses 50 timed calls. [Benchmark](../examples/benchmark_granite.py)

| | Lemma, proved CUDA | Lemma, naive lowering | `torch.compile` | PyTorch eager | Hugging Face | `jax.jit` |
|---|---:|---:|---:|---:|---:|---:|
| Decode, per token | 2.74 ms | 17.4 ms | 2.31 ms | 6.31 ms | 11.7 ms | **2.12 ms** |
| 24-token prompt, one pass | 13.7 ms | 32.5 ms | **5.37 ms** | 6.89 ms | 19.1 ms | 5.52 ms |

The JAX baseline compiles routing, expert evaluation and greedy token selection together. Decode gathers the eight selected experts and updates one row of the KV cache. The prompt pass evaluates all 32 experts. [JAX implementation](../examples/jax_decoder.py)

`torch.compile` and PyTorch eager run the twin in `examples/torch_granite.py`, with the same fixed-length cache as Lemma. The `torch.compile` figure is the better of its default mode and `reduce-overhead` (2.44 and 2.31 ms per token, 5.50 and 5.37 ms for the prompt). For one token the twin gathers the 8 chosen experts' matrices; applying all 32 instead is slower there (4.04 ms compiled, 6.79 eager). For a prompt it applies all 32. Hugging Face is `transformers`' own implementation, which loops over the experts that some token chose.

**Decode.** Lemma is 19% behind `torch.compile` and ahead of eager PyTorch (2.3 times) and of Hugging Face (4.3 times). A token is 243 launches and 24 choices on the host. Timed one launch at a time, the experts take the most: 28 microseconds for the hidden layers of the 8 chosen experts and 17 for the mixture, per block, then 14 for the three projections of attention. A choice costs 12 microseconds once its scores are ready, 0.3 ms a token; it also makes the host wait for the GPU 24 times a token, where Qwen's decode waits once. A way to choose inside the compiled function would need the calculus to compute an index from numbers, which it cannot do.

**Prompt pass.** Here Lemma is 2.5 times behind `torch.compile`. Of 13.9 ms, 10.9 are the two launches that apply all 32 experts to all 24 tokens (`hidden` 201 microseconds a block, `widen` 254): 1.2 billion multiply-adds a block, written as sums spread over lanes. That is the form a tiled product with several outputs per thread ([Qwen's page](qwen.md)) is faster for, and these kernels have not been rewritten that way yet. Whether reading only the chosen experts, a matrix per (token, expert) pair, would be faster than applying all 32 has not been timed.
