# Running a pretrained mixture of experts: Granite 3.1 1B-A400M

[Granite 3.1 1B-A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-base) is a 1.33B-parameter decoder from IBM: 24 pre-norm blocks of width 1024 with RMSNorm, rotary positions and grouped-query attention (16 query heads over 8 key/value heads), and in place of one MLP a mixture of 32 experts, each a gated SiLU MLP of width 512. A router scores the experts for every token, the 8 with the highest scores run, and their outputs are added with the softmax of those 8 scores as weights. A token therefore uses about 400M of the parameters. It is the smallest pretrained mixture-of-experts language model I found that standard `transformers` runs, and in FP32 it takes 5.3 GB. [The model in Lemma](../examples/granite.py) · [The same model in PyTorch](../examples/torch_granite.py)

This page follows [the one on Qwen](qwen.md), which has the parts the two models share: positions as data, the key/value cache of fixed length, the rotary halves, and how the kernels read weights.

## Choosing experts

Choosing the 8 highest of 32 scores turns numbers into indices. The calculus Lemma compiles to has index inputs, which is how token ids reach an embedding, but no way to compute an index from a real number. So a block is two compiled functions, with the choice made between them in ordinary Python, the way the next token is chosen from the logits:

```python
x, z, scores = attend(x, cos, sin, mask)        # attention, the norm the experts read, the router's 32 scores
chosen = highest(scores.numpy(), 8)             # on the host: the numbers of the 8 highest scores of every row
x = experts(x, z, scores, lm.tensor(chosen))    # those 8 experts and their mixture
```

`chosen` is an index input of `experts`. The experts' weights are a stack of 32 matrices, and the specification reads it at `chosen[t, j]`:

```
def t0[v0:1, v1:8, v2:1024] = sum[v3:1024](layer_gate_up[chosen[0, v1], v2, v3] * z[0, v3])
def t9[v0:1, v1:8] = scores[0, chosen[0, v1]]
```

The weights of the mixture, the softmax over the 8 chosen scores, are computed inside the compiled function from `scores` and `chosen`. What is outside the proof is the choice itself: `highest` is one line of NumPy, and a wrong choice gives a wrong model, as a wrong `argmax` over the logits would.

That costs one trip from the GPU to the host per block, 24 a token.

New in the library for this: `F.routed_linear`, a linear layer picked by index from a stack of them; `F.embedding` for tables of any shape; `Tensor.pick` with one lookup for every element of an index tensor. They lower to constructs the calculus already had. Nothing was added to the calculus, to the CUDA reader or to the prover.

## The CUDA and its proof

As for Qwen, Claude wrote CUDA for each whole function; the front end reads it back into equations and Bend derives the claim that they equal the specification's. [Candidates](../examples/.lemma/), in the directories `arrive-b67d*`, `attend_decode-*`, `experts-*`, `logits-0f4e*` and `logits-c79f*`, `embed-361c*` and `attend-*`.

| Unit | Tensors in the specification | Launches, naive → LLM |
|---|---:|---:|
| `arrive`: one token's embedding and position rows | 8 | 8 → 1 |
| `attend_decode`: attention and the router, one token against a 128-row cache | 61 | 61 → 7 |
| `experts`: the 8 chosen experts of one token | 18 | 18 → 3 |
| `logits`: final norm and the output layer | 10 | 10 → 2 |
| `attend`: attention and the router over a 24-token prompt | 52 | 52 → 8 |
| `experts`: the chosen experts of 24 tokens | 18 | 18 → 4 |

A decode step is 243 launches and 24 choices on the host; the naive lowering would take 1,914 launches.

**One token.** `experts` is three launches. `hidden` gives a block to every (chosen expert, hidden unit): the unit's gate row and up row are 512 rows apart in that expert's matrix, and 32 lanes read both, each taking every 32nd term. `weigh` is the softmax of the 8 chosen scores. `mixture` gives a block to every output: lane (j, r) takes every 32nd term of expert j's row, 8 lanes add an expert's partial sums, and one lane mixes the 8. The kernels read the weights at `chosen[j] * 1024 + ...`, and the reader takes `chosen` for what it is, an index input with values below 32.

**A prompt.** Each token chooses its own 8 experts, so there is no single weight matrix for the 24 rows to share. Kernels written like the ones for one token would read a matrix for every (token, expert) pair: 192 matrices where the block has 32. So `experts` applies every expert to every token, which reads each matrix once, and the mixture then reads the results at the chosen experts only:

```c
for (int j = 0; j < 8; j++) total += t14[t * 8 + j] * ed[(t * 32 + chosen[t * 8 + j]) * 1024 + n];
```

That is four times the arithmetic, for a sixth of the weights read (32 matrices in place of 192). Which of the two forms is faster has not been timed. To the prover the results for the experts nobody chose are private values that nothing reads: it unfolds `ed` at `chosen[t, j]` and arrives at the specification's sum.

Each candidate lifts in a few hundredths of a second and is proved in 0.1 to 5.4 seconds with `LEMMA_STRICT=1`.

## Checking it

So far with random weights only:

- at toy size, the model equals Hugging Face's `GraniteMoeForCausalLM` loaded with the same weights (logits within 5e-8), and an independent NumPy model in the tests;
- at the real widths, on the GPU with the proved kernels, the decode path's logits are within 6e-7 of that NumPy model and those of a 24-token prompt pass within 1.5e-5 (largest logit 17), with the same experts chosen in every block.

The pretrained weights have not been loaded yet, so nothing here has been compared with Hugging Face's own run of the real model, and nothing has been timed. The prompt-pass kernels are written for exactly 24 tokens.
