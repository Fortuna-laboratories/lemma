# Running a pretrained transformer: Qwen2.5-0.5B

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) is a 494M-parameter decoder: 24 pre-norm blocks of width 896 with RMSNorm, rotary positions, grouped-query attention (14 query heads over 2 key/value heads) and a gated SiLU MLP of width 4,864, a final norm, and the embedding table again as the output layer. It is the smallest dense Qwen, with none of the extras of the later ones (Qwen3 adds a norm on every query and key). Lemma runs it from the checkpoint Hugging Face distributes. [The model in Lemma](../examples/qwen.py) · [The same model in PyTorch](../examples/torch_qwen.py)

## What is compiled

The compiled unit is one block. `Qwen` makes a compiled function per layer that closes over that layer's weights:

```python
def compiled_block(layer):
    @lm.compile(loops=False)
    def decode(x, cos, sin, mask, slot, keys_a, keys_b, values):
        return layer.decode(x, cos, sin, mask, slot, keys_a, keys_b, values)
    ...
```

All 24 trace to the same specification, because a weight enters it as `layer_q_weight` whichever layer it belongs to. So there is one CUDA candidate for the block and one proof, and each layer still has its own program on the GPU with its weights resident. The loop over the layers is ordinary Python, and what one block returns stays on the GPU for the next.

Three things about the model are shaped by the calculus:

- **Positions are data.** The core calculus compares indices only for equality, so "row s is visible from row t" is not an index expression. `Positions` holds, for a context of fixed length, every row's rotary cos and sin, the additive causal mask and a one-hot row; a prompt reads the tables whole, and a decode step looks its row up through an index input.
- **The cache has a fixed length.** A decode step writes its key and value where the one-hot row is 1 (`keys + slot * (k - keys)`) and attends over all rows under the mask. Shapes never change while decoding, so nothing is traced or proved again.
- **Rotary halves stay apart.** There is no concatenation in the calculus. The two halves of a rotated query or key are separate tensors, and a score is the sum of the two halves' dot products.

New in the library for this: `Tensor.unflatten`, `F.embedding`, `F.silu` and `F.linear`. They lower to constructs the calculus already had.

## The CUDA and its proof

For each unit an LLM (Claude, here) wrote CUDA for the whole function. The front end reads it back into equations, Bend derives the claim that they equal the specification's, and that text is what runs. [Candidates](../examples/.lemma/), in the directories `arrive-*`, `decode-*`, `logits-*`, `embed-*` and `block-*`.

| Unit | Tensors in the specification | Launches, naive → LLM |
|---|---:|---:|
| `arrive`: one token's embedding and position rows | 7 | 7 → 1 |
| `decode`: one block, one token against a 128-row cache | 71 | 71 → 9 |
| `logits`: final norm and the output layer | 9 | 9 → 2 |
| `block`: one block over a 24-token prompt | 62 | 62 → 9 |

A decode step is 219 launches instead of 1,720. The nine launches of the decode block are:

1. the first norm;
2. queries, keys and values;
3. the cache write, one thread per cache element, each rotating the part of the new key it needs, and the rotated query;
4. the attention weights, one block per head: a lane scores one cached row, then the softmax;
5. the mix of the cached values;
6. the attention output and its residual;
7. the second norm;
8. both halves of the gated hidden layer;
9. the projection back with its residual.

Every matrix-vector product gives a block to an output row: 28 lanes each add 32 terms of the row (64 lanes of 76 terms for the wide one), keep the partial sums in `__shared__` memory, and one lane adds them. The output layer does the same with 8 rows to a block.

Each candidate lifts and is proved in about half a second, with `LEMMA_STRICT=1` (no accept without a derived claim). Proving the block needed nothing new in the prover. Two changes in Lemma came out of it:

- The front end now reads a store such as `p[t * 64 + threadIdx.x]` inside a loop over tokens, in a block's own memory. The lane and the block enter that index separately, so the thread's position is read as those two variables; until now only a condition on the lane did that.
- The numeric cross-check at admission used to refuse a candidate whose outputs differed from the eager result by more than a tolerance relative to each element's own value. One element in one of the 24 layers failed it: 0.0036, off by 1.9e-5, in a tensor whose largest element is 48. That is float32 rounding, not a wrong kernel. The check now allows rounding at the scale of the tensor's largest element, and a mismatch only raises a warning: the gate is the proof.

Two things to know when writing such CUDA. A buffer should hold the specification's tensor whose index form its reader uses: the query projection is stored as `t24`, the unflattened tensor, not as the flat `t23`, because `t23[g * 64 + d + 32]` and the specification's `t23[g * 64 + (d + 32)]` are the same element but not the same expression, and the prover does no arithmetic on indices. And private buffers keep the specification's axes: partial sums of a per-head tensor are declared `2 7 8`, not `14 8`, so that no proof has to divide a head number back into its two axes.

## Checking it against Hugging Face

`examples/torch_qwen.py --reference` runs Hugging Face's own implementation in FP32 on a fixed 24-token prompt and checks the PyTorch twin against it. Lemma is checked against the same numbers:

- next-token logits of the prompt pass within 4e-5 of Hugging Face's, at a largest logit of 20;
- the hidden state after every block within 3e-5 of its largest element;
- 24 greedily generated tokens identical: after "The Eiffel Tower is in Paris. The Colosseum is in Rome. The Brandenburg Gate is in" all three continue " Berlin. The Eiffel Tower, the Colosseum, and the Brandenburg Gate are all located in which".

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B          # about 1 GB, into the Hugging Face cache
PYTHONPATH=. .venv/bin/python -m examples.qwen       # generate with the proved CUDA and compare the tokens
PYTHONPATH=. .venv-torch/bin/python -m examples.torch_qwen --reference /tmp/qwen.npz   # needs transformers
```

The first call of a process traces each layer on the reference interpreter, proves each unit once and compiles the CUDA. Loading the weights, all of that and 47 decode steps take about 8 seconds.

## Timings

RTX 5090, FP32, TF32 off. Each figure is the median of three runs, Lemma and PyTorch alternating, and ends when the next token's id is a Python int on the host. Decode feeds the 24 prompt tokens and 24 generated ones through a 128-row cache, one at a time (141 timed steps per run); the prompt pass is 50 timed calls. [Benchmark](../examples/benchmark_qwen.py)

| | Lemma, proved CUDA | Lemma, naive lowering | `torch.compile` | PyTorch eager | Hugging Face |
|---|---:|---:|---:|---:|---:|
| Decode, per token | 2.54 ms | 24.9 ms | **1.95 ms** | 5.17 ms | 5.01 ms |
| 24-token prompt, one pass | 19.6 ms | 35.1 ms | **3.31 ms** | 5.20 ms | 6.10 ms |

`torch.compile` and PyTorch eager run the twin in `examples/torch_qwen.py`, with the same fixed-length cache as Lemma; the `torch.compile` figure is the better of its default mode and `reduce-overhead` (2.04 and 1.95 ms per token, 3.35 and 3.31 ms for the prompt). Hugging Face is `transformers` with its own growing cache. The naive lowering is not proved against anything: it is the specification itself, one launch per tensor.

**Decode.** One token is one row through the network, so the work is reading the weights: 60 MB per block and 545 MB for the output layer, 2 GB per token. Timed one launch at a time, the kernels that read weights take 82 of a block's 121 microseconds, and the output layer 0.54 ms. They read at 0.7 to 1.0 TB/s, launch included; cuBLAS reads the same matrices at 1.2 to 1.6 TB/s. The difference is the order of the sum. In the proved kernels a lane adds 32 consecutive terms, so the 28 lanes of a row read 28 places 128 bytes apart at each step. cuBLAS has neighbouring lanes read neighbouring floats. Writing the sum that way is `sum over r of (sum over c of term(c * 32 + r))`, with the thread on r, and the prover cannot yet exchange the two sums. That lemma is the next step for decode. The host matters as well: queueing 219 launches from Python takes 1.8 ms per token, about what the GPU needs for the 24 blocks.

The first proved version was 3.76 ms per token. It did all of attention in one block of 1,024 threads with seven barriers, where a single thread's 128-term loops set the pace: 64 microseconds per layer. Spread over many blocks (launches 3 to 5 above) it is 25.

**Prompt pass.** With 24 rows every product is matrix times matrix, and PyTorch's is cuBLAS. A block of the proved kernels takes one output column and loops over the 24 tokens, which reads each weight from memory once but multiplies one pair at a time. A tiled product that keeps a tile of weights in `__shared__` memory for all the tokens is what the README lists as the next experiment; it is not proved yet.
