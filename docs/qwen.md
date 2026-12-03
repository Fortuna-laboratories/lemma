# Running a pretrained transformer: Qwen2.5-0.5B

[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) is a 494M-parameter decoder: 24 pre-norm blocks of width 896 with RMSNorm, rotary positions, grouped-query attention (14 query heads over 2 key/value heads) and a gated SiLU MLP of width 4,864, a final norm, and the embedding table again as the output layer. It is the smallest dense Qwen, with none of the extras of the later ones (Qwen3 adds a norm on every query and key). Lemma runs it from the checkpoint Hugging Face distributes. [The model in Lemma](../examples/qwen.py) · [The same model in PyTorch](../examples/torch_qwen.py)

## What is compiled

The compiled unit is one block. `Qwen` makes a compiled function per layer that closes over that layer's weights:

```python
def compiled_block(layer):
    @lm.compile(model="ai-lab/model", effort="high", loops=False)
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

For each unit Claude wrote CUDA for the whole function, in an interactive session: over a day, with a profiler and many attempts, and with the changes to the verifier listed below made so that it could prove them. `lm.compile` did not ask its proposer for these kernels, and what it would find on its own has not been measured. The front end reads the CUDA back into equations, Bend derives the claim that they equal the specification's, and that text is what runs. [Candidates](../examples/.lemma/), in the directories `arrive-*`, `decode-*`, `logits-*`, `embed-*` and `block-*`.

| Unit | Tensors in the specification | Launches, naive → LLM |
|---|---:|---:|
| `arrive`: one token's embedding and position rows | 7 | 7 → 1 |
| `decode`: one block, one token against a 128-row cache | 71 | 71 → 9 |
| `logits`: final norm and the output layer | 9 | 9 → 2 |
| `block`: one block over a 24-token prompt | 62 | 62 → 10 |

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

Every matrix-vector product gives a block to an output row. Lane r of the block adds every 32nd term of the row, the terms at `c * 32 + r`, so at each step the 32 lanes read 32 neighbouring weights; the partial sums go to `__shared__` memory and one lane adds them. The prompt-pass kernels do the same for all 24 tokens with 112 lanes to an output, so that enough short loops are running to keep the GPU busy. Their last product, back to the model width, is a tiled matrix product with several outputs per thread (below).

Each candidate lifts and is proved in about half a second, with `LEMMA_STRICT=1` (no accept without a derived claim). Four changes in Lemma came out of these kernels (the tiled product at the end of this page brought more):

- **The prover can exchange two sums.** A lane that adds every 32nd term computes `sum over c of term(c * 32 + r)`, and the row is the sum of those over r. The prover knew the other order, a sum taken in blocks of consecutive terms. `sum_swap` in [Lemmas.bend](../lemma/bend/Lemmas.bend) states that two nested sums may be exchanged and is proved there by induction, with `sum_add` and `sum_zero`; the normal form in [normal.py](../lemma/normal.py) uses it to turn the lane form into the block form it already merges. Nothing was added to what is trusted: the claim, the axioms and the hypotheses are as before.
- **The front end reads a store such as `p[t * 64 + threadIdx.x]`** inside a loop over tokens, in a block's own memory. The lane and the block enter that index separately, so the thread's position is read as those two variables; until now only a condition on the lane did that.
- **The numeric cross-check only warns.** It used to refuse a candidate whose outputs differed from the eager result by more than a tolerance relative to each element's own value. One element in one of the 24 layers failed it: 0.0036, off by 1.9e-5, in a tensor whose largest element is 48. That is float32 rounding, not a wrong kernel. The check now allows rounding at the scale of the tensor's largest element, and a mismatch raises a warning: the gate is the proof.
- **Launches go straight to the driver.** A call that leaves its results on the GPU lays out each launch's parameter block once and hands it to the driver, filling in only the addresses that change. That took the host time of a decode step from 1.8 to 1.2 ms.

Two things to know when writing such CUDA. A buffer should hold the specification's tensor whose index form its reader uses: the query projection is stored as `t24`, the unflattened tensor, not as the flat `t23`, because `t23[g * 64 + d + 32]` and the specification's `t23[g * 64 + (d + 32)]` are the same element but not the same expression, and the prover does no arithmetic on indices. And private buffers keep the specification's axes: partial sums of a per-head tensor are declared `2 7 8`, not `14 8`, so that no proof has to divide a head number back into its two axes.

## Checking it against Hugging Face

`examples/torch_qwen.py --reference` runs Hugging Face's own implementation in FP32 on a fixed 24-token prompt and checks the PyTorch twin against it. Lemma is checked against the same numbers:

- next-token logits of the prompt pass within 6e-5 of Hugging Face's, at a largest logit of 20;
- the hidden state after every block within 3e-6 of its largest element;
- 24 greedily generated tokens identical: after "The Eiffel Tower is in Paris. The Colosseum is in Rome. The Brandenburg Gate is in" all three continue " Berlin. The Eiffel Tower, the Colosseum, and the Brandenburg Gate are all located in which".

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B          # about 1 GB, into the Hugging Face cache
PYTHONPATH=. .venv/bin/python -m examples.qwen       # generate with the proved CUDA and compare the tokens
PYTHONPATH=. .venv-torch/bin/python -m examples.torch_qwen --reference /tmp/qwen.npz   # needs transformers
```

The first call of a process traces each layer on the reference interpreter, proves each unit once and compiles the CUDA. Loading the weights, all of that and 47 decode steps take about 5 seconds. No layer raises the numeric cross-check's warning on either path.

## Timings

RTX 5090, FP32, TF32 off. Each entry is the median of three run medians. Lemma and PyTorch ran in alternating processes, and JAX 0.10.1 ran separately on the same GPU. Each timed call ends when the next token ID reaches the host. Decode generates 24 tokens after the 24-token prompt using a 128-row cache (47 steps per sequence, 141 timed steps per run). The prompt pass uses 50 timed calls. [Benchmark](../examples/benchmark_qwen.py)

| | Lemma, proved CUDA | Lemma, naive lowering | `torch.compile` | PyTorch eager | Hugging Face | `jax.jit` |
|---|---:|---:|---:|---:|---:|---:|
| Decode, per token | **1.88 ms** | 24.4 ms | 1.95 ms | 5.05 ms | 4.97 ms | 2.13 ms |
| 24-token prompt, one pass | 3.29 ms | 34.6 ms | 3.10 ms | 4.87 ms | 5.74 ms | **2.78 ms** |

The JAX baseline compiles the full prompt or one decode step, including greedy token selection. The checkpoint weights stay on the GPU and each decode step updates one cache row. [JAX implementation](../examples/jax_decoder.py)

`torch.compile` and PyTorch eager run the twin in `examples/torch_qwen.py`, with the same fixed-length cache as Lemma; the `torch.compile` figure is the better of its default mode and `reduce-overhead` (2.02 and 1.95 ms per token, 3.19 and 3.10 ms for the prompt). Hugging Face is `transformers` with its own growing cache. The naive lowering is not proved against anything: it is the specification itself, one launch per tensor.


**Decode.** One token is one row through the network, so the work is reading the weights: 60 MB per block and 545 MB for the output layer, 2 GB per token. What matters is the order of the sum. The first proved kernels had a lane add 32 consecutive terms, so the lanes of a row read places 128 bytes apart at each step, and they read at about 1 TB/s. With the thread on the fast index, neighbouring lanes read neighbouring floats, which is how cuBLAS reads: the output layer takes 0.33 ms for its 545 MB, 1.67 TB/s, where cuBLAS takes 0.34. That form needed the prover to exchange two sums.

How decode got here, per token: 3.76 ms with all of attention in one block of 1,024 threads, where a single thread's 128-term loops set the pace (64 microseconds per layer); 2.54 ms with attention spread over many blocks (25 microseconds); 2.18 ms with neighbouring lanes reading neighbouring weights; 1.88 ms with launches handed straight to the driver. The GPU is now the limit: the host queues a token's 219 launches in 1.2 ms.

**Prompt pass.** With 24 rows every product is matrix times matrix, and PyTorch's is cuBLAS. A block of the proved kernels takes one output column, so its weight row comes from memory once, and each lane loops over the 24 tokens. Three steps took it from 19.6 ms to 3.29: neighbouring lanes reading neighbouring weights (5.8 ms); more lanes to an output, 112 for the 896-term sums and 128 for the 4,864-term one (3.66 ms), which matters because one lane's loop is a chain of dependent additions, and the GPU only stays busy when there are enough such loops to switch between; and the last product, back to the model width, as a tiled product with several outputs per thread (3.29 ms). Timed one launch at a time, the gated layer's launch, which computes two products, takes 58 of a block's 170 microseconds, and the product back takes 38 in its two launches where it took 50.

PyTorch is still ahead here, 3.10 ms against 3.29.

**The tiled product.** The classic way to multiply matrices on a GPU keeps tiles of both operands in `__shared__` memory and synchronizes inside its loop over tiles. Lemma can now read and prove that form: a loop with barriers inside is a sum over tiles, the memory it rewrites has the loop counter as an axis, and a lane taken apart with `/` and `%` gives the row and the column of a thread ([test kernel](../tests/test_kernels.py), `TILED`; the proof uses the block-sum lemma and one new fact, division with remainder). At 24 tokens it does not pay, so the prompt pass keeps the kernels above: written without constraints and timed alone, a strip-tiled product takes 65 microseconds against 57 for the 4,864-column product, and 310 against 49 for the 896-column one, where one thread per output is too few threads. More rows take a two-dimensional grid of tiles, where a shared tile has five axes (tile row, tile column, tile, row, column). The claim used to allow a tensor four; in [Kernel.bend](../lemma/bend/Kernel.bend) a real tensor is now read at a list of indices, one for each axis, and its three laws are proved again in that form (`TILED_2D` in the same tests). That holds for inputs and outputs as for the tensors a program defines; only an index input, such as the token ids, still has at most two axes.

What that buys at many rows, measured the same way at 256: the kernels of the prompt pass keep rows × lanes partial sums in a block's `__shared__` memory, so they stop building after a few dozen rows (35 for the kernel with three products; 256 rows would need 112 KB of the 48 a block has). The tiled form builds at any number of rows, but with one output per thread it is not fast: about 510 microseconds against 68 for cuBLAS on the 4,864-column product, 700 against 90 on the 896-column one.

**Several outputs per thread.** Fast GPU matrix products keep a small tile of outputs in each thread's registers, so that a value loaded from `__shared__` memory is used several times. In CUDA that is an array of the thread's own, `float c[6]`, added to in loops over its index inside the loop over the terms, and stored in loops over the same index. Lemma reads that now: a loop that writes a thread's array at its counter is read once, for any element, so the array is one expression of the position, as `__shared__` memory in a loop over tiles has the loop's counter as an axis. Inside a sum, `c[a * 2 + b] += e` adds a term to every element, as `s += e` does to a float. At the store the array's index is one more digit of the output's position, next to the block and the lane, so the kernel reads as the same product tiled in both directions and the same proof applies ([test kernels](../tests/test_kernels.py), `REGISTERS` and `PARTS`). Three things were added for it:

- the reading rule, in [kernels.py](../lemma/kernels.py), which is trusted. It holds when the iterations of such a loop do not depend on each other, so the reader checks that the counters name every element exactly once, that the loop reads no array it writes, whichever names reach it, and that it assigns nothing else declared outside it. A loop that does not meet this is executed iteration by iteration, as before;
- one fact about indices, in [ipoly.py](../lemma/ipoly.py), also trusted: two neighbouring digits of a number are one digit of the larger base, `(y / m % n) * m + y % m = y % (m * n)`, checked against integers at every point of small ranges;
- a sum taken in three levels in the prover, which is not trusted: blocks that each sum one part of the terms, tile by tile, and a second launch that adds the parts. Addition of indices is associative (`add_assoc_nat`, proved in [Lemmas.bend](../lemma/bend/Lemmas.bend)), so the position is grouped and the levels merge one after the other.

Timed alone with 48 different weight matrices in rotation, as cold as the model's are: at 256 rows 103 microseconds for either product, against 513 and 695 with one output per thread and 68 and 90 for cuBLAS; at 24 rows 33 and 36, against 56 and 49 for the lane sums above and 28 and 31 for cuBLAS. In the prompt pass itself only the product back to the model width gained (50 to 38 microseconds). The gated layer computes two products that share an input in one launch of lane sums, 58 microseconds for both, and tiled it was slower in every form tried: one launch for both products, or one each. A prompt of several hundred tokens is where this form is needed, and no such prompt has been run yet: its other kernels would have to be written for that many rows.
