# Recurrent architecture coverage

The production loop verifier now proves two ways to write a GRU hidden-state update. One computes `(1-z)*n + z*h`. The other computes `n + z*(h-n)`. The cell computes its reset and update gates from the input, hidden state, weights and biases. The previous verifier declined the second form. The missing arithmetic rule was distributing a minus sign over a sum inside the induction step. Bend checks the resulting certificate. [GRU equations](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRU.html) · [Regression tests](../../tests/test_recurrent_blocks.py)

| Architecture | What was checked |
|---|---|
| GRU | Production source-to-IR induction at 4 and 65,536 tokens. Both certificates replayed, and both used identical induction helpers. Dropping the hidden-state update failed fresh verification and replay. |
| LSTM | Experimental Bend induction on a complete cell with input, forget, output and candidate gates. The claim includes every hidden output and both recurrent states. [LSTM equations](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTM.html) |
| Mamba-1 | Experimental Bend induction on a residual block with input RMSNorm, input projection, two-tap causal depthwise convolution, selective state update, skip, gate and output projection. Both the selective state and the previous convolution input feed the next token. [Reference mixer](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py) |
| Gated DeltaNet | Experimental Bend induction on a single-head residual block with Q/K/V projections, two-tap causal convolution, normalized queries and keys, learned decay and update gates, matrix memory, gated RMSNorm and output projection. [Reference layer](https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py) |
| Chunked Gated DeltaNet recurrent operator | Lean proves that composing the dense affine maps inside each chunk gives every streaming query readout and the same final matrix. The theorem quantifies over both feature dimensions, input tokens, starting state and chunk boundaries, including empty chunks. The gates, keys, queries and values are supplied per token. Reversing the matrix composition broke the induction step. [Theorem](ChunkedDelta.lean) |

For the three coupled-state cells, the experiment traces both one-token implementations and asks the production flat verifier to prove equality of every returned tensor. A second Bend file feeds the actual hidden and cache outputs back into the corresponding inputs and derives equality of the entire history by induction on token count. The feature axes are fixed for these three fixtures. The model weights, initial state, token values and sequence length vary freely. The full file uses the same Bend type-checking mode as the production flat gate. The standalone scan induction also passes Bend's mathematical verdict. The production compiler still declines the ordinary two-state LSTM loop. The coupled-state check is a separate experiment. [Block implementations](recurrent_blocks.py) · [Certificate generator](token_scan.py) · [Induction](TokenScan.bend)

All three coupled-state checks rejected a version that emitted the correct first output and returned a stale cell or convolution cache. Continuing with the next token gave a different output in each case. Independent NumPy equations checked every row and continuation after 0, 1, 4 and 8 tokens using nonzero initial caches. The eight-token GRU and LSTM runs also agreed with PyTorch's built-in cells to within `3e-16` in float64. The Mamba and Gated DeltaNet blocks used small deterministic weights.

## Pretrained decoders

The CPU run used all 24 layers of each model and the repository's 24-token prompt. It checked the final prefill logits and all vocabulary logits after each single-token cached decode against a separately loaded Hugging Face model in float32. Each compiled unit ran once to specialize and again through the installed executor. The run enabled `loops=True` and strict checking, and loaded the bundled CUDA candidates into a fresh cache. The CPU interpreter executed their lifted equations. [Checkpoint check](check_checkpoints.py)

| Checkpoint | Verified kernel specializations | Largest prefill logit error | Largest cached-decode logit error | Top-token matches |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, `060db649` | 52 | 0.0000539 | 0.0000845 | 24/24 |
| Granite-3.1-1b-a400m-base, `408b6e90` | 100 | 0.0000174 | 0.0000443 | 24/24 |

All logits passed `rtol=2e-4, atol=2e-3`. Kernel proofs apply to the individual compiled units. The comparison with Hugging Face exercises the complete decoders on this prompt, including Granite's expert routing.

Granite initially chose the same top token at all 24 positions, despite a maximum cached-decode logit error of 0.744. The compiler shortened the exact RMSNorm coefficient `1/1024` to `0.00098` and the exact attention coefficient `1/64` to `0.0156`. These decimals round back in bfloat16 and differ in float32. On the first layer alone, two of the 24 tokens selected a different set of experts. Preserving exact binary scales removed both routing discrepancies and reduced the maximum cached-decode logit error to 0.0000443. A regression asks the verifier to reject a candidate that substitutes the rounded RMSNorm coefficient. [Literal normalization](../../lemma/core.py) · [Regression test](../../tests/test_dtypes.py)

## Other repository architectures

The architecture suite also exercised linear readout, residual MLP, attention pooling, temporal convolution, streaming sum pooling, MNIST MLP, LeNet, image ResNet and the transformer encoder. The existing causal-convolution, gated-scan, spiking-neuron, transformer-cache and JAX decoder tests ran alongside these checks. These are correctness tests. The new recurrent checks use structured loops. [JAX architecture matrix](../../tests/test_xla_architectures.py) · [Earlier recurrent results](recurrent-results.md)

## Reproduction

Run the regression tests from the repository root with Bend and Lean 4 on the path.

```bash
PYTHONPATH=. python -m pytest -q tests/test_recurrent_blocks.py tests/test_recurrent_step_lowering.py
bend experiments/cache_induction/TokenScan.bend --verdict
lean -DwarningAsError=true experiments/cache_induction/ChunkedDelta.lean
```

With the checkpoint files already downloaded, run the first command in a Transformers/PyTorch environment and the second in a Lemma environment. Use the same directory for both commands. The reference array records the checkpoint revision and prompt.

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=. python experiments/cache_induction/check_checkpoints.py qwen /tmp/lemma-checkpoints --reference
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiments/cache_induction/check_checkpoints.py qwen /tmp/lemma-checkpoints
```

Replace `qwen` with `granite` for the mixture-of-experts run.
