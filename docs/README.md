# Lemma docs

Reference material behind the top-level [README](../README.md).

| Doc | Covers |
|---|---|
| [guide.md](guide.md) | **Start here.** How to write Lemma code: tensors, grad, modules, optimizers, `@lm.compile`, loops, axis types |
| [design.md](design.md) | Governing principle, the PyTorch-style surface, the core calculus that gets formalized |
| [typing.md](typing.md) | Optional static types: typed and mixed examples, axis rules, einops with types |
| [flat-compilation.md](flat-compilation.md) | The six-stage flat pipeline (trace → lower → propose → lift → prove → execute), MLP and row-energy workloads |
| [loops.md](loops.md) | Keeping loops and recursion in the IR, `prove.check`, the transformer replay and the provers that compare two loop programs |
| [verification-boundaries.md](verification-boundaries.md) | What a proof covers and what remains trusted |
| [xla.md](xla.md) | JAX candidates: the StableHLO reader, `xla.compile`, `lemma equiv` |
| [torch.md](torch.md) | PyTorch programs: the Core ATen reader, `lemma.torch.prove_pair`, `lemma equiv` on PyTorch files |
| [../lemma/AGENT_GUIDE.md](../lemma/AGENT_GUIDE.md) | Using the verifier from any coding agent (Claude Code, Codex): `lemma spec`, `lemma verify`, `lemma prover`, `lemma equiv`; also printed by `lemma guide` |
| [false-negatives.md](false-negatives.md) | What to do when the verifier rejects a valid kernel (`.lemma/prover/` overlay, `propose_proof()`, and Tier 1 PRs) |
| [qwen.md](qwen.md) | A pretrained 494M-parameter transformer (Qwen2.5-0.5B): what is compiled, the CUDA and its proof, the check against Hugging Face |
| [granite.md](granite.md) | A pretrained mixture of experts (Granite 3.1 1B-A400M): how experts are chosen, the CUDA and its proof; real weights and timings still to come |
| [pipeline.py](pipeline.py) | Generates `pipeline-{light,dark}.svg` |
| [speedup.py](speedup.py) | Generates `speedup-{light,dark}.svg`, the animated chart at the top of the README |

## Running

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python -e ".[cuda,dev]"
PYTHONPATH=. .venv/bin/python examples/untyped.py     # also typed.py, mixed.py
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

`cupy` is optional; it compiles the kernels through NVRTC. Without it, or with `LEMMA_DEVICE=cpu`, everything runs on the reference interpreter. Changed equations require [Bend](https://github.com/bendlang/bend); identical equations pass by structural comparison. Set `LEMMA_LLM=0` to compile offline from cached proposals.

CUDA that states its own launches (`// lemma: launch ...`) is read with clang, through the `libclang` wheel from PyPI, a dependency of Lemma. `tests/test_libclang.py` checks it against the clang program when one is installed.

The PyTorch side of the benchmarks runs in its own environment, because installing torch next to cupy replaces the NVRTC that Lemma compiles with:

```bash
uv venv --python 3.14 .venv-torch && uv pip install --python .venv-torch/bin/python torch numpy
PYTHONPATH=. .venv-torch/bin/python -m examples.benchmark_torch_compile --backend torch                  # torch.compile; add --torch eager for plain PyTorch
PYTHONPATH=. .venv/bin/python -m examples.benchmark_torch_compile --backend lemma --variant model --candidate-dir examples/proposals/codex
```

All five cross-framework benchmarks accept `--backend jax`. The RTX 5090 results use JAX 0.10.1 with FP32 inputs and the highest matmul precision. These commands use a separate environment in the repository root.

```bash
uv venv --python 3.13 .venv-jax
uv pip install --python .venv-jax/bin/python "jax[cuda13]==0.10.1"
.venv-jax/bin/python -m examples.benchmark_torch_compile --backend jax --suite historical
.venv-jax/bin/python -m examples.benchmark_torch_compile --backend jax --suite small
.venv-jax/bin/python -m examples.benchmark_transformer --backend jax
.venv/bin/python -m examples.benchmark_training --backend lemma  # writes the shared weights and batch
.venv-jax/bin/python -m examples.benchmark_training --backend jax
.venv-jax/bin/python -m examples.benchmark_qwen --backend jax --mode decode
.venv-jax/bin/python -m examples.benchmark_granite --backend jax --mode decode
```

For either architecture suite on CPU, install `jax==0.10.1` and pass `--device cpu`. The GPU suites report `host` for a round trip including transfers, `resident` for a synchronized call on fresh device inputs, and `warm` for repeated calls on the same device inputs. Every fixture is checked against the NumPy reference. The training runner reports compilation in the first step and reads the loss after every update.

For the pretrained models, `--mode forward` times the full prompt. Decode uses a 128-row KV cache by default. Both modes read the same checkpoints as Lemma and check the predicted token IDs against the Hugging Face reference.

The Qwen example reads its weights from the Hugging Face cache (`huggingface-cli download Qwen/Qwen2.5-0.5B`); its reference run against Hugging Face's own implementation also needs `transformers` in `.venv-torch`. See [qwen.md](qwen.md).
