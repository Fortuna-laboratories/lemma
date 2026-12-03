# Lemma docs

Reference material behind the top-level [README](../README.md).

| Doc | Covers |
|---|---|
| [guide.md](guide.md) | **Start here.** How to write Lemma code: tensors, grad, modules, optimizers, `@lm.compile`, loops, axis types |
| [design.md](design.md) | Governing principle, the PyTorch-style surface, the core calculus that gets formalized |
| [typing.md](typing.md) | Optional static types: typed and mixed examples, axis rules, einops with types |
| [flat-compilation.md](flat-compilation.md) | The six-stage flat pipeline (trace → lower → propose → lift → prove → execute), MLP and row-energy workloads |
| [loops.md](loops.md) | Keeping loops and recursion in the IR, `prove.check`, the transformer replay and its KV-cache proof and GPU schedule |
| [verification-boundaries.md](verification-boundaries.md) | What a proof covers and what remains trusted |
| [qwen.md](qwen.md) | A pretrained 494M-parameter transformer (Qwen2.5-0.5B): what is compiled, the CUDA and its proof, the check against Hugging Face |
| [granite.md](granite.md) | A pretrained mixture of experts (Granite 3.1 1B-A400M): how experts are chosen, the CUDA and its proof; real weights and timings still to come |
| [pipeline.py](pipeline.py) | Generates `pipeline-{light,dark}.svg` |
| [speedup.py](speedup.py) | Generates `speedup-{light,dark}.svg`, the animated chart at the top of the README |

## Running

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python numpy pytest "cupy-cuda13x[ctk]"
PYTHONPATH=. .venv/bin/python examples/untyped.py     # also typed.py, mixed.py
PYTHONPATH=. .venv/bin/python examples/row_energy.py --benchmark  # needs CUDA and Bend
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

`cupy` is optional; it compiles the kernels through NVRTC. Without it, or with `LEMMA_DEVICE=cpu`, everything runs on the reference interpreter. Changed equations require [Bend](https://github.com/bendlang/bend); identical equations pass by structural comparison. Set `LEMMA_LLM=0` to compile offline from cached proposals.

CUDA that states its own launches (`// lemma: launch ...`) is read with `clang`; any recent version will do and no CUDA SDK is needed. Without clang the LLM is asked for the older format, one kernel per tensor.

The PyTorch side of the benchmarks runs in its own environment, because installing torch next to cupy replaces the NVRTC that Lemma compiles with:

```bash
uv venv --python 3.14 .venv-torch && uv pip install --python .venv-torch/bin/python torch numpy
PYTHONPATH=. .venv-torch/bin/python -m examples.benchmark_torch_compile --backend torch                  # torch.compile; add --torch eager for plain PyTorch
PYTHONPATH=. .venv/bin/python -m examples.benchmark_torch_compile --backend lemma --variant model --candidate-dir examples/proposals/codex
```

The Qwen example reads its weights from the Hugging Face cache (`huggingface-cli download Qwen/Qwen2.5-0.5B`); its reference run against Hugging Face's own implementation also needs `transformers` in `.venv-torch`. See [qwen.md](qwen.md).
