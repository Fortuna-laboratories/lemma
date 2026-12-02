# Lemma docs

Reference material behind the top-level [README](../README.md).

| Doc | Covers |
|---|---|
| [design.md](design.md) | Governing principle, the PyTorch-style surface, the core calculus that gets formalized |
| [typing.md](typing.md) | Optional static types: typed and mixed examples, axis rules, einops with types |
| [flat-compilation.md](flat-compilation.md) | The six-stage flat pipeline (trace → lower → propose → lift → prove → execute), MLP and row-energy workloads |
| [loops.md](loops.md) | Keeping loops and recursion in the IR, `prove.check`, the transformer replay and its KV-cache proof and GPU schedule |
| [verification-boundaries.md](verification-boundaries.md) | What a proof covers and what remains trusted |
| [pipeline.py](pipeline.py) | Generates `pipeline-{light,dark}.svg` |

## Running

```bash
uv venv --python 3.14 .venv && uv pip install --python .venv/bin/python numpy pytest "cupy-cuda13x[ctk]"
PYTHONPATH=. .venv/bin/python examples/untyped.py     # also typed.py, mixed.py
PYTHONPATH=. .venv/bin/python examples/row_energy.py --benchmark  # needs CUDA and Bend
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

`cupy` is optional; it compiles the kernels through NVRTC. Without it, or with `LEMMA_DEVICE=cpu`, everything runs on the reference interpreter. Changed equations require [Bend](https://github.com/bendlang/bend); identical equations pass by structural comparison. Set `LEMMA_LLM=0` to compile offline from cached proposals.
