"""Where Granite 3.1 1B-A400M's weights are and how to read them, with NumPy alone.

Shared by the Lemma model (examples/granite.py) and its PyTorch twin
(examples/torch_granite.py), so both start from the same float32 values.
"""
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

from examples.qwen_weights import read_safetensors

REPO = "ibm-granite/granite-3.1-1b-a400m-base"

# A fixed prompt of 24 tokens, its token ids, and the 24 tokens Hugging Face's own implementation
# then generates greedily in float32 (examples/torch_granite.py --reference reproduces them).
PROMPT = "The Eiffel Tower is in Paris. Big Ben is in London. The Brandenburg Gate is in"
PROMPT_TOKENS = (1318, 516, 2937, 342, 394, 2118, 438, 328, 2716, 297, 32, 7758, 17676, 438, 328, 43908, 32, 886, 32559,
                 272, 42546, 37796, 438, 328)
CONTINUATION = " Berlin. The Eiffel Tower is in Paris. The Brandenburg Gate is in Berlin."
CONTINUATION_TOKENS = (20859, 1800, 32, 886, 516, 2937, 342, 394, 2118, 438, 328, 2716, 297, 32, 886, 32559, 272, 42546,
                       37796, 438, 328, 20859, 1800, 32)

# The checkpoint predates the names the current `transformers` gives the experts.
RENAMED = {"block_sparse_moe.input_linear.weight": "block_sparse_moe.experts.gate_up_proj",
           "block_sparse_moe.output_linear.weight": "block_sparse_moe.experts.down_proj",
           "block_sparse_moe.router.layer.weight": "block_sparse_moe.router.weight"}


@dataclass(frozen=True)
class Config:
    """config.json of ibm-granite/granite-3.1-1b-a400m-base. Smaller values make a toy
    model of the same shape."""
    vocab: int = 49152
    width: int = 1024
    layers: int = 24
    heads: int = 16
    kv_heads: int = 8
    hidden: int = 512               # of one expert
    experts: int = 32
    chosen: int = 8                 # experts per token
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1.5e6
    embedding_multiplier: float = 12.0
    attention_multiplier: float = 0.015625
    residual_multiplier: float = 0.22
    logits_scaling: float = 6.0

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


def random_weights(config: Config, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights under the model's names, for a toy model."""
    rng = np.random.default_rng(seed)
    kv = config.kv_heads * config.head_dim

    def matrix(*shape):
        return rng.normal(0, shape[-1] ** -0.5, shape).astype(np.float32)

    def vector(n, mean=0.0):
        return rng.normal(mean, 0.1, n).astype(np.float32)

    out = {"model.embed_tokens.weight": rng.normal(0, 0.1, (config.vocab, config.width)).astype(np.float32),
           "model.norm.weight": vector(config.width, 1.0)}
    for n in range(config.layers):
        p = f"model.layers.{n}."
        out |= {p + "input_layernorm.weight": vector(config.width, 1.0),
                p + "post_attention_layernorm.weight": vector(config.width, 1.0),
                p + "self_attn.q_proj.weight": matrix(config.width, config.width),
                p + "self_attn.k_proj.weight": matrix(kv, config.width),
                p + "self_attn.v_proj.weight": matrix(kv, config.width),
                p + "self_attn.o_proj.weight": matrix(config.width, config.width),
                p + "block_sparse_moe.router.weight": matrix(config.experts, config.width),
                p + "block_sparse_moe.experts.gate_up_proj": matrix(config.experts, 2 * config.hidden, config.width),
                p + "block_sparse_moe.experts.down_proj": matrix(config.experts, config.width, config.hidden)}
    return out


def find_weights() -> list[str]:
    """The safetensors files of the downloaded snapshot. GRANITE_WEIGHTS names their
    directory directly; otherwise it is looked up in the Hugging Face cache."""
    given = os.environ.get("GRANITE_WEIGHTS")
    if given:
        found = sorted(Path(given).glob("*.safetensors"))
    else:
        hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
        snapshots = sorted(hub.glob(f"models--{REPO.replace('/', '--')}/snapshots/*"))
        found = sorted(snapshots[-1].glob("*.safetensors")) if snapshots else []
    if not found:
        raise FileNotFoundError(f"{REPO} is not downloaded. Run `huggingface-cli download {REPO}` or set "
                                "GRANITE_WEIGHTS to the directory with its safetensors files")
    return [str(f) for f in found]


def read_weights(files=None) -> dict[str, np.ndarray]:
    """Every tensor of the checkpoint as float32, under the model's current names."""
    out = {}
    for path in files or find_weights():
        for name, values in read_safetensors(path).items():
            for old, new in RENAMED.items():
                if name.endswith(old):
                    name = name[:-len(old)] + new
            out[name] = values
    return out
