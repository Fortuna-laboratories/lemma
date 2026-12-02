"""Where Qwen2.5-0.5B's weights are and how to read them, with NumPy alone.

Shared by the Lemma model (examples/qwen.py) and its PyTorch twin
(examples/torch_qwen.py), so both start from the same float32 values.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct

import numpy as np

REPO = "Qwen/Qwen2.5-0.5B"

# A fixed prompt, its token ids, and the 24 tokens Hugging Face's own implementation then
# generates greedily in float32 (examples/torch_qwen.py --reference reproduces them).
PROMPT = "The Eiffel Tower is in Paris. The Colosseum is in Rome. The Brandenburg Gate is in"
PROMPT_TOKENS = (785, 468, 3092, 301, 21938, 374, 304, 12095, 13, 576, 4254, 436, 325, 372, 374, 304, 21718, 13,
                 576, 16430, 54385, 29243, 374, 304)
CONTINUATION = " Berlin. The Eiffel Tower, the Colosseum, and the Brandenburg Gate are all located in which"
CONTINUATION_TOKENS = (19846, 13, 576, 468, 3092, 301, 21938, 11, 279, 4254, 436, 325, 372, 11, 323, 279, 16430,
                       54385, 29243, 525, 678, 7407, 304, 892)


@dataclass(frozen=True)
class Config:
    """config.json of Qwen/Qwen2.5-0.5B. Smaller values make a toy model of the same shape."""
    vocab: int = 151936
    width: int = 896
    layers: int = 24
    heads: int = 14
    kv_heads: int = 2
    hidden: int = 4864
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


def random_weights(config: Config, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights under the checkpoint's names, for a toy model."""
    rng = np.random.default_rng(seed)
    kv = config.kv_heads * config.head_dim

    def matrix(rows, cols):
        return rng.normal(0, cols ** -0.5, (rows, cols)).astype(np.float32)

    def vector(n, mean=0.0):
        return rng.normal(mean, 0.1, n).astype(np.float32)

    out = {"model.embed_tokens.weight": rng.normal(0, 1, (config.vocab, config.width)).astype(np.float32),
           "model.norm.weight": vector(config.width, 1.0)}
    for n in range(config.layers):
        p = f"model.layers.{n}."
        out |= {p + "input_layernorm.weight": vector(config.width, 1.0),
                p + "post_attention_layernorm.weight": vector(config.width, 1.0),
                p + "self_attn.q_proj.weight": matrix(config.width, config.width),
                p + "self_attn.q_proj.bias": vector(config.width),
                p + "self_attn.k_proj.weight": matrix(kv, config.width), p + "self_attn.k_proj.bias": vector(kv),
                p + "self_attn.v_proj.weight": matrix(kv, config.width), p + "self_attn.v_proj.bias": vector(kv),
                p + "self_attn.o_proj.weight": matrix(config.width, config.width),
                p + "mlp.gate_proj.weight": matrix(config.hidden, config.width),
                p + "mlp.up_proj.weight": matrix(config.hidden, config.width),
                p + "mlp.down_proj.weight": matrix(config.width, config.hidden)}
    return out


def find_weights() -> str:
    """model.safetensors of the downloaded snapshot. QWEN_WEIGHTS names the file directly;
    otherwise it is looked up in the Hugging Face cache."""
    given = os.environ.get("QWEN_WEIGHTS")
    if given:
        return given
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    found = sorted(hub.glob(f"models--{REPO.replace('/', '--')}/snapshots/*/model.safetensors"))
    if not found:
        raise FileNotFoundError(
            f"{REPO} is not in {hub}. Download it (huggingface-cli download {REPO}) or set QWEN_WEIGHTS "
            "to its model.safetensors")
    return str(found[-1])


def read_safetensors(path) -> dict[str, np.ndarray]:
    """Every tensor of a safetensors file as float32. The file is eight bytes of header
    length, a JSON header, then the raw tensors. The checkpoint stores bfloat16, which is
    the upper half of a float32: widening it is exact."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
        data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + length)
    out = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        lo, hi = entry["data_offsets"]
        raw = data[lo:hi]
        if entry["dtype"] == "BF16":
            values = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif entry["dtype"] == "F32":
            values = np.array(raw.view("<f4"))
        else:
            raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")
        out[name] = values.reshape(entry["shape"])
    return out
