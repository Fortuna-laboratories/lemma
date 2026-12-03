"""Granite 3.1 1B-A400M in plain PyTorch: the twin of examples/granite.py.

The same arithmetic as the Lemma model, reading the same safetensors files.
`reference` checks it against Hugging Face's own implementation and writes what
the Lemma side is compared with: the prompt's token ids, the next-token logits
and a greedy continuation.

The mixture of experts is written in the two ways PyTorch can run it without
shapes that depend on the data. For one arriving token the 8 chosen experts'
matrices are gathered and applied (`chosen`). For a whole prompt every expert
is applied to every row and the ones a row did not choose get weight zero
(`every`), which costs four times the arithmetic and gathers nothing.

Runs in the PyTorch environment (.venv-torch); see docs/README.md.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from examples.granite_weights import (CONTINUATION_TOKENS, PROMPT, PROMPT_TOKENS, Config, find_weights,
                                      read_weights)
from examples.torch_qwen import Positions


class Block(torch.nn.Module):
    def __init__(self, config, w, gather=True):
        super().__init__()
        self.config, self.gather = config, gather       # gather: how one arriving token runs its experts
        for name, value in w.items():
            self.register_buffer(name, value)

    def norm(self, x, weight):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.config.rms_norm_eps) * weight

    def rotate(self, x, cos, sin):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def project(self, x, cos, sin):
        """Rotated queries and keys, and values, for the rows of x. Shapes (heads, rows, head_dim)."""
        c = self.config
        z = self.norm(x, self.ln1)
        rows = x.shape[0]
        q = F.linear(z, self.q_weight).view(rows, c.heads, c.head_dim).transpose(0, 1)
        k = F.linear(z, self.k_weight).view(rows, c.kv_heads, c.head_dim).transpose(0, 1)
        v = F.linear(z, self.v_weight).view(rows, c.kv_heads, c.head_dim).transpose(0, 1)
        return self.rotate(q, cos, sin), self.rotate(k, cos, sin), v

    def attend(self, x, q, k, v, mask):
        c = self.config
        group = c.heads // c.kv_heads
        k = k.repeat_interleave(group, dim=0)
        v = v.repeat_interleave(group, dim=0)
        scores = q @ k.transpose(1, 2) * c.attention_multiplier + mask
        mixed = (scores.softmax(-1) @ v).transpose(0, 1).reshape(x.shape[0], -1)
        return x + F.linear(mixed, self.o_weight) * c.residual_multiplier

    def chosen(self, x):
        """The mixture, gathering the matrices of the experts each row chose."""
        c = self.config
        z = self.norm(x, self.ln2)
        top, chosen = F.linear(z, self.router).topk(c.chosen, dim=-1)
        both = (self.gate_up[chosen] @ z[:, None, :, None]).squeeze(-1)
        hidden = F.silu(both[..., :c.hidden]) * both[..., c.hidden:]
        out = (self.down[chosen] @ hidden[..., None]).squeeze(-1)
        return x + (top.softmax(-1)[..., None] * out).sum(1) * c.residual_multiplier

    def every(self, x):
        """The mixture, applying every expert to every row; unchosen ones weigh zero."""
        c = self.config
        z = self.norm(x, self.ln2)
        scores = F.linear(z, self.router)
        top, chosen = scores.topk(c.chosen, dim=-1)
        weights = torch.zeros_like(scores).scatter(1, chosen, top.softmax(-1))
        both = torch.einsum("eoi,ti->teo", self.gate_up, z)
        hidden = F.silu(both[..., :c.hidden]) * both[..., c.hidden:]
        out = torch.einsum("eoi,tei->teo", self.down, hidden)
        return x + (weights[..., None] * out).sum(1) * c.residual_multiplier

    def forward(self, x, cos, sin, mask):
        q, k, v = self.project(x, cos, sin)
        return self.every(self.attend(x, q, k, v, mask))

    def decode(self, x, cos, sin, mask, slot, keys, values):
        """One arriving row. `keys` and `values` are (kv_heads, context, head_dim); `slot` is 1
        at the row this token takes and 0 elsewhere, and `mask` hides the rows not yet filled."""
        q, k, v = self.project(x, cos, sin)
        keys = keys + slot * (k - keys)
        values = values + slot * (v - values)
        x = self.attend(x, q, keys, values, mask)
        return (self.chosen(x) if self.gather else self.every(x)), keys, values


class Granite(torch.nn.Module):
    def __init__(self, config, weights, device="cuda", gather=True):
        super().__init__()
        self.config = config
        t = lambda name: torch.from_numpy(np.ascontiguousarray(weights[name])).to(device)
        self.register_buffer("embedding", t("model.embed_tokens.weight"))
        self.register_buffer("final", t("model.norm.weight"))
        blocks = []
        for n in range(config.layers):
            p = f"model.layers.{n}."
            blocks.append(Block(config, {
                "ln1": t(p + "input_layernorm.weight"), "ln2": t(p + "post_attention_layernorm.weight"),
                "q_weight": t(p + "self_attn.q_proj.weight"), "k_weight": t(p + "self_attn.k_proj.weight"),
                "v_weight": t(p + "self_attn.v_proj.weight"), "o_weight": t(p + "self_attn.o_proj.weight"),
                "router": t(p + "block_sparse_moe.router.weight"),
                "gate_up": t(p + "block_sparse_moe.experts.gate_up_proj"),
                "down": t(p + "block_sparse_moe.experts.down_proj")}, gather))
        self.blocks = torch.nn.ModuleList(blocks)

    def head(self, x):
        """Next-token logits from the last row of x."""
        last = x[-1]
        last = last * torch.rsqrt(last.pow(2).mean(-1, keepdim=True) + self.config.rms_norm_eps) * self.final
        return F.linear(last, self.embedding) / self.config.logits_scaling

    def forward(self, tokens, cos, sin, mask):
        """Next-token logits for a whole prompt."""
        x = self.embedding[tokens] * self.config.embedding_multiplier
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        return self.head(x)

    def decode(self, token, position, cos, sin, causal, slots, keys, values):
        """One token against the cache: logits and the cache with this token's row filled in.
        `keys` and `values` are (layers, kv_heads, context, head_dim); the four tables are a
        `Positions` for that context."""
        x = self.embedding[token] * self.config.embedding_multiplier
        cos, sin, mask, slot = cos[position], sin[position], causal[position], slots[position].view(-1, 1)
        new_keys, new_values = [], []
        for n, block in enumerate(self.blocks):
            x, k, v = block.decode(x, cos, sin, mask, slot, keys[n], values[n])
            new_keys.append(k)
            new_values.append(v)
        return self.head(x), torch.stack(new_keys), torch.stack(new_values)


def empty_cache(config, context, device="cuda"):
    keys = torch.zeros((config.layers, config.kv_heads, context, config.head_dim), device=device)
    return keys, torch.zeros_like(keys)


@torch.no_grad()
def greedy(model, tokens, new, context, device="cuda", step=None):
    """Feed the prompt and then `new` generated tokens through `decode`, one at a time."""
    where = Positions(model.config, context, device)
    step = step or model.decode
    keys, values = empty_cache(model.config, context, device)
    out = list(tokens)
    for position in range(len(tokens) + new - 1):
        logits, keys, values = step(torch.tensor([out[position]], device=device),
                                    torch.tensor([position], device=device),
                                    where.cos, where.sin, where.causal, where.slots, keys, values)
        if position >= len(tokens) - 1:
            out.append(int(logits.argmax()))
    return out[len(tokens):]


@torch.no_grad()
def reference(path, prompt=PROMPT, new=24, device="cuda"):
    """Check the twin against Hugging Face's model and save what Lemma is compared with."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snapshot = Path(find_weights()[0]).parent
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    theirs = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32).to(device).eval()
    tokens = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    out = theirs(tokens)
    generated = theirs.generate(tokens, max_new_tokens=new, do_sample=False)[0, tokens.shape[1]:].tolist()

    config = Config()
    model = Granite(config, read_weights(), device)
    rows = tokens.shape[1]
    where = Positions(config, rows, device)
    logits = model(tokens[0], where.cos, where.sin, where.causal)
    print(f"prompt: {prompt!r} ({rows} tokens: {tokens[0].tolist()})")
    print(f"twin against Hugging Face: logits differ by at most {float((logits - out.logits[0, -1]).abs().max()):.3g} "
          f"(largest logit {float(out.logits[0, -1].abs().max()):.3g})")
    mine = greedy(model, tokens[0].tolist(), new, context=rows + new, device=device)
    print(f"greedy continuation, Hugging Face: {tokenizer.decode(generated)!r} {generated}")
    print(f"greedy continuation, twin:         {tokenizer.decode(mine)!r}")
    assert mine == generated, "the twin's greedy tokens differ from Hugging Face's"
    assert int(logits.argmax()) == int(out.logits[0, -1].argmax())
    if prompt == PROMPT:
        assert tuple(tokens[0].tolist()) == PROMPT_TOKENS
        assert tuple(generated) == CONTINUATION_TOKENS[:new], "examples/granite_weights.py is out of date"
    np.savez(path, tokens=tokens[0].cpu().numpy(), logits=out.logits[0, -1].cpu().numpy(),
             generated=np.array(generated), text=np.array(tokenizer.decode(generated)), prompt=np.array(prompt))
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="where to write the reference .npz")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--new", type=int, default=24)
    args = parser.parse_args()
    reference(args.reference, args.prompt, new=args.new)
