"""Qwen2.5-0.5B, a pretrained 494M-parameter language model, written in Lemma.

24 pre-norm decoder blocks of width 896: RMSNorm, rotary positions, grouped-query
attention (14 query heads over 2 key/value heads) and a gated SiLU MLP, then a
final norm and the tied embedding as the output layer. The weights are read
from the checkpoint Hugging Face distributes (examples/qwen_weights.py).

The compiled unit is one block. `Qwen` compiles a function per layer that
closes over that layer's weights, so all 24 share one traced specification
(and one CUDA candidate and proof) while each keeps its weights on the GPU.
The loop over the layers is ordinary Python.

    PYTHONPATH=. python -m examples.qwen

continues a fixed prompt greedily and checks the tokens against the ones
Hugging Face's implementation generates (prompts are token ids here: Lemma
has no tokenizer).

Positions are data. `Positions` holds, for a context of fixed length, every
row's rotary angles, the rows it may attend to and the cache row it fills. A
whole prompt reads those tables directly; a decode step looks its row up by
position (`arrive`) and attends over a key/value cache of that fixed length,
so the compiled shapes never change while decoding.
"""
import numpy as np

import lemma as lm
from lemma import nn
import lemma.nn.functional as F
from lemma.types import einsum

from examples.qwen_weights import Config, find_weights, read_safetensors

MASKED = float(np.finfo(np.float32).min)     # what a hidden position adds to its score


def rms_norm(x, weight, eps):
    return x / ((x * x).mean(-1, keepdim=True) + eps).sqrt() * weight


def rotate(x, cos, sin, pattern):
    """Rotary position embedding. The two halves of the last axis are the real and
    imaginary parts of numbers that position t turns by its angles; they are returned
    separately, because a dot product of two such vectors is the sum of the two halves'."""
    half = x.shape[-1] // 2
    a, b = x.narrow(-1, 0, half), x.narrow(-1, half, half)
    return (einsum(pattern, a, cos) - einsum(pattern, b, sin),
            einsum(pattern, b, cos) + einsum(pattern, a, sin))


class Block(nn.Module):
    def __init__(self, config, weights, prefix):
        super().__init__()
        self.kv_heads, self.group, self.head_dim = config.kv_heads, config.heads // config.kv_heads, config.head_dim
        self.eps = config.rms_norm_eps
        w = lambda name: lm.tensor(weights[prefix + name])
        self.ln1, self.ln2 = w("input_layernorm.weight"), w("post_attention_layernorm.weight")
        self.q_weight, self.q_bias = w("self_attn.q_proj.weight"), w("self_attn.q_proj.bias")
        self.k_weight, self.k_bias = w("self_attn.k_proj.weight"), w("self_attn.k_proj.bias")
        self.v_weight, self.v_bias = w("self_attn.v_proj.weight"), w("self_attn.v_proj.bias")
        self.o_weight = w("self_attn.o_proj.weight")
        self.gate_weight, self.up_weight = w("mlp.gate_proj.weight"), w("mlp.up_proj.weight")
        self.down_weight = w("mlp.down_proj.weight")

    def project(self, x, cos, sin):
        """Queries (rows, kv head, query head within it, head_dim / 2) and keys
        (rows, kv head, head_dim / 2), both as rotated halves, and values."""
        z = rms_norm(x, self.ln1, self.eps)
        q = F.linear(z, self.q_weight, self.q_bias).unflatten(-1, (self.kv_heads, self.group, self.head_dim))
        k = F.linear(z, self.k_weight, self.k_bias).unflatten(-1, (self.kv_heads, self.head_dim))
        v = F.linear(z, self.v_weight, self.v_bias).unflatten(-1, (self.kv_heads, self.head_dim))
        return rotate(q, cos, sin, "t g r d, t d -> t g r d"), rotate(k, cos, sin, "t g d, t d -> t g d"), v

    def finish(self, x, q, k, v, mask):
        """Attend from the rows of q to the rows of k and v, then the MLP."""
        scores = (einsum("t g r d, s g d -> g r t s", q[0], k[0])
                  + einsum("t g r d, s g d -> g r t s", q[1], k[1])) * self.head_dim ** -0.5 + mask
        mixed = einsum("g r t s, s g d -> t g r d", F.softmax(scores, -1), v).flatten(1)
        x = x + F.linear(mixed, self.o_weight)
        z = rms_norm(x, self.ln2, self.eps)
        return x + F.linear(F.silu(F.linear(z, self.gate_weight)) * F.linear(z, self.up_weight), self.down_weight)

    def __call__(self, x, cos, sin, mask):
        q, k, v = self.project(x, cos, sin)
        return self.finish(x, q, k, v, mask)

    def decode(self, x, cos, sin, mask, slot, keys_a, keys_b, values):
        """One arriving row against the cache. Returns the block's output and the cache
        with this row written where `slot` is 1."""
        q, (ka, kb), v = self.project(x, cos, sin)
        keys_a = keys_a + slot * (ka - keys_a)
        keys_b = keys_b + slot * (kb - keys_b)
        values = values + slot * (v - values)
        return self.finish(x, q, (keys_a, keys_b), values, mask), keys_a, keys_b, values


class Positions(nn.Module):
    """What a row needs to know about where it is, in a context of `context` rows."""

    def __init__(self, config, context):
        super().__init__()
        half = config.head_dim // 2
        inv_freq = config.rope_theta ** -(np.arange(half, dtype=np.float32) / half)
        angle = np.arange(context, dtype=np.float32)[:, None] * inv_freq[None, :]
        self.cos, self.sin = lm.tensor(np.cos(angle)), lm.tensor(np.sin(angle))
        # Row t may attend to rows 0..t: the others add the most negative float to their score.
        self.causal = lm.tensor(np.triu(np.full((context, context), MASKED, dtype=np.float32), 1))
        self.slots = lm.tensor(np.eye(context, dtype=np.float32))

    def __call__(self, position):
        """For one row arriving at `position`: its cos and sin, its mask over the cache,
        and 1 at the cache row it fills."""
        slot = F.embedding(self.slots, position).select(0, 0).unflatten(0, (self.slots.shape[0], 1, 1))
        return (F.embedding(self.cos, position), F.embedding(self.sin, position),
                F.embedding(self.causal, position), slot)


class Head(nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.norm = lm.tensor(weights["model.norm.weight"])
        self.embedding = lm.tensor(weights["model.embed_tokens.weight"])

    def embed(self, tokens):
        return F.embedding(self.embedding, tokens)

    def __call__(self, x):
        """Next-token logits from the last row."""
        return F.linear(rms_norm(x[-1], self.norm, self.eps), self.embedding)


def compiled_block(layer):
    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def block(x, cos, sin, mask):
        return layer(x, cos, sin, mask)

    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def decode(x, cos, sin, mask, slot, keys_a, keys_b, values):
        return layer.decode(x, cos, sin, mask, slot, keys_a, keys_b, values)

    return block, decode


def compiled_head(head):
    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def embed(tokens):
        return head.embed(tokens)

    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def logits(x):
        return head(x)

    return embed, logits


def compiled_arrive(head, positions):
    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def arrive(token, position):
        return (head.embed(token), *positions(position))

    return arrive


class Qwen:
    def __init__(self, config=None, weights=None):
        self.config = config = config or Config()
        weights = read_safetensors(find_weights()) if weights is None else weights
        self.layers = [Block(config, weights, f"model.layers.{n}.") for n in range(config.layers)]
        self.head = Head(config, weights)
        self.blocks = [compiled_block(layer) for layer in self.layers]
        self.embed, self.logits = compiled_head(self.head)
        self._positions, self._arrive = {}, {}

    def positions(self, context):
        if context not in self._positions:
            self._positions[context] = Positions(self.config, context)
        return self._positions[context]

    def arrive(self, context):
        if context not in self._arrive:
            self._arrive[context] = compiled_arrive(self.head, self.positions(context))
        return self._arrive[context]

    # -- inference ---------------------------------------------------------------

    def hidden(self, tokens):
        """The embedded prompt and the output of every block."""
        tokens = lm.tensor(np.asarray(tokens))
        where = self.positions(tokens.shape[0])
        states = [self.embed(tokens)]
        for block, _ in self.blocks:
            states.append(block(states[-1], where.cos, where.sin, where.causal))
        return states

    def __call__(self, tokens):
        """Next-token logits for a whole prompt."""
        return self.logits(self.hidden(tokens)[-1])

    def empty_cache(self, context):
        c = self.config
        zeros = lambda *shape: lm.tensor(np.zeros(shape, dtype=np.float32))
        return [(zeros(context, c.kv_heads, c.head_dim // 2), zeros(context, c.kv_heads, c.head_dim // 2),
                 zeros(context, c.kv_heads, c.head_dim)) for _ in self.layers]

    def decode(self, token, position, cache):
        """Logits after one more token, and the cache extended by it."""
        arrive = self.arrive(cache[0][0].shape[0])
        x, cos, sin, mask, slot = arrive(lm.tensor(np.asarray([token])), lm.tensor(np.asarray([position])))
        new = []
        for (_, decode), entry in zip(self.blocks, cache):
            x, *entry = decode(x, cos, sin, mask, slot, *entry)
            new.append(tuple(entry))
        return self.logits(x), new

    def greedy(self, tokens, new, context=None):
        """Feed the prompt through `decode` and then generate `new` tokens, taking the
        most likely one each time."""
        context = context or len(tokens) + new
        cache = self.empty_cache(context)
        out = list(tokens)
        for position in range(len(tokens) + new - 1):
            logits, cache = self.decode(out[position], position, cache)
            if position >= len(tokens) - 1:
                out.append(int(np.argmax(logits.numpy())))
        return out[len(tokens):]


if __name__ == "__main__":
    import sys
    from time import perf_counter

    from examples.qwen_weights import CONTINUATION, CONTINUATION_TOKENS, PROMPT, PROMPT_TOKENS

    start = perf_counter()
    model = Qwen()
    generated = model.greedy(list(PROMPT_TOKENS), len(CONTINUATION_TOKENS), context=128)
    print(f"prompt:    {PROMPT!r}")
    print(f"generated: {generated}")
    if tuple(generated) == CONTINUATION_TOKENS:
        print(f"the tokens Hugging Face generates: {CONTINUATION!r}")
    else:
        sys.exit("these are not the tokens Hugging Face generates")
    units = {"arrive": model.arrive(128), "decode": model.blocks[0][1], "logits": model.logits}
    for name, unit in units.items():
        print(f"{name}: {unit.last.status} ({unit.last.detail})")
    print(f"{perf_counter() - start:.0f} s in all, tracing and proofs included")
