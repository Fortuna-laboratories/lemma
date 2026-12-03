"""Granite 3.1 1B-A400M, a pretrained mixture-of-experts language model, written in Lemma.

24 pre-norm decoder blocks of width 1024: RMSNorm, rotary positions, grouped-query
attention (16 query heads over 8 key/value heads), and in place of one MLP a mixture of
32 experts, each a gated SiLU MLP of width 512. A router scores the experts for every
token, the 8 with the highest scores run, and their outputs are added with the softmax of
those 8 scores as weights. 1.33B parameters, of which a token uses about 400M.

Choosing the 8 highest scores turns numbers into indices, which the calculus Lemma
compiles to does not do. So a block is two compiled functions:

    attend     attention, the router's 32 scores for every row, and the numbers of
               the 8 highest of them, as numbers: an expert's rank is how many
               experts score higher, and the j-th chosen one is the expert whose
               rank is j
    experts    those 8 experts, read from the stack of 32 by their numbers

Between the two the numbers become indices (`Tensor.as_index`). That step is not
compiled or proved, and it runs on the GPU, so nothing comes to the host.
The numbers enter `experts` as an index input, like token ids enter an embedding, and the
weights of the mixture (the softmax over the 8 chosen scores) are computed inside it.

    PYTHONPATH=. python -m examples.granite

continues a fixed prompt greedily and checks the tokens against the ones Hugging Face's
implementation generates. Positions and the key/value cache are as in examples/qwen.py.
"""
import numpy as np

import lemma as lm
from lemma import nn
import lemma.nn.functional as F
from lemma.types import einsum

from examples.granite_weights import Config, read_weights
from examples.qwen import Positions, rms_norm, rotate


class Block(nn.Module):
    def __init__(self, config, weights, prefix):
        super().__init__()
        self.kv_heads, self.group, self.head_dim = config.kv_heads, config.heads // config.kv_heads, config.head_dim
        self.eps, self.hidden = config.rms_norm_eps, config.hidden
        self.attention, self.residual = config.attention_multiplier, config.residual_multiplier
        w = lambda name: lm.tensor(weights[prefix + name])
        self.ln1, self.ln2 = w("input_layernorm.weight"), w("post_attention_layernorm.weight")
        self.q_weight, self.k_weight = w("self_attn.q_proj.weight"), w("self_attn.k_proj.weight")
        self.v_weight, self.o_weight = w("self_attn.v_proj.weight"), w("self_attn.o_proj.weight")
        self.router = w("block_sparse_moe.router.weight")
        self.gate_up, self.down = w("block_sparse_moe.experts.gate_up_proj"), w("block_sparse_moe.experts.down_proj")
        # For the choice: before[e, f] is 1 where expert f comes before expert e, which breaks
        # ties; and the numbers of the experts and of the places they are chosen into.
        self.before = lm.tensor(np.tril(np.ones((config.experts, config.experts), dtype=np.float32), -1))
        self.number = lm.tensor(np.arange(config.experts, dtype=np.float32))
        self.place = lm.tensor(np.arange(config.chosen, dtype=np.float32))

    def project(self, x, cos, sin):
        """Queries (rows, kv head, query head within it, head_dim / 2) and keys
        (rows, kv head, head_dim / 2), both as rotated halves, and values."""
        z = rms_norm(x, self.ln1, self.eps)
        q = F.linear(z, self.q_weight).unflatten(-1, (self.kv_heads, self.group, self.head_dim))
        k = F.linear(z, self.k_weight).unflatten(-1, (self.kv_heads, self.head_dim))
        v = F.linear(z, self.v_weight).unflatten(-1, (self.kv_heads, self.head_dim))
        return rotate(q, cos, sin, "t g r d, t d -> t g r d"), rotate(k, cos, sin, "t g d, t d -> t g d"), v

    def route(self, x, q, k, v, mask):
        """Attend from the rows of q to the rows of k and v. Returns the residual stream,
        what the experts read (its norm), the router's score of every expert, and the
        numbers of the experts it chooses."""
        scores = (einsum("t g r d, s g d -> g r t s", q[0], k[0])
                  + einsum("t g r d, s g d -> g r t s", q[1], k[1])) * self.attention + mask
        mixed = einsum("g r t s, s g d -> t g r d", F.softmax(scores, -1), v).flatten(1)
        x = x + F.linear(mixed, self.o_weight) * self.residual
        z = rms_norm(x, self.ln2, self.eps)
        scores = F.linear(z, self.router)
        return x, z, scores, self.choose(scores)

    def attend(self, x, cos, sin, mask):
        q, k, v = self.project(x, cos, sin)
        return self.route(x, q, k, v, mask)

    def attend_decode(self, x, cos, sin, mask, slot, keys_a, keys_b, values):
        """One arriving row against the cache, which is returned with this row written
        where `slot` is 1."""
        q, (ka, kb), v = self.project(x, cos, sin)
        keys_a = keys_a + slot * (ka - keys_a)
        keys_b = keys_b + slot * (kb - keys_b)
        values = values + slot * (v - values)
        return (*self.route(x, q, (keys_a, keys_b), values, mask), keys_a, keys_b, values)

    def choose(self, scores):
        """For every row, the numbers of the experts with the highest scores, highest
        first, as numbers (rows, 8). Of two equal scores the lower-numbered expert wins."""
        experts, places = self.number.shape[0], self.place.shape[0]
        mine, other = scores.unflatten(-1, (experts, 1)), scores.unflatten(-1, (1, experts))
        higher, lower = (other - mine).step(), (mine - other).step()
        rank = (higher + (1.0 - higher - lower) * self.before).sum(-1)      # how many experts come first
        away = rank.unflatten(-1, (1, experts)) - self.place.unflatten(0, (places, 1))
        here = (0.5 - away.relu() - (-away).relu()).step()                  # 1 where the rank is this place
        return einsum("t j e, e -> t j", here, self.number)

    def experts(self, x, z, scores, chosen):
        """The mixture: `chosen` (rows, 8) holds the numbers of each row's experts."""
        weights = F.softmax(scores.pick(chosen), -1)
        both = F.routed_linear(z, self.gate_up, chosen)
        gate, up = both.narrow(-1, 0, self.hidden), both.narrow(-1, self.hidden, self.hidden)
        out = F.routed_linear(F.silu(gate) * up, self.down, chosen)
        return x + einsum("t j, t j n -> t n", weights, out) * self.residual


class Head(nn.Module):
    def __init__(self, config, weights):
        super().__init__()
        self.eps, self.scale_in, self.scale_out = config.rms_norm_eps, config.embedding_multiplier, config.logits_scaling
        self.norm = lm.tensor(weights["model.norm.weight"])
        self.embedding = lm.tensor(weights["model.embed_tokens.weight"])

    def embed(self, tokens):
        return F.embedding(self.embedding, tokens) * self.scale_in

    def __call__(self, x):
        """Next-token logits from the last row."""
        return F.linear(rms_norm(x[-1], self.norm, self.eps), self.embedding) / self.scale_out


def compiled_block(layer):
    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def attend(x, cos, sin, mask):
        return layer.attend(x, cos, sin, mask)

    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def attend_decode(x, cos, sin, mask, slot, keys_a, keys_b, values):
        return layer.attend_decode(x, cos, sin, mask, slot, keys_a, keys_b, values)

    @lm.compile(loops=False, model="openai/gpt-5.4", effort="high")
    def experts(x, z, scores, chosen):
        return layer.experts(x, z, scores, chosen)

    return attend, attend_decode, experts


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


def highest(scores, count):
    """The numbers of the `count` highest scores of every row, highest first, in NumPy:
    what `Block.choose` computes, for checking it."""
    return np.argsort(-scores, axis=-1, kind="stable")[:, :count]


class Granite:
    def __init__(self, config=None, weights=None):
        self.config = config = config or Config()
        weights = read_weights() if weights is None else weights
        self.layers = [Block(config, weights, f"model.layers.{n}.") for n in range(config.layers)]
        self.head = Head(config, weights)
        self.blocks = [compiled_block(layer) for layer in self.layers]
        self.embed, self.logits = compiled_head(self.head)
        self._positions, self._arrive = {}, {}
        self.routes = []            # the experts chosen in the last pass, per layer, as index tensors

    def positions(self, context):
        if context not in self._positions:
            self._positions[context] = Positions(self.config, context)
        return self._positions[context]

    def arrive(self, context):
        if context not in self._arrive:
            self._arrive[context] = compiled_arrive(self.head, self.positions(context))
        return self._arrive[context]

    def chosen(self, numbers):
        """The experts a block runs: chosen by compiled code, as numbers, and read as
        indices where they are."""
        chosen = numbers.as_index(self.config.experts)
        self.routes.append(chosen)
        return chosen

    # -- inference ---------------------------------------------------------------

    def hidden(self, tokens):
        """The embedded prompt and the output of every block."""
        tokens = lm.tensor(np.asarray(tokens))
        where = self.positions(tokens.shape[0])
        states = [self.embed(tokens)]
        self.routes = []
        for attend, _, experts in self.blocks:
            x, z, scores, numbers = attend(states[-1], where.cos, where.sin, where.causal)
            states.append(experts(x, z, scores, self.chosen(numbers)))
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
        self.routes = []
        for (_, attend, experts), entry in zip(self.blocks, cache):
            x, z, scores, numbers, *entry = attend(x, cos, sin, mask, slot, *entry)
            x = experts(x, z, scores, self.chosen(numbers))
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

    from examples.granite_weights import CONTINUATION, CONTINUATION_TOKENS, PROMPT, PROMPT_TOKENS

    start = perf_counter()
    model = Granite()
    generated = model.greedy(list(PROMPT_TOKENS), len(CONTINUATION_TOKENS), context=128)
    print(f"prompt:    {PROMPT!r}")
    print(f"generated: {generated}")
    if tuple(generated) == CONTINUATION_TOKENS:
        print(f"the tokens Hugging Face generates: {CONTINUATION!r}")
    else:
        sys.exit("these are not the tokens Hugging Face generates")
    units = {"arrive": model.arrive(128), "attend_decode": model.blocks[0][1], "experts": model.blocks[0][2],
             "logits": model.logits}
    for name, unit in units.items():
        print(f"{name}: {unit.last.status} ({unit.last.detail})")
    print(f"{perf_counter() - start:.0f} s in all, tracing and proofs included")
