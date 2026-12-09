"""FlashInfer single_decode_with_kv_cache (one query token against a KV cache, GQA), NHD layout.

Written from the operation's definition, not from the kernel. FlashInfer's reference
(tests/attention/test_decode*.py compare against a plain softmax attention, and the docstring of
flashinfer.decode.single_decode_with_kv_cache) is, per query head h with kv head g = h // group_size:

    o[h, :] = softmax(q[h, :] @ k[:, g, :].T * sm_scale) @ v[:, g, :]

with sm_scale = 1 / sqrt(head_dim) (the Python default), no positional encoding (pos_encoding_mode
"NONE"), no sliding window (window_left = -1), no logits soft cap.

Shapes: num_qo_heads = 8, num_kv_heads = 2 (group size 4), head_dim = 64, kv_len = 48.
"""
import lemma as lm
import lemma.nn.functional as F

NUM_KV_HEADS = 2
GROUP_SIZE = 4
HEAD_DIM = 64
KV_LEN = 48


@lm.compile
def single_decode(q, k, v):
    # q: [num_qo_heads, head_dim]; k, v: [kv_len, num_kv_heads, head_dim] (NHD)
    qg = q.unflatten(0, (NUM_KV_HEADS, GROUP_SIZE))            # [g, r, d], query head h = g * 4 + r
    scores = lm.einsum("g r d, t g d -> g r t", qg, k) * (HEAD_DIM ** -0.5)
    p = F.softmax(scores, -1)
    o = lm.einsum("g r t, t g d -> g r d", p, v)
    return o.flatten(0, 1)                                     # [num_qo_heads, head_dim]


single_decode(lm.rand(NUM_KV_HEADS * GROUP_SIZE, HEAD_DIM),
              lm.rand(KV_LEN, NUM_KV_HEADS, HEAD_DIM),
              lm.rand(KV_LEN, NUM_KV_HEADS, HEAD_DIM))
