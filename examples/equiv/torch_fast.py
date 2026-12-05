"""The same attention with one projection for q, k and v, and PyTorch's fused
scaled_dot_product_attention (flash attention on the GPU)."""
import torch
import torch.nn.functional as F

H, D = 8, 64


def attention(x, w_qkv, w_out):
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, H, D).permute(2, 0, 3, 1, 4)
    o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
    return o.transpose(1, 2).reshape(b, t, m) @ w_out


def wrong_heads(x, w_qkv, w_out):
    """Heads split along the wrong axis: D then H."""
    b, t, m = x.shape
    qkv = (x @ w_qkv).reshape(b, t, 3, D, H).permute(2, 0, 4, 1, 3)
    o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
    return o.transpose(1, 2).reshape(b, t, m) @ w_out
