"""Multi-head self-attention in PyTorch, written plainly.
`lemma equiv torch_naive.py torch_fast.py` proves torch_fast.py equal."""
import torch

H, D = 8, 64
INPUTS = {"x": (8, 256, 512), "w_qkv": (512, 1536), "w_out": (512, 512)}


def attention(x, w_qkv, w_out):
    b, t, m = x.shape
    q = (x @ w_qkv[:, :m]).reshape(b, t, H, D).permute(0, 2, 1, 3)
    k = (x @ w_qkv[:, m:2 * m]).reshape(b, t, H, D).permute(0, 2, 1, 3)
    v = (x @ w_qkv[:, 2 * m:]).reshape(b, t, H, D).permute(0, 2, 1, 3)
    s = q @ k.transpose(-1, -2) / D ** 0.5
    e = torch.exp(s - s.amax(-1, keepdim=True))
    o = (e / e.sum(-1, keepdim=True)) @ v
    return o.permute(0, 2, 1, 3).reshape(b, t, m) @ w_out


if __name__ == "__main__":                 # as a user runs it: python torch_naive.py
    args = [torch.randn(s) for s in INPUTS.values()]
    print(attention(*args).shape)
