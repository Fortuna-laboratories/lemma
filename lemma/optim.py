"""Optimizers, written in lemma itself."""
from __future__ import annotations

from .tensor import Tensor, ones, zeros


class Optimizer:
    def __init__(self, params):
        self.params: list[Tensor] = list(params)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


class SGD(Optimizer):
    def __init__(self, params, lr: float = 0.01):
        super().__init__(params)
        self.lr = lr

    def step(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.assign(p - p.grad * self.lr)


class Adam(Optimizer):
    def __init__(self, params, lr: float = 0.001, betas=(0.9, 0.999), eps: float = 1e-8):
        super().__init__(params)
        self.lr, self.betas, self.eps = lr, betas, eps
        self.m = [zeros(*p.shape) for p in self.params]
        self.v = [zeros(*p.shape) for p in self.params]
        # beta ** t, kept as tensors so the step count is state, not Python control flow
        self.b1t = ones()
        self.b2t = ones()

    def step(self) -> None:
        b1, b2 = self.betas
        b1t, b2t = self.b1t * b1, self.b2t * b2
        self.b1t.assign(b1t)
        self.b2t.assign(b2t)
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            if g is None:
                continue
            m_new = m * b1 + g * (1 - b1)
            v_new = v * b2 + g * g * (1 - b2)
            m_hat = m_new / (1 - b1t)
            v_hat = v_new / (1 - b2t)
            p.assign(p - m_hat / (v_hat.sqrt() + self.eps) * self.lr)
            m.assign(m_new)
            v.assign(v_new)
