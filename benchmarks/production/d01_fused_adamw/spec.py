"""torch.optim.AdamW(fused=True) step on CUDA: torch._fused_adamw_ over a list of two parameters,
fp32, amsgrad=False, maximize=False, no GradScaler (grad_scale = found_inf = None), lr a Python float.

Written from PyTorch's reference implementation of the update, torch/optim/adam.py
`_single_tensor_adam` with decoupled_weight_decay=True (AdamW), for each parameter p with gradient
g, first moment m, second moment v and step count t (t already incremented by the Python caller,
`torch._foreach_add_(device_state_steps, 1)`, before the fused kernel runs):

    p   <- p * (1 - lr * weight_decay)                (decoupled weight decay)
    m   <- m.lerp(g, 1 - beta1)  = m + (1 - beta1) (g - m)
    v   <- v * beta2 + (1 - beta2) g * g
    bias_correction1 = 1 - beta1 ** t
    bias_correction2 = 1 - beta2 ** t
    step_size        = lr / bias_correction1
    denom            = sqrt(v) / sqrt(bias_correction2) + eps
    p   <- p - step_size * m / denom

The fused op updates p, m and v in place for every tensor of the list; the gradients are only read
(they are written back only under a GradScaler). The function returns
(param0, param1, exp_avg0, exp_avg1, exp_avg_sq0, exp_avg_sq1), each the updated input of that name.

Constants: Lemma rounds a Python float constant to fp32 (the kernel casts lr, betas, wd and eps from
double to float the same way, `static_cast<opmath_t>`). Where the reference forms a constant from
two hyperparameters in double (1 - lr * weight_decay, 1 - beta1, 1 - beta2), the spec forms it from
the fp32 hyperparameters over the reals instead (one-element tensors), so that no rounded
compound constant enters the reals.

Spec gap: Lemma has no power with a tensor exponent (beta ** t with t the step tensor); it is
written as exp(t * log(beta)), its value for beta > 0.
"""
import numpy as np

import lemma as lm

LR = 1e-3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 1e-2


def const(c):
    """The fp32 constant c as a one-element tensor, so arithmetic on it stays in the reals."""
    return lm.ones(1) * c


def adamw(param, grad, exp_avg, exp_avg_sq, step):
    lr, beta1, beta2, eps, wd = const(LR), const(BETA1), const(BETA2), const(EPS), const(WEIGHT_DECAY)
    param = param * (1.0 - lr * wd)
    exp_avg = exp_avg + (1.0 - beta1) * (grad - exp_avg)
    exp_avg_sq = exp_avg_sq * beta2 + (1.0 - beta2) * grad * grad
    bias_correction1 = 1.0 - (step * beta1.log()).exp()          # 1 - beta1 ** step
    bias_correction2 = 1.0 - (step * beta2.log()).exp()          # 1 - beta2 ** step
    step_size = lr / bias_correction1
    bias_correction2_sqrt = bias_correction2.sqrt()
    denom = exp_avg_sq.sqrt() / bias_correction2_sqrt + eps
    param = param - step_size * exp_avg / denom
    return param, exp_avg, exp_avg_sq


@lm.compile
def fused_adamw(param0, param1, grad0, grad1, exp_avg0, exp_avg1, exp_avg_sq0, exp_avg_sq1, step0, step1):
    p0, m0, v0 = adamw(param0, grad0, exp_avg0, exp_avg_sq0, step0)
    p1, m1, v1 = adamw(param1, grad1, exp_avg1, exp_avg_sq1, step1)
    return p0, p1, m0, m1, v0, v1


# The parameters of nn.Linear(64, 64): weight [64, 64] (4096 elements, two passes of the block)
# and bias [64] (16 active lanes). Steps are 1-element fp32 tensors (0-dim upstream), t = 3.
fused_adamw(lm.rand(64, 64), lm.rand(64),
            lm.rand(64, 64), lm.rand(64),
            lm.rand(64, 64), lm.rand(64),
            lm.rand(64, 64), lm.rand(64),
            lm.tensor(np.array([3.0], dtype=np.float32)), lm.tensor(np.array([3.0], dtype=np.float32)))
