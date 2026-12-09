"""vLLM dynamic per-tensor FP8 (e4m3) quantization: scaled_fp8_quant(input) with scale=None and
use_per_token_if_dynamic=False (torch.ops._C.dynamic_scaled_fp8_quant).

Written from the op's definition, vLLM's reference ref_dynamic_per_tensor_fp8_quant in
tests/kernels/quant_utils.py, not from the kernel:
    fp8_max    = 448.0                                  # torch.finfo(torch.float8_e4m3fn).max
    x_max      = x.abs().max()
    ref_scale  = x_max / fp8_max
    ref_iscale = 1 / ref_scale
    ref_out    = (x * ref_iscale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return ref_out, ref_scale.view(1)

Spec gaps (see NOTES.md): Lemma has no fp8 type and no round-to-nearest-fp8, so ret0 is specified
as the real value before `.to(float8_e4m3fn)`; no surface abs, max-reduction or clamp, so
|x| = relu(x) + relu(-x), the whole-tensor max is a core Max reduction over the flattened tensor
(initial value |x[0]|), and clamp(v, -448, 448) = max(-448, -max(-v, -448)) via one-element core
Max reductions; an all-zero input (scale 0) divides by zero here, where the kernel gives 0.
"""
import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh

FP8_MAX = 448.0


def _all_max(p):
    """[1]: max over every element of the 1-D tensor p."""
    v = p._v
    n = v.shape[0]

    def g(_):
        k = fresh("k")
        return core.Max(k, n, core.Read(v.name, (core.IVar(k),)), core.Read(v.name, (core.IConst(0),)))

    return Tensor(build((1,), g, [v]))


def _max_const(p, c):
    """elementwise max(p, c) for a real constant c (a one-element max reduction from c)."""
    v = p._v

    def g(*i):
        return core.Max(fresh("k"), 1, core.Read(v.name, tuple(i)), core.Const(c))

    return Tensor(build(v.shape, g, [v]))


def _clamp(p, lo, hi):
    """clamp(p, lo, hi) = max(min(p, hi), lo), with min(p, hi) = -max(-p, -hi)."""
    return _max_const(-_max_const(-p, -hi), lo)


@lm.compile
def dynamic_scaled_fp8_quant(input):
    absx = input.relu() + (-input).relu()
    x_max = _all_max(absx.flatten())          # [1]
    scale = x_max / FP8_MAX                   # [1], ret_scale.view(1)
    iscale = 1 / scale
    out = _clamp(input * iscale, -FP8_MAX, FP8_MAX)
    return out, scale


# num_tokens = 2, hidden_size = 32: contiguous, hidden_size % 16 == 0 and a 64-B aligned input, so
# the host takes the flat absmax path (absmax_reduction_flat: num_vecs = 4, one block of 256) and the
# quant kernel's aligned vector path (grid 2 = num_tokens, block 256, two 16-wide vectors per row).
dynamic_scaled_fp8_quant(lm.rand(2, 32))
