"""vLLM dynamic per-token int8 quantization (scaled_int8_quant with scale=None, symmetric=True).

Written from the op's definition, vLLM's reference ref_dynamic_per_token_quant in
tests/kernels/quant_utils.py (int8 branch), not from the kernel:
    x_token_max = x.abs().max(dim=-1)
    scales      = (x_token_max / 127)[:, None]            # float32 [num_tokens, 1]
    iscales     = 1 / scales
    out         = (x * iscales).round().clamp(-128, 127).to(torch.int8)
    return out, scales

Spec gaps (see NOTES.md): Lemma has no round-to-nearest-even, no saturating clamp and no int8
output type, so out is specified as the real x * iscales (the value before .round().clamp());
no abs and no max reduction on the surface, so |x| = relu(x) + relu(-x) and the row max is a
core Max reduction (initial value |x[t, 0]|); a row of zeros (scale 0) divides by zero here,
where the kernel and the reference give 0.
"""
import lemma as lm
from lemma import core
from lemma.tensor import Tensor, build, fresh


def _row_max(p):
    """[N, 1]: max over the last axis."""
    v = p._v
    n = v.shape[-1]

    def g(t, _):
        k = fresh("k")
        return core.Max(k, n, core.Read(v.name, (t, core.IVar(k))), core.Read(v.name, (t, core.IConst(0))))

    return Tensor(build((v.shape[0], 1), g, [v]))


@lm.compile
def dynamic_scaled_int8_quant(input):
    absx = input.relu() + (-input).relu()
    x_token_max = _row_max(absx)
    scales = x_token_max / 127
    iscales = 1 / scales
    out = input * iscales
    return out, scales


# num_tokens = 2 (two blocks), hidden_size = 32 (multiple of VEC_SIZE = 16: the aligned vector path,
# two 16-wide vectors per row, so two lanes of the 32-thread block do vector work)
dynamic_scaled_int8_quant(lm.rand(2, 32))
