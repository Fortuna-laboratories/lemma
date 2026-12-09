"""vLLM custom all-reduce (sum): every rank's output is the elementwise sum of all ranks' inputs.

Written from the op's definition (torch.distributed.all_reduce with ReduceOp.SUM, which vLLM's
CustomAllreduce.custom_all_reduce replaces: `out = sum over ranks r of inp_r`), not from the kernel.
x[r] is rank r's input tensor (flattened); the kernel.cu splits x along axis 0 over the tp ranks.
"""
import lemma as lm


@lm.compile
def custom_all_reduce(x):
    return x.sum(0)


# 2 ranks, 2052 floats per rank (513 packed float4 elements: 2 blocks of 512 threads upstream)
custom_all_reduce(lm.rand(2, 2052))
