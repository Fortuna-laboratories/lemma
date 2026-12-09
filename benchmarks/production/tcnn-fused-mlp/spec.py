"""tiny-cuda-nn FullyFusedMLP inference: a bias-free MLP with ReLU hidden activations.

Written from the network's definition, not from the kernel. FullyFusedMLP(input_width 32,
output_width 16, n_neurons 32, n_hidden_layers 2, activation ReLU, output_activation None)
has three weight matrices and no biases (tiny-cuda-nn's MLPs have none):

    W0 [32, 32] (n_neurons x input_width), W1 [32, 32] (n_neurons x n_neurons),
    W2 [16, 32] (padded_output_width x n_neurons)

stored row-major one after the other in a single parameter buffer of 32*32 + 32*32 + 16*32
= 2560 values (FullyFusedMLP::set_params_impl). For a batch of inputs x [batch, 32],

    h1  = relu(x @ W0^T)
    h2  = relu(h1 @ W1^T)
    out = h2 @ W2^T                      (output activation None)

which is the PyTorch module nn.Sequential(Linear(32, 32, bias=False), ReLU(),
Linear(32, 32, bias=False), ReLU(), Linear(32, 16, bias=False)) with these weights.
tiny-cuda-nn stores the input (32 x batch) and output (16 x batch) column-major, i.e. one
sample after the other, which is [batch, features] row-major here. Values are fp16 upstream;
Lemma reads them as reals.
"""
import lemma as lm
import lemma.nn.functional as F


@lm.compile
def fully_fused_mlp(input, weights):
    w0 = weights.narrow(0, 0, 1024).unflatten(0, (32, 32))
    w1 = weights.narrow(0, 1024, 1024).unflatten(0, (32, 32))
    w2 = weights.narrow(0, 2048, 512).unflatten(0, (16, 32))
    h1 = F.relu(lm.einsum('b i, o i -> b o', input, w0))
    h2 = F.relu(lm.einsum('b i, o i -> b o', h1, w1))
    return lm.einsum('b i, o i -> b o', h2, w2)


# batch 256 = two thread blocks of 16 * N_ITERS = 128 rows; in 32 = WIDTH (the static input path);
# out 16 (the fused last layer, no padding); weights 32*32 + 32*32 + 16*32 = 2560
fully_fused_mlp(lm.rand(256, 32), lm.rand(2560))
