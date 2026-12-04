"""JAX forward passes for the small layers and historical classifiers."""
import jax
import jax.numpy as jnp


def linear_readout(x, weight):
    return (x * weight).sum(-1)


def residual_mlp(x, up, bias, down):
    return x + jax.nn.relu(x @ up + bias) @ down


def attention_pool(x, query):
    return (jax.nn.softmax(x @ query, axis=0) * x).sum(0)


def temporal_conv(x, taps):
    return x[:, :-2] * taps[0] + x[:, 1:-1] * taps[1] + x[:, 2:] * taps[2]


def streaming_sum_pool(x):
    return tuple(x[:, end - 3:end].sum(1) for end in range(3, x.shape[1]))


def mnist_mlp(x, hidden, hidden_bias, readout, readout_bias):
    return jax.nn.relu(x.reshape(x.shape[0], -1) @ hidden + hidden_bias) @ readout + readout_bias


def conv(x, kernel):
    return jax.lax.conv_general_dilated(x, kernel, (1, 1), "VALID",
                                        dimension_numbers=("NCHW", "OIHW", "NCHW"))


def lenet_mnist(x, k1, b1, k2, b2, w3, b3, w4, b4, w5, b5):
    for kernel, bias in ((k1, b1), (k2, b2)):
        x = jax.nn.relu(conv(x, kernel) + bias[:, None, None])
        window = (1, 1, 2, 2)
        x = jax.lax.reduce_window(x, 0., jax.lax.add, window, window, "VALID") * 0.25
    h = jax.nn.relu(x.reshape(x.shape[0], -1) @ w3 + b3)
    return jax.nn.relu(h @ w4 + b4) @ w5 + b5


def image_resnet(x, stem, a1, a2, b1, b2, head, bias):
    h = jax.nn.relu(conv(x, stem))
    for first, second in ((a1, a2), (b1, b2)):
        residual = conv(jax.nn.relu(conv(h, first)), second)
        h = jax.nn.relu(h[:, :, 2:-2, 2:-2] + residual)
    return h.mean(axis=(2, 3)) @ head + bias


def transformer_encoder(x, positions, wq, wk, wv, wo, gain1, bias1, up, up_bias, down,
                        down_bias, gain2, bias2, classifier, class_bias):
    def norm(a, gain, bias):
        centered = a - a.mean(axis=-1, keepdims=True)
        return centered * jax.lax.rsqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5) * gain + bias

    x = x + positions
    q, k, v = (jnp.einsum("td,dhk->thk", x, w) for w in (wq, wk, wv))
    attention = jax.nn.dot_product_attention(q, k, v)
    x = norm(x + jnp.einsum("thk,hkd->td", attention, wo), gain1, bias1)
    ff = jax.nn.relu(x @ up + up_bias) @ down + down_bias
    return norm(x + ff, gain2, bias2).mean(0) @ classifier + class_bias


MODELS = {fn.__name__: fn for fn in (linear_readout, residual_mlp, attention_pool, temporal_conv,
                                     streaming_sum_pool, mnist_mlp, lenet_mnist, image_resnet,
                                     transformer_encoder)}
