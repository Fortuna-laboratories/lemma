"""Compare growing-prefix replay and explicit KV caching. Use --backend jax for jax.jit."""
import argparse
import statistics
import time

import numpy as np



WARMUPS = 10
SAMPLES = 51


def benchmark(fn, inputs, synchronize=lambda: None):
    for x in inputs[:WARMUPS]:
        fn(x)
    synchronize()
    times = []
    for x in inputs[WARMUPS:]:
        start = time.perf_counter_ns()
        fn(x)
        synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def reference_layer(weights):
    import lemma as lm
    from examples.transformer import TransformerLayer

    head, features = weights["q"].shape
    layer = TransformerLayer(features, head, weights["up"].shape[0])
    for name, value in weights.items():
        getattr(layer, name).weight = lm.tensor(value)
    return layer


def lemma_run(inputs, weights, model, effort):
    """Lemma on `replay`, as the README shows it. The CUDA that runs is what the LLM wrote for
    this function inside `lm.compile`, proved equal to it, or that same text from the cache of
    an earlier run. No CUDA comes from this repository or from Lemma itself."""
    import lemma as lm
    from lemma import gpu
    from examples.transformer import TransformerLayer, replay

    layer = TransformerLayer(features=16, head=8, hidden=32)
    for name in ("q", "k", "v", "out", "up", "down"):
        getattr(layer, name).weight.assign(lm.tensor(weights[name]))
    compiled = lm.compile(replay, model=model, effort=effort)

    def run(x):
        return np.stack([row.numpy() for row in compiled(lm.tensor(x), layer)], axis=1)

    first = run(inputs[0])      # on a cold cache the LLM writes the CUDA here and Bend proves it
    kernel = compiled.last
    if compiled.status != "verified" or not isinstance(kernel.executor, gpu.GpuProgram):
        raise SystemExit(f"replay did not get proved CUDA on the GPU ({compiled.status}: {kernel.detail}), "
                         "so there is nothing of Lemma's to time.")
    print(f"Lemma: {kernel.detail}; {len(kernel.ir.defs)} equations; candidate in {kernel.dir}")
    # What a call moves: the input goes up and the outputs come down. The weights went up on
    # the first call and stay on the device, since the arrays a tensor holds never change.
    host = benchmark(run, list(inputs))
    print(f"Lemma, CUDA written by the LLM ({inputs.dtype}, host input/outputs, weights on the GPU): {host:.4f} ms")
    # The kernels alone: the input already on the device, the result left there.
    program = kernel.executor
    stream = program.cp.cuda.get_current_stream()

    def launches(_):
        for launch, grid, block, views, _names in program.calls:
            launch(grid, block, views)
        stream.synchronize()

    alone = benchmark(launches, list(inputs))
    print(f"Lemma, CUDA written by the LLM ({inputs.dtype}, kernel alone, data on the device): {alone:.4f} ms")
    # Like PyTorch's resident figure: the input is on the device before the clock starts, and
    # the call goes through Lemma's Python path. Lemma also brings the rows back to the host.
    args = (lm.tensor(inputs[0]), layer)          # one input: the device holds one at a time
    program.preload(kernel.inputs(dict(zip(compiled.sig.parameters, args, strict=True))))
    calls = [args] * len(inputs)
    resident = benchmark(lambda args: compiled(*args), calls)
    if compiled.last is not kernel:
        raise RuntimeError("replay recompiled during measurement")
    print(f"Lemma, CUDA written by the LLM ({inputs.dtype}, GPU-resident call, rows to the host): {resident:.4f} ms")
    return first


def torch_run(inputs, weights):
    import torch
    import torch.nn.functional as F

    # Weights are explicit arguments so that one timing can upload them on every call and
    # another can leave them on the device, as a Lemma call does after its first.
    def project(x, w):
        z = F.rms_norm(x, (x.shape[-1],), eps=1e-5)
        return F.linear(z, w["q"]), F.linear(z, w["k"]), F.linear(z, w["v"])

    def finish(x, attention, w):
        x = x + F.linear(attention, w["out"])
        hidden = F.linear(F.rms_norm(x, (x.shape[-1],), eps=1e-5), w["up"]).relu()
        return x + F.linear(hidden, w["down"])

    def layer(x, w):
        q, k, v = project(x, w)
        attention = F.scaled_dot_product_attention(q[:, None], k[:, None],
                                                   v[:, None], is_causal=True)[:, 0]
        return finish(x, attention, w)

    def torch_replay(x, w):
        return torch.stack([layer(x[:, :end], w)[:, -1] for end in range(1, x.shape[1] + 1)], dim=1)

    def cached_replay(x, w):
        keys, values, outputs = [], [], []
        for t in range(x.shape[1]):
            row = x[:, t]
            q, k, v = project(row, w)
            keys.append(k)
            values.append(v)
            attention = F.scaled_dot_product_attention(
                q[:, None, None], torch.stack(keys, dim=1)[:, None], torch.stack(values, dim=1)[:, None]
            )[:, 0, 0]
            outputs.append(finish(row, attention, w))
        return torch.stack(outputs, dim=1)

    host_weights = {name: torch.from_numpy(value) for name, value in weights.items()}
    gpu_weights = {name: value.cuda() for name, value in host_weights.items()}
    host_inputs = torch.from_numpy(inputs).unbind()
    gpu_inputs = [x.cuda() for x in host_inputs]
    with torch.inference_mode():
        eager = torch_replay(gpu_inputs[0], gpu_weights)
        fresh = torch_replay(gpu_inputs[-1], gpu_weights)
        variants = (("PyTorch eager replay", torch_replay),
                    ("torch.compile replay", torch.compile(torch_replay, fullgraph=True)),
                    ("torch.compile explicit KV cache", torch.compile(cached_replay, fullgraph=True)))
        for label, fn in variants:
            for x, expected in ((gpu_inputs[0], eager), (gpu_inputs[-1], fresh)):
                torch.testing.assert_close(fn(x, gpu_weights), expected, rtol=2e-5, atol=2e-6)

            def host_to_host(x):
                w = {name: value.to("cuda", non_blocking=True) for name, value in host_weights.items()}
                return fn(x.to("cuda", non_blocking=True), w).cpu()

            def input_and_outputs(x):
                # what a Lemma call moves: the input up, the outputs down, the weights already there
                return fn(x.to("cuda", non_blocking=True), gpu_weights).cpu()

            host = benchmark(host_to_host, host_inputs)
            like = benchmark(input_and_outputs, host_inputs)
            resident = benchmark(lambda inp: fn(inp, gpu_weights), gpu_inputs, torch.cuda.synchronize)
            print(f"{label} ({inputs.dtype}, host inputs/weights/outputs): {host:.4f} ms")
            print(f"{label} ({inputs.dtype}, host input/outputs, weights on the GPU): {like:.4f} ms")
            print(f"{label} ({inputs.dtype}, GPU-resident, for reference): {resident:.4f} ms")
        return eager.cpu().numpy()


def jax_run(inputs, weights):
    import jax
    import jax.numpy as jnp
    import lemma as lm
    from examples.jax_benchmark import configure
    from examples.transformer import replay

    device = configure()

    def norm(x):
        return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5)

    def project(x, w):
        z = norm(x)
        return tuple((z @ w[name].T)[:, :, None, :] for name in ("q", "k", "v"))

    def finish(x, attention, w):
        x = x + attention[:, :, 0] @ w["out"].T
        return x + jax.nn.relu(norm(x) @ w["up"].T) @ w["down"].T

    @jax.jit
    def prefix_replay(x, w):
        outputs = []
        for end in range(1, x.shape[1] + 1):
            prefix = x[:, :end]
            q, k, v = project(prefix, w)
            attention = jax.nn.dot_product_attention(q, k, v, is_causal=True)
            outputs.append(finish(prefix, attention, w)[:, -1])
        return jnp.stack(outputs, axis=1)

    @jax.jit
    def cached_replay(x, w):
        keys, values, outputs = [], [], []
        for t in range(x.shape[1]):
            row = x[:, t:t + 1]
            q, k, v = project(row, w)
            keys.append(k)
            values.append(v)
            attention = jax.nn.dot_product_attention(q, jnp.concatenate(keys, axis=1),
                                                     jnp.concatenate(values, axis=1))
            outputs.append(finish(row, attention, w))
        return jnp.concatenate(outputs, axis=1)

    layer = reference_layer(weights)
    checks = [(i, np.stack([t.numpy() for t in replay(lm.tensor(inputs[i]), layer)], axis=1)) for i in (0, -1)]
    gpu_inputs, gpu_weights = jax.block_until_ready(jax.device_put((tuple(inputs), weights), device))
    for label, fn in (("jax.jit replay", prefix_replay), ("jax.jit explicit KV cache", cached_replay)):
        for i, expected in checks:
            np.testing.assert_allclose(fn(gpu_inputs[i], gpu_weights), expected, rtol=2e-5, atol=2e-6)
        host = benchmark(lambda x: np.asarray(fn(x, weights)), inputs)
        resident = benchmark(lambda x: fn(x, gpu_weights).block_until_ready(), gpu_inputs)
        print(f"{label} ({inputs.dtype}, host inputs/weights/outputs): {host:.4f} ms")
        print(f"{label} ({inputs.dtype}, GPU-resident, for reference): {resident:.4f} ms")
    return np.asarray(prefix_replay(gpu_inputs[0], gpu_weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["lemma", "torch", "both", "jax"], default="both",
                        help="'both' runs the Lemma and PyTorch comparison")
    parser.add_argument("--output", help="Save the final outputs for a cross-environment comparison")
    parser.add_argument("--model", default="openai/gpt-5.4", help="The pi model that writes the CUDA on a cold cache")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--tokens", type=int, default=8, help="Sequence length")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    shapes = dict(q=(8, 16), k=(8, 16), v=(8, 16), out=(16, 8), up=(32, 16), down=(16, 32))
    weights = {k: rng.normal(0, s[1] ** -.5, s).astype("float32") for k, s in shapes.items()}
    inputs = rng.normal(size=(WARMUPS + SAMPLES, 2, args.tokens, 16)).astype("float32")
    if args.backend in ("both", "lemma"):
        result = lemma_result = lemma_run(inputs, weights, args.model, args.effort)
    if args.backend in ("both", "torch"):
        result = torch_run(inputs, weights)
    if args.backend == "both":
        np.testing.assert_allclose(lemma_result, result, rtol=2e-5, atol=2e-6)
    if args.backend == "jax":
        result = jax_run(inputs, weights)
    if args.output:
        np.save(args.output, result)
