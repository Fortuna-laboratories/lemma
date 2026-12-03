"""Compare growing-prefix replay and explicit KV caching. Use --backend jax for jax.jit."""
import argparse
import os
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np

from examples.transformer import TransformerLayer, replay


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

    head, features = weights["q"].shape
    layer = TransformerLayer(features, head, weights["up"].shape[0])
    for name, value in weights.items():
        getattr(layer, name).weight = lm.tensor(value)
    return layer


def lemma_run(inputs, weights):
    import lemma as lm
    from lemma import control, gpu, native_schedule

    if not gpu.available():
        raise RuntimeError("The benchmark requires CUDA and CuPy")
    layer = reference_layer(weights)
    tensors = tuple(map(lm.tensor, inputs))
    x = tensors[0]
    os.environ.update(LEMMA_DEVICE="gpu", LEMMA_LLM="0")
    with tempfile.TemporaryDirectory() as cache:
        os.environ["LEMMA_CACHE"] = cache
        compiled = lm.compile(replay, model="openai/gpt-5.4", effort="high")
        reference = np.stack([t.numpy() for t in replay(x, layer)], axis=1)
        result = np.stack([t.numpy() for t in compiled(x, layer)], axis=1)
        assert isinstance(compiled.spec, control.Program) and compiled.last.device is not None, compiled.last.detail
        np.testing.assert_allclose(result, reference, rtol=2e-5, atol=2e-6)
        print(f"Lemma replay ({compiled.last.detail}): {benchmark(lambda inp: compiled(inp, layer), tensors):.4f} ms")
        proposal = Path(__file__).with_name("proposals") / "transformer_replay_loop.json"
        (Path(compiled.last.dir) / "candidate.loop.json").write_bytes(proposal.read_bytes())
        fresh_reference = np.stack([t.numpy() for t in replay(tensors[-1], layer)], axis=1)

        def time_native(origin):
            cached = lm.compile(replay, model="openai/gpt-5.4", effort="high")
            result = np.stack([t.numpy() for t in cached(x, layer)], axis=1)
            kernel = cached.last
            assert cached.status == "verified" and kernel.relational_candidate is not None, kernel.detail
            assert kernel.native is not None and kernel.native_origin == origin, kernel.detail
            np.testing.assert_allclose(result, reference, rtol=2e-5, atol=2e-6)
            fresh = np.stack([t.numpy() for t in cached(tensors[-1], layer)], axis=1)
            np.testing.assert_allclose(fresh, fresh_reference, rtol=2e-5, atol=2e-6)
            elapsed = benchmark(lambda inp: cached(inp, layer), tensors)
            assert cached.last is kernel and kernel.native is not None and kernel.native_origin == origin, kernel.detail
            label = "compiler" if origin == "compiler" else "saved model"
            print(f"Lemma verified KV cache ({label} CUDA schedule, {result.dtype}, host inputs/outputs): {elapsed:.4f} ms")
            return kernel, result

        kernel, result = time_native("compiler")
        schedule = proposal.with_name("transformer_replay_8.schedule")
        target = Path(kernel.dir) / f"native-{native_schedule.key(kernel.native.flat)}"
        (target / "candidate.schedule").write_bytes(schedule.read_bytes())
        _, result = time_native("saved")
        return result


def torch_run(inputs, weights):
    import torch
    import torch.nn.functional as F

    # Weights are explicit arguments so the host-to-host timing can upload them on every
    # call, exactly as Lemma's native kernel packs its input and weights per call.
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

            host = benchmark(host_to_host, host_inputs)
            resident = benchmark(lambda inp: fn(inp, gpu_weights), gpu_inputs, torch.cuda.synchronize)
            print(f"{label} ({inputs.dtype}, host inputs/weights/outputs): {host:.4f} ms")
            print(f"{label} ({inputs.dtype}, GPU-resident, for reference): {resident:.4f} ms")
        return eager.cpu().numpy()


def jax_run(inputs, weights):
    import jax
    import jax.numpy as jnp
    import lemma as lm
    from examples.jax_benchmark import configure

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
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    shapes = dict(q=(8, 16), k=(8, 16), v=(8, 16), out=(16, 8), up=(32, 16), down=(16, 32))
    weights = {k: rng.normal(0, s[1] ** -.5, s).astype("float32") for k, s in shapes.items()}
    inputs = rng.normal(size=(WARMUPS + SAMPLES, 2, 8, 16)).astype("float32")
    if args.backend in ("both", "lemma"):
        result = lemma_result = lemma_run(inputs, weights)
    if args.backend in ("both", "torch"):
        result = torch_run(inputs, weights)
    if args.backend == "both":
        np.testing.assert_allclose(lemma_result, result, rtol=2e-5, atol=2e-6)
    if args.backend == "jax":
        result = jax_run(inputs, weights)
    if args.output:
        np.save(args.output, result)
