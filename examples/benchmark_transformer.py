"""Run from the repo root: python -m examples.benchmark_transformer"""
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


def lemma_run(inputs, weights):
    import lemma as lm
    from lemma import control, gpu, native_schedule

    if not gpu.available():
        raise RuntimeError("The benchmark requires CUDA and CuPy")
    layer = TransformerLayer(inputs.shape[-1], weights["q"].shape[0], weights["up"].shape[0])
    for name, value in weights.items():
        getattr(layer, name).weight = lm.tensor(value)
    tensors = tuple(map(lm.tensor, inputs))
    x = tensors[0]
    os.environ.update(LEMMA_DEVICE="gpu", LEMMA_LLM="0")
    with tempfile.TemporaryDirectory() as cache:
        os.environ["LEMMA_CACHE"] = cache
        compiled = lm.compile(replay)
        reference = np.stack([t.numpy() for t in replay(x, layer)], axis=1)
        result = np.stack([t.numpy() for t in compiled(x, layer)], axis=1)
        assert isinstance(compiled.spec, control.Program) and compiled.last.device is not None, compiled.last.detail
        np.testing.assert_allclose(result, reference, rtol=2e-5, atol=2e-6)
        print(f"Lemma replay ({compiled.last.detail}): {benchmark(lambda inp: compiled(inp, layer), tensors):.4f} ms")
        proposal = Path(__file__).with_name("proposals") / "transformer_replay_loop.json"
        (Path(compiled.last.dir) / "candidate.loop.json").write_bytes(proposal.read_bytes())
        fresh_reference = np.stack([t.numpy() for t in replay(tensors[-1], layer)], axis=1)

        def time_native(origin):
            cached = lm.compile(replay)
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
            print(f"Lemma verified KV cache ({label} CUDA schedule, float64, host inputs/outputs): {elapsed:.4f} ms")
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

    class TorchLayer(torch.nn.Module):
        def project(self, x):
            z = F.rms_norm(x, (x.shape[-1],), eps=1e-5)
            return self.q(z), self.k(z), self.v(z)

        def finish(self, x, attention):
            x = x + self.out(attention)
            return x + self.down(self.up(F.rms_norm(x, (x.shape[-1],), eps=1e-5)).relu())

        def forward(self, x):
            q, k, v = self.project(x)
            attention = F.scaled_dot_product_attention(q[:, None], k[:, None],
                                                       v[:, None], is_causal=True)[:, 0]
            return self.finish(x, attention).unbind(dim=1)

    def cached_replay(x, layer):
        keys, values, outputs = [], [], []
        for t in range(x.shape[1]):
            row = x[:, t]
            q, k, v = layer.project(row)
            keys.append(k)
            values.append(v)
            attention = F.scaled_dot_product_attention(
                q[:, None, None], torch.stack(keys, dim=1)[:, None], torch.stack(values, dim=1)[:, None]
            )[:, 0, 0]
            outputs.append(layer.finish(row, attention))
        return tuple(outputs)

    layer = TorchLayer()
    for name, value in weights.items():
        weight = torch.from_numpy(value)
        out_dim, in_dim = weight.shape
        linear = torch.nn.Linear(in_dim, out_dim, bias=False, device="cuda", dtype=weight.dtype)
        linear.weight.data.copy_(weight)
        setattr(layer, name, linear)
    tensors = torch.from_numpy(inputs).cuda().unbind()
    with torch.inference_mode():
        eager = torch.stack(replay(tensors[0], layer), dim=1)
        fresh = torch.stack(replay(tensors[-1], layer), dim=1)
        variants = (("PyTorch eager replay", replay),
                    ("torch.compile replay", torch.compile(replay, fullgraph=True)),
                    ("torch.compile explicit KV cache", torch.compile(cached_replay, fullgraph=True)))
        for label, fn in variants:
            for x, expected in ((tensors[0], eager), (tensors[-1], fresh)):
                torch.testing.assert_close(torch.stack(fn(x, layer), dim=1), expected, rtol=2e-5, atol=2e-6)
            elapsed = benchmark(lambda inp: fn(inp, layer), tensors, torch.cuda.synchronize)
            print(f"{label} ({inputs.dtype}, GPU inputs/outputs): {elapsed:.4f} ms")
        return eager.cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["lemma", "torch", "both"], default="both")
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
    if args.output:
        np.save(args.output, result)
