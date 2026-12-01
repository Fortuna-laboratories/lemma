"""Run from the repo root: python -m examples.benchmark_transformer"""
import argparse
import os
from dataclasses import replace
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from examples.transformer import TransformerLayer, cached, replay


def benchmark(fn, synchronize=lambda: None):
    for _ in range(10):
        fn()
    synchronize()
    times = []
    for _ in range(51):
        start = time.perf_counter_ns()
        fn()
        synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def cached_outputs(x, layer):
    return cached(x, layer)[:x.shape[1]]


def emit_candidate(candidate):
    from lemma import core, cuda

    # Keep the independent traces in separate private namespaces.
    private = {d.name: "stream_" + d.name for d in candidate.defs if d.name not in candidate.outputs}

    def rename(read):
        return replace(read, tensor=private.get(read.tensor, read.tensor))

    defs = [replace(d, name=private.get(d.name, d.name), body=core.map_reads(d.body, rename, rename))
            for d in candidate.defs]
    shapes = {i.name: i.shape for i in candidate.inputs} | {d.name: d.shape for d in defs}
    kinds = {i.name: i.kind for i in candidate.inputs} | {d.name: "real" for d in defs}
    return "\n".join(
        "// lemma: shape " + " ".join(map(str, d.shape)) + "\n" + cuda.emit_kernel(d, shapes, kinds)
        for d in defs
    )


def lemma_run(x, weights):
    import lemma as lm
    from lemma import gpu

    if not gpu.available():
        raise RuntimeError("The benchmark requires CUDA and CuPy")
    layer = TransformerLayer(x.shape[-1], weights["q"].shape[0], weights["up"].shape[0])
    for name, value in weights.items():
        getattr(layer, name).weight = lm.tensor(value)
    x = lm.tensor(x)
    os.environ.update(LEMMA_DEVICE="gpu", LEMMA_LLM="0")
    with tempfile.TemporaryDirectory() as cache:
        os.environ["LEMMA_CACHE"] = cache
        baseline = lm.compile(replay)
        baseline(x, layer)
        streaming = lm.compile(cached_outputs)
        streaming(x, layer)
        candidate = emit_candidate(streaming.last.ir)
        (Path(baseline.last.dir) / "candidate.cu").write_text(candidate)
        compiled = lm.compile(replay)
        compiled(x, layer)
        runs = [("baseline", baseline)]
        if compiled.status == "verified":
            runs.append(("verified KV cache", compiled))
        else:
            print(f"KV-cache proposal: {compiled.last.detail}")
            runs.append(("explicit KV cache", streaming))
        for label, fn in runs:
            assert isinstance(fn.last.executor, gpu.GpuProgram)
            print(f"Lemma {label}: {benchmark(lambda: fn(x, layer)):.4f} ms")
        result = np.stack([t.numpy() for t in baseline(x, layer)], axis=1)
        cached_result = np.stack([t.numpy() for t in runs[-1][1](x, layer)], axis=1)
        np.testing.assert_allclose(cached_result, result, rtol=2e-5, atol=2e-6)
        return result


def torch_run(x, weights):
    import torch
    import torch.nn.functional as F

    class TorchLayer(torch.nn.Module):
        def forward(self, x):
            z = F.rms_norm(x, (x.shape[-1],), eps=1e-5)
            q, k, v = self.q(z), self.k(z), self.v(z)
            a = F.scaled_dot_product_attention(q[:, None], k[:, None],
                                               v[:, None], is_causal=True)[:, 0]
            x = x + self.out(a)
            output = x + self.down(self.up(F.rms_norm(x, (x.shape[-1],), eps=1e-5)).relu())
            return output.unbind(dim=1)

    layer = TorchLayer()
    for name, value in weights.items():
        out_dim, in_dim = value.shape
        linear = torch.nn.Linear(in_dim, out_dim, bias=False, device="cuda")
        linear.weight.data.copy_(torch.from_numpy(value))
        setattr(layer, name, linear)
    x = torch.from_numpy(x).cuda()
    with torch.inference_mode():
        print(f"PyTorch eager: {benchmark(lambda: replay(x, layer), torch.cuda.synchronize):.4f} ms")
        eager = torch.stack(replay(x, layer), dim=1)
        compiled = torch.compile(replay, fullgraph=True)
        actual = torch.stack(compiled(x, layer), dim=1)
        torch.testing.assert_close(actual, eager, rtol=2e-5, atol=2e-6)
        print(f"PyTorch compiled: {benchmark(lambda: compiled(x, layer), torch.cuda.synchronize):.4f} ms")
        return eager.cpu().numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["lemma", "torch", "both"], default="both")
    parser.add_argument("--output", help="Save the final outputs for a cross-environment comparison")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    shapes = dict(q=(8, 16), k=(8, 16), v=(8, 16), out=(16, 8), up=(32, 16), down=(16, 32))
    weights = {k: rng.normal(0, s[1] ** -.5, s).astype("float32") for k, s in shapes.items()}
    x = rng.normal(size=(2, 8, 16)).astype("float32")
    if args.backend in ("both", "lemma"):
        result = lemma_result = lemma_run(x, weights)
    if args.backend in ("both", "torch"):
        result = torch_run(x, weights)
    if args.backend == "both":
        np.testing.assert_allclose(lemma_result, result, rtol=2e-5, atol=2e-6)
    if args.output:
        np.save(args.output, result)
