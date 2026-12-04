"""Run from the repo root: python -m examples.benchmark_decode

One decode step of a transformer layer against a KV cache of fixed capacity: the new token's
key and value go into the cache row at `position`, and the token attends to rows 0..position.
A step is timed host to host: the token and the position go up, the output comes down, and
the cache and the weights stay on the GPU from step to step."""
import argparse
import statistics
import time

import numpy as np

CAPACITY = 16
ROUNDS = 6          # passes through the whole cache; the first is warm-up


def timed(step, tokens, synchronize=lambda: None):
    """Median time of one step, over every position of the cache, after one warm-up pass."""
    times = []
    for round_ in range(ROUNDS):
        for t in range(CAPACITY):
            start = time.perf_counter_ns()
            step(tokens[round_ % len(tokens)][:, t], t)
            synchronize()
            if round_:
                times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def lemma_run(tokens, weights, model, effort):
    """Lemma on `decode_at`. The CUDA that runs is what the LLM wrote for this function inside
    `lm.compile`, proved equal to it, or that same text from the cache of an earlier run."""
    import lemma as lm
    from lemma import gpu
    from examples.transformer import TransformerLayer, decode_at

    layer = TransformerLayer(features=16, head=8, hidden=32)
    for name in ("q", "k", "v", "out", "up", "down"):
        getattr(layer, name).weight.assign(lm.tensor(weights[name]))
    compiled = lm.compile(decode_at, model=model, effort=effort)
    batch = tokens.shape[1]
    cache = {"keys": lm.zeros(CAPACITY, batch, 8), "values": lm.zeros(CAPACITY, batch, 8)}

    def step(token, t):
        out, cache["keys"], cache["values"] = compiled(lm.tensor(token), cache["keys"], cache["values"],
                                                       lm.tensor([t]), layer)
        return out.numpy()

    first = np.stack([step(tokens[0][:, t], t) for t in range(CAPACITY)], axis=1)
    kernel = compiled.last
    if compiled.status != "verified" or not isinstance(kernel.executor, gpu.GpuProgram):
        raise SystemExit(f"decode_at did not get proved CUDA on the GPU ({compiled.status}: {kernel.detail}), "
                         "so there is nothing of Lemma's to time.")
    print(f"Lemma: {kernel.detail}; {len(kernel.ir.defs)} equations; candidate in {kernel.dir}")
    host = timed(step, tokens)
    print(f"Lemma decode step, CUDA written by the LLM ({tokens.dtype}, host token/output, "
          f"cache and weights on the GPU): {host:.4f} ms")
    return first


def torch_run(tokens, weights):
    import torch
    import torch.nn.functional as F

    def project(x, w):
        z = F.rms_norm(x, (x.shape[-1],), eps=1e-5)
        return F.linear(z, w["q"]), F.linear(z, w["k"]), F.linear(z, w["v"])

    def finish(x, attention, w):
        x = x + F.linear(attention, w["out"])
        hidden = F.linear(F.rms_norm(x, (x.shape[-1],), eps=1e-5), w["up"]).relu()
        return x + F.linear(hidden, w["down"])

    rows = torch.arange(CAPACITY, device="cuda")

    def decode_step(token, keys, values, position, w):
        q, k, v = project(token, w)
        keys.index_copy_(0, position, k[None])
        values.index_copy_(0, position, v[None])
        visible = (rows <= position)[None, :, None]          # (1, rows, 1) against (batch, rows, 1)
        attention = F.scaled_dot_product_attention(
            q[:, None, None], keys.transpose(0, 1)[:, None], values.transpose(0, 1)[:, None],
            attn_mask=visible.transpose(1, 2)[:, None])[:, 0, 0]
        return finish(token, attention, w)

    w = {name: torch.from_numpy(value).cuda() for name, value in weights.items()}
    batch = tokens.shape[1]
    results = {}
    with torch.inference_mode():
        for label, fn in (("PyTorch eager", decode_step),
                          ("torch.compile", torch.compile(decode_step, fullgraph=True))):
            keys = torch.zeros(CAPACITY, batch, 8, device="cuda")
            values = torch.zeros(CAPACITY, batch, 8, device="cuda")

            def step(token, t):
                position = torch.tensor([t]).to("cuda", non_blocking=True)
                return fn(torch.from_numpy(token).to("cuda", non_blocking=True), keys, values, position, w).cpu()

            results[label] = np.stack([step(tokens[0][:, t], t).numpy() for t in range(CAPACITY)], axis=1)
            host = timed(step, tokens)
            print(f"{label} decode step ({tokens.dtype}, host token/output, cache and weights on the GPU): "
                  f"{host:.4f} ms")
        np.testing.assert_allclose(results["torch.compile"], results["PyTorch eager"], rtol=2e-5, atol=2e-6)
    return results["PyTorch eager"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["lemma", "torch", "both"], default="both")
    parser.add_argument("--output", help="Save the outputs of the first pass for a cross-environment comparison")
    parser.add_argument("--model", default="openai/gpt-5.4", help="The pi model that writes the CUDA on a cold cache")
    parser.add_argument("--effort", default="high")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    shapes = dict(q=(8, 16), k=(8, 16), v=(8, 16), out=(16, 8), up=(32, 16), down=(16, 32))
    weights = {k: rng.normal(0, s[1] ** -.5, s).astype("float32") for k, s in shapes.items()}
    tokens = rng.normal(size=(ROUNDS, 2, CAPACITY, 16)).astype("float32")
    if args.backend in ("both", "lemma"):
        result = lemma_result = lemma_run(tokens, weights, args.model, args.effort)
    if args.backend in ("both", "torch"):
        result = torch_run(tokens, weights)
    if args.backend == "both":
        np.testing.assert_allclose(lemma_result, result, rtol=2e-5, atol=2e-6)
    if args.output:
        np.save(args.output, result)
