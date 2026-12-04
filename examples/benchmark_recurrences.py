"""Loops that carry a state through time: Lemma, PyTorch and JAX head to head.

Two functions from examples/neurons.py, 1,024 steps over 65,536 channels in float32:

- `lif`: leaky integrate-and-fire neurons, a nonlinear step (a neuron that fired drops by
  the threshold), so no associative scan applies.
- `gated`: a gated linear recurrence, h = a[t] * h + x[t], the scan in Mamba-style layers.

Each framework runs the code a user would write in it, with its default settings and with
the best setting found by hand (CUDA graphs for PyTorch, `unroll` for `jax.lax.scan`,
associative scans where the step allows one). Every time is a call with the data already on
the GPU, ending when the GPU is done. Lemma's figure is its proved kernel alone.

    .venv/bin/python -m examples.benchmark_recurrences --backend lemma     # first: saves the rows to check
    .venv/bin/python -m examples.benchmark_recurrences --backend torch      # needs torch
    <jax venv>/bin/python -m examples.benchmark_recurrences --backend jax

The Lemma CUDA is hand-written (examples/proposals/recurrence/<name>_wide.cu) and proved
against the function by Bend on the first call; nothing runs unproved.
"""
import argparse
import os
from pathlib import Path
import statistics
import time

import numpy as np

STEPS, CHANNELS = 1024, 65536
SAMPLES = 21
HERE = Path(__file__).resolve().parent


def inputs(name):
    rng = np.random.default_rng(0)
    if name == "lif":
        current = (rng.normal(size=(STEPS, CHANNELS)) * 0.5 + 0.2).astype(np.float32)
        return {"current": current, "v": rng.normal(size=(CHANNELS,)).astype(np.float32)}
    a = rng.uniform(0.9, 1.0, size=(STEPS, CHANNELS)).astype(np.float32)
    x = rng.normal(size=(STEPS, CHANNELS)).astype(np.float32)
    return {"a": a, "x": x, "h": rng.normal(size=(CHANNELS,)).astype(np.float32)}


def median_ms(fn, synchronize, warmups=3):
    for _ in range(warmups):
        fn()
    synchronize()
    times = []
    for _ in range(SAMPLES):
        start = time.perf_counter_ns()
        fn()
        synchronize()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times)


def report(backend, label, ms, out, name):
    print(f"{name:6s} {backend:8s} {label:48s} {ms:8.3f} ms", flush=True)
    path = HERE / ".lemma" / f"recurrence_{name}_first_rows.npy"
    if backend == "lemma":
        np.save(path, out[:8])
    elif path.exists():
        # spiking neurons are chaotic: rounding in another order can flip a spike late on,
        # so only the first rows are compared, and the gated scan in full on those rows
        np.testing.assert_allclose(out[:8], np.load(path), rtol=1e-4, atol=1e-4)


def lemma_run(name):
    import lemma as lm
    from examples import neurons

    data = inputs(name)
    fn = getattr(neurons, name)
    compiled = lm.compile(fn, model=os.environ.get("LEMMA_MODEL", "openai/gpt-5.4"), effort="high")
    args = [lm.tensor(data[k]) for k in data]
    os.environ.setdefault("LEMMA_LLM", "0")
    compiled(*args)
    if compiled.status != "verified":
        # the hand-written text goes where pi would have saved its own, and is proved there
        text = (HERE / "proposals" / "recurrence" / f"{name}_wide.cu").read_text()
        Path(compiled.last.dir, "candidate.cu").write_text(text)
        compiled = lm.compile(fn, model=os.environ.get("LEMMA_MODEL", "openai/gpt-5.4"), effort="high")
        compiled(*args)
    kernel = compiled.last
    if compiled.status != "verified":
        raise SystemExit(f"{name}: no proved CUDA ({compiled.status}: {kernel.detail})")
    program = kernel.executor
    rows = np.stack([r.numpy() for r in compiled(*args)])
    stream = program.cp.cuda.get_current_stream()

    def launches():
        for launch, grid, block, views, _names in program.calls:
            launch(grid, block, views)

    ms = median_ms(launches, stream.synchronize)
    report("lemma", f"proved CUDA, hand-written ({kernel.detail})", ms, rows, name)


def torch_run(name):
    import torch
    from torch._higher_order_ops.associative_scan import associative_scan

    data = {k: torch.from_numpy(v).cuda() for k, v in inputs(name).items()}

    if name == "lif":
        def step(v, row):
            return 0.9 * v + row - (v > 1.0).float()
        xs, state = (data["current"],), data["v"]
    else:
        def step(h, a, x):
            return a * h + x
        xs, state = (data["a"], data["x"]), data["h"]

    def loop(f):
        def run():
            out = torch.empty(STEPS, CHANNELS, device="cuda")
            s = state
            for t in range(STEPS):
                s = f(s, *(x[t] for x in xs))
                out[t] = s
            return out
        return run

    sync = torch.cuda.synchronize
    variants = [("eager, a Python loop over the steps", loop(step)),
                ("torch.compile of the step, Python loop", loop(torch.compile(step, fullgraph=True)))]

    # the same compiled loop captured once as a CUDA graph: no launch from Python per step
    def step_into(s, o, *x):
        o.copy_(step(s, *x))           # the row is written by the fused step kernel itself

    compiled_into = torch.compile(step_into, fullgraph=True)
    out_g = torch.empty(STEPS, CHANNELS, device="cuda")

    def into():
        compiled_into(state, out_g[0], *(x[0] for x in xs))
        for t in range(1, STEPS):
            compiled_into(out_g[t - 1], out_g[t], *(x[t] for x in xs))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        into(); into()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        into()
    variants.append(("torch.compile of the step, one CUDA graph", lambda: (graph.replay(), out_g)[1]))

    # As jax.lax.scan's unroll: K steps compiled as one function, which Inductor fuses into
    # one kernel, and the chunks captured in one CUDA graph.
    def graphed_chunks(K):
        def chunk_into(s, o, *x):
            rows = []
            for k in range(K):
                s = step(s, *(xi[k] for xi in x))
                rows.append(s)
            o.copy_(torch.stack(rows))

        compiled_chunk = torch.compile(chunk_into, fullgraph=True)
        out_c = torch.empty(STEPS, CHANNELS, device="cuda")

        def run():
            compiled_chunk(state, out_c[0:K], *(xi[0:K] for xi in xs))
            for t in range(K, STEPS, K):
                compiled_chunk(out_c[t - 1], out_c[t:t + K], *(xi[t:t + K] for xi in xs))

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            run(); run()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        return lambda: (g.replay(), out_c)[1]

    for K in (8, 32):
        variants.append((f"torch.compile of {K} steps at a time, one CUDA graph", graphed_chunks(K)))

    if name == "gated":
        def combine(l, r):
            return l[0] * r[0], r[0] * l[1] + r[1]

        def scan(a, x, h):
            x0 = x.clone()
            x0[0] = a[0] * h + x[0]
            return associative_scan(combine, (a, x0), dim=0)[1]
        cscan = torch.compile(scan, fullgraph=True)
        variants.append(("torch.compile associative_scan", lambda: cscan(data["a"], data["x"], data["h"])))

    with torch.inference_mode():
        for label, fn in variants:
            out = fn()
            sync()
            report("torch", label, median_ms(fn, sync), out.cpu().numpy(), name)


def jax_run(name):
    import jax
    import jax.numpy as jnp

    data = {k: jnp.asarray(v) for k, v in inputs(name).items()}
    if name == "lif":
        def step(v, row):
            v = 0.9 * v + row - (v > 1.0).astype(jnp.float32)
            return v, v
        xs, state = data["current"], data["v"]
    else:
        def step(h, ax):
            a, x = ax
            h = a * h + x
            return h, h
        xs, state = (data["a"], data["x"]), data["h"]

    variants = []
    for unroll in (1, 8, 16, 32, 64):
        f = jax.jit(lambda s, xs, u=unroll: jax.lax.scan(step, s, xs, unroll=u)[1])
        variants.append((f"jax.jit of lax.scan, unroll={unroll}" + (" (default)" if unroll == 1 else ""),
                         lambda f=f: f(state, xs)))
    if name == "gated":
        def combine(l, r):
            return l[0] * r[0], r[0] * l[1] + r[1]

        @jax.jit
        def assoc(a, x, h):
            x = x.at[0].set(a[0] * h + x[0])
            return jax.lax.associative_scan(combine, (a, x))[1]
        variants.append(("jax.jit of lax.associative_scan", lambda: assoc(data["a"], data["x"], data["h"])))

    for label, fn in variants:
        out = fn()
        out.block_until_ready()
        holder = {}

        def run():
            holder["r"] = fn()

        report("jax", label, median_ms(run, lambda: holder["r"].block_until_ready()), np.asarray(out), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["lemma", "torch", "jax"], required=True)
    parser.add_argument("--function", choices=["lif", "gated", "both"], default="both")
    args = parser.parse_args()
    for name in (["lif", "gated"] if args.function == "both" else [args.function]):
        {"lemma": lemma_run, "torch": torch_run, "jax": jax_run}[args.backend](name)
