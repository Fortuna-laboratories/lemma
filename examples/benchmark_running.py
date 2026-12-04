"""Run from the repo root: python -m examples.benchmark_running

Two functions over the rows of x, [rows, channels]: `cumsum`, every running total written
as its own sum, and `smooth`, a running filter that carries its state through a Python
loop. A call is timed twice: the kernel alone, with the data already on the device, and
host to host, where the input goes up and the rows come down."""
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


def same(a, b):
    """Two float32 computations of the same rows. Sums taken in another order differ by
    rounding, which grows with the number of terms."""
    np.testing.assert_allclose(a, b, rtol=2e-4, atol=4 * a.shape[0] * np.finfo(np.float32).eps)


def lemma_run(name, inputs, state, model, effort):
    """Lemma on the function as examples/running.py writes it. The CUDA that runs is what the
    LLM wrote for it inside `lm.compile`, proved equal to it, or that same text from the
    cache of an earlier run. No CUDA comes from this repository or from Lemma itself."""
    import lemma as lm
    from lemma import gpu
    from examples import running

    compiled = lm.compile(getattr(running, name), model=model, effort=effort)
    held = lm.tensor(state)

    def run(x):
        rows = compiled(lm.tensor(x)) if name == "cumsum" else compiled(lm.tensor(x), held)
        return np.stack([row.numpy() for row in rows])

    first = run(inputs[0])      # on a cold cache the LLM writes the CUDA here and Bend proves it
    kernel = compiled.last
    if compiled.status != "verified" or not isinstance(kernel.executor, gpu.GpuProgram):
        raise SystemExit(f"{name} did not get proved CUDA on the GPU ({compiled.status}: {kernel.detail}), "
                         "so there is nothing of Lemma's to time.")
    print(f"Lemma {name}: {kernel.detail}; {len(kernel.ir.defs)} equations; candidate in {kernel.dir}")
    host = benchmark(run, list(inputs))
    print(f"Lemma {name}, CUDA written by the LLM ({inputs.dtype}, host input/outputs, a tuple of rows): {host:.4f} ms")
    # The same kernel without the tuple: the function returns its rows as separate tensors,
    # which costs about a microsecond a row in Python. PyTorch returns one tensor, so this
    # is the like-for-like row: the input up, one buffer down.
    program = kernel.executor
    names = [i.name for i in program.inputs]
    fixed = {"state": state} if "state" in names else {}
    whole = benchmark(lambda x: program({"x": x, **fixed}), list(inputs))
    print(f"Lemma {name}, CUDA written by the LLM ({inputs.dtype}, host input, one host buffer out): {whole:.4f} ms")
    # The kernels alone: the input already on the device, the result left there.
    stream = program.cp.cuda.get_current_stream()

    def launches(_):
        for launch, grid, block, views, _names in program.calls:
            launch(grid, block, views)
        stream.synchronize()

    alone = benchmark(launches, list(inputs))
    print(f"Lemma {name}, CUDA written by the LLM ({inputs.dtype}, kernel alone, data on the device): {alone:.4f} ms")
    return first


def torch_run(name, inputs, state):
    import torch

    def cumsum(x, s):
        return torch.cumsum(x, 0)

    def cumsum_as_written(x, s):
        return torch.stack([x[:end].sum(0) for end in range(1, x.shape[0] + 1)])

    def smooth(x, s):
        out = []
        for row in x:
            s = 0.5 * s + row
            out.append(s)
        return torch.stack(out)

    variants = ([("torch.cumsum", cumsum), ("the sums as examples/running.py writes them", cumsum_as_written)]
                if name == "cumsum" else [("the loop as examples/running.py writes it", smooth)])
    if inputs.shape[1] > 256:
        # torch.compile unrolls a Python loop: at thousands of rows that takes minutes to compile
        variants = [(label, fn) for label, fn in variants if "as examples/running.py" not in label]
        if not variants:
            raise SystemExit("PyTorch has no primitive for this function, and its loop is too long to compile")
    host_inputs = torch.from_numpy(inputs).unbind()
    held = torch.from_numpy(state).cuda()
    result = None
    with torch.inference_mode():
        for label, fn in variants:
            for kind, f in (("PyTorch eager", fn), ("torch.compile", torch.compile(fn, fullgraph=True))):
                def host_to_host(x):
                    # what a Lemma call moves: the input up, the rows down, the state already there
                    return f(x.to("cuda", non_blocking=True), held).cpu()

                out = host_to_host(host_inputs[0]).numpy()
                if result is not None:
                    same(out, result)
                result = out
                host = benchmark(host_to_host, host_inputs)
                print(f"{kind} {name}, {label} ({inputs.dtype}, host input/outputs): {host:.4f} ms")
                device_inputs = [x.cuda() for x in host_inputs]
                alone = benchmark(lambda x: f(x, held), device_inputs, torch.cuda.synchronize)
                print(f"{kind} {name}, {label} ({inputs.dtype}, kernel alone, data on the device): {alone:.4f} ms")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("function", choices=["cumsum", "smooth"])
    parser.add_argument("--backend", choices=["lemma", "torch", "both"], default="both")
    parser.add_argument("--output", help="Save the first outputs for a cross-environment comparison")
    parser.add_argument("--model", default="openai/gpt-5.4", help="The pi model that writes the CUDA on a cold cache")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--channels", type=int, default=256)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    inputs = rng.normal(size=(WARMUPS + SAMPLES, args.rows, args.channels)).astype("float32")
    state = rng.normal(size=(args.channels,)).astype("float32")
    if args.backend in ("both", "lemma"):
        result = lemma_result = lemma_run(args.function, inputs, state, args.model, args.effort)
    if args.backend in ("both", "torch"):
        result = torch_run(args.function, inputs, state)
    if args.backend == "both":
        same(lemma_result, result)
    if args.output:
        np.save(args.output, result)
