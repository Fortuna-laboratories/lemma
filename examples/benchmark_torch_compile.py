"""Time the historical classifiers or small layers in Lemma, PyTorch or jax.jit.

--suite small times the small layers (examples/small_architectures.py) against
their PyTorch and JAX twins. Their Lemma side stages the same
offline candidates as the small-suite tests: emitted kernels, built-in fusion or
the saved loop proposal. With --variant model --candidate-dir DIR, a layer that
has DIR/<case name>.cu replays that CUDA instead, as the classifiers do.

Run --backend lemma --variant emitted, --backend lemma --variant model
--candidate-dir DIR, --backend torch, and --backend jax on the same --device. Model replay
reads the exact CUDA replies from DIR/<case name>.cu. Omit --candidate-dir
with --variant model to call the compiler's live CUDA optimizer. Use --run-cache DIR to
keep each Lemma run's proposals, compiler reports and proof artifacts.
Matching fixture digests identify matching input, weight and bias values.
"""
import argparse
import hashlib
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

SUITES = ("historical", "small")


def cases(suite="historical"):
    if suite == "small":
        from examples.small_architectures import cases as small
        return small()
    from examples.historical_architectures import cases as historical
    return historical()


def torch_models(suite):
    if suite == "small":
        from examples.torch_small import MODELS
    else:
        from examples.torch_historical import MODELS
    return MODELS


def as_tuple(output):
    return output if isinstance(output, tuple) else (output,)


def fixtures(case, count, digest):
    for seed in range(count):
        arrays = tuple(np.ascontiguousarray(t.numpy(), dtype=np.float32) for t in case.inputs(seed))
        for arr in arrays:
            digest.update(memoryview(arr).cast("B"))
        expected = case.numpy_model(*(arr.astype(np.float64) for arr in arrays))
        yield arrays, expected


def timed(fn, args, synchronize=None):
    if synchronize:
        synchronize()
    start = perf_counter_ns()
    output = fn(*args)
    if synchronize:
        synchronize()
    return output, (perf_counter_ns() - start) / 1e6


def warm(fn, args, warmups, samples, synchronize=None):
    """Median ms of back-to-back calls on the same arguments, nothing else run in
    between. The interleaved figures leave host work (checks, uploads) between
    calls, which evicts the call path from the CPU caches; this is the latency of
    a model called in a loop."""
    for _ in range(warmups):
        fn(*args)
    return median(timed(fn, args, synchronize)[1] for _ in range(samples))


def prepare_flat(case, args, variant, candidate_dir):
    """Stage the chosen source after discovering this specialization offline."""
    import lemma as lm

    probe = lm.compile(case.model, model="openai/gpt-5.4", effort="high")
    # Discover the cache key before the chosen CUDA candidate is staged.
    with patch.dict(os.environ, LEMMA_DEVICE="cpu"):
        probe(*args)
    directory = Path(probe.last.dir)
    if variant == "emitted":
        raise SystemExit("--variant emitted is gone: Lemma writes no CUDA of its own. Use --variant model.")
    if candidate_dir is not None:
        directory.joinpath("candidate.cu").write_bytes((candidate_dir / f"{case.name}.cu").read_bytes())
    print(f"{case.name}: cache={directory}", flush=True)
    # What a candidate is compared with is the spec's own equations, one tensor each.
    return lm.compile(case.model, model="openai/gpt-5.4", effort="high"), probe.last.ir


def resident_call(compiled, arrays, expected):
    """Time a call whose inputs and weights are already on the device.

    New tensors are made from the same arrays and uploaded first, outside the
    clock; the call then finds them on the device, runs the kernels, and brings
    the output back to the host. (PyTorch's resident figure leaves the output on
    the device.) None when the executor keeps nothing resident."""
    import lemma as lm
    from lemma import gpu
    from examples.benchmark_small_architectures import check_outputs

    kernel = compiled.last
    if not isinstance(getattr(kernel, "executor", None), gpu.GpuProgram) or not kernel.executor.immutable_inputs:
        return None, None
    args = tuple(lm.tensor(arr) for arr in arrays)
    bound = dict(zip(compiled.sig.parameters, args, strict=True))
    kernel.executor.preload(kernel.inputs(bound))
    output, ms = timed(compiled, args)
    check_outputs(output, expected, rtol=2e-5, atol=2e-6)
    if compiled.last is not kernel:
        raise RuntimeError("model recompiled during measurement")
    return output, ms


def lemma_run(case, data, device, warmups, variant, candidate_dir, suite="historical"):
    import lemma as lm
    from lemma import gpu
    from examples.benchmark_small_architectures import check_outputs, execution_path, prepare

    details = {}
    times, resident = [], []
    for i, (arrays, expected) in enumerate(data):
        args = tuple(lm.tensor(arr) for arr in arrays)
        if i and i % 2:
            # Alternate the order of the two modes, as the PyTorch side does.
            again, ms_resident = resident_call(compiled, arrays, expected)
            if ms_resident is not None and i > warmups:
                resident.append(ms_resident)
        if i == 0:
            for arg, original in zip(args, arrays, strict=True):
                recovered = arg.numpy()
                assert recovered.dtype == np.float32
                np.testing.assert_array_equal(recovered, original)
            # A saved CUDA reply for this case is replayed whatever the suite.
            staged = suite != "small" or (
                variant == "model" and candidate_dir is not None and (candidate_dir / f"{case.name}.cu").exists())
            if not staged:
                compiled, baseline_ir = prepare(case, args), None
                live = False
            else:
                compiled, baseline_ir = prepare_flat(case, args, variant, candidate_dir)
                live = variant == "model" and candidate_dir is None
            with patch.dict(os.environ, LEMMA_LLM="1" if live else "0"):
                output, ms = timed(compiled, args)
        else:
            output, ms = timed(compiled, args)
        check_outputs(output, expected, rtol=2e-5, atol=2e-6)
        path = execution_path(case, compiled, device)
        if i == 0 and not staged:
            kernel = compiled.last
            details["path"] = path
            if isinstance(kernel.executor, gpu.GpuProgram):
                details["cuda_launches"] = len(kernel.executor.launches)
            elif getattr(kernel, "native", None) is not None:
                details["cuda_launches"] = 1
        elif i == 0:
            kernel = compiled.last
            source = (Path(kernel.dir) / "candidate.cu").read_bytes()
            details["source_sha256"] = hashlib.sha256(source).hexdigest()
            details["baseline_stages"] = len(baseline_ir.defs)
            details["candidate_stages"] = len(kernel.candidate.defs)
            details["changed_ir"] = kernel.candidate != baseline_ir
            if device == "gpu":
                details["cuda_launches"] = len(kernel.executor.launches)
        elif compiled.last is not kernel:
            raise RuntimeError("model recompiled during measurement")
        assert all(out.numpy().dtype == np.float32 for out in as_tuple(output)), "public outputs must be float32"
        if i > warmups:
            times.append(ms)
        if not i % 2:
            again, ms_resident = resident_call(compiled, arrays, expected)
            if ms_resident is not None and i > warmups:
                resident.append(ms_resident)
    results = {"host": median(times)}
    if resident:
        results["resident"] = median(resident)
        args = tuple(lm.tensor(arr) for arr in arrays)
        bound = dict(zip(compiled.sig.parameters, args, strict=True))
        kernel.executor.preload(kernel.inputs(bound))
        results["warm"] = warm(compiled, args, warmups, len(times))
        if compiled.last is not kernel:
            raise RuntimeError("model recompiled during measurement")
    return results, details


TORCH_MODES = ("compile", "compile-reduce-overhead", "compile-max-autotune", "eager")


def measure_inference(data, warmups, host_call, to_numpy, *, upload=None, resident_call=None, synchronize=None):
    """Interleave host-to-host and resident calls on identical fixtures, then time a hot loop."""
    times = {"host": []}
    if upload is not None:
        times["resident"] = []
    for i, (host, expected) in enumerate(data):
        for mode in (reversed(times) if i % 2 else times):
            if mode == "resident":
                resident = upload(host)
                output, ms = timed(resident_call, resident, synchronize)
            else:
                output, ms = timed(host_call, host)
            for out, reference in zip(as_tuple(output), as_tuple(expected), strict=True):
                actual = to_numpy(out)
                assert actual.dtype == np.float32
                assert actual.shape == reference.shape and np.isfinite(actual).all()
                np.testing.assert_allclose(actual, reference, rtol=2e-5, atol=2e-6, equal_nan=False)
            if i > warmups:
                times[mode].append(ms)
    results = {mode: median(samples) for mode, samples in times.items()}
    if upload is not None:
        results["warm"] = warm(resident_call, upload(host), warmups, len(times["resident"]), synchronize)
    return results, {}


def jax_run(case, data, device, warmups):
    import jax
    from examples.jax_architectures import MODELS

    compiled = jax.jit(MODELS[case.name])

    def host_call(*arrays):
        return jax.device_get(compiled(*arrays))

    def upload(arrays):
        return jax.block_until_ready(jax.device_put(arrays, device))

    def resident_call(*arrays):
        return jax.block_until_ready(compiled(*arrays))

    return measure_inference(data, warmups, host_call, np.asarray,
                             upload=upload if device.platform == "gpu" else None, resident_call=resident_call)


def torch_run(case, data, device, warmups, suite="historical", mode="compile"):
    """mode: "eager", or torch.compile with inductor's default mode or one of its
    named modes. reduce-overhead and max-autotune replay CUDA graphs; on these
    batch-1 models their per-call bookkeeping costs more than the launches it
    saves, so the default mode is the faster torch.compile baseline."""
    import torch

    gpu = device == "gpu"
    model = torch_models(suite)[case.name]
    if mode == "eager":
        compiled = model
    else:
        options = {} if mode == "compile" else {"mode": mode.removeprefix("compile-")}
        graphed = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False, **options)
        if options:
            def compiled(*args):
                # Each call is a new step: the previous output is no longer read,
                # so the graph may reuse its memory.
                torch.compiler.cudagraph_mark_step_begin()
                return graphed(*args)
        else:
            compiled = graphed

    def upload(host):
        return tuple(arg.to("cuda", non_blocking=True) for arg in host)

    def transfer(*host):
        output = compiled(*upload(host))
        return tuple(out.cpu() for out in output) if isinstance(output, tuple) else output.cpu()

    hosts = ((tuple(torch.from_numpy(arr) for arr in arrays), expected) for arrays, expected in data)
    with torch.inference_mode():
        return measure_inference(hosts, warmups, transfer if gpu else compiled, lambda out: out.cpu().numpy(),
                                 upload=upload if gpu else None, resident_call=compiled,
                                 synchronize=torch.cuda.synchronize if gpu else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("lemma", "torch", "jax"), required=True)
    parser.add_argument("--variant", choices=("emitted", "model"), default="emitted",
                        help="CUDA proposal to admit on the Lemma backend")
    parser.add_argument("--candidate-dir", type=Path, help="replay <case name>.cu instead of live model generation")
    parser.add_argument("--run-cache", type=Path, help="keep a fresh Lemma cache beneath this directory")
    parser.add_argument("--suite", choices=SUITES, default="historical")
    parser.add_argument("--case", choices=[case.name for suite in SUITES for case in cases(suite)],
                        action="append",
                        help="run a selected architecture (repeatable)")
    parser.add_argument("--torch", choices=TORCH_MODES, default="compile", dest="torch_mode",
                        help="torch backend: torch.compile in inductor's default mode (the default), "
                             "in its reduce-overhead or max-autotune mode (CUDA graphs), or plain eager PyTorch")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=51)
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1:
        parser.error("warmups must be nonnegative and samples must be positive")
    if args.candidate_dir is not None and args.variant != "model":
        parser.error("--candidate-dir requires --variant model")
    if args.backend != "lemma" and (args.variant != "emitted" or args.run_cache):
        parser.error("CUDA proposal selection and --run-cache apply to the Lemma backend")

    with tempfile.TemporaryDirectory() as cache:
        # All backends draw their inputs through the same Case.inputs fixture.
        os.environ["LEMMA_DTYPE"] = "float32"
        if args.backend == "jax":
            from examples.jax_benchmark import configure
            jax_device = configure(args.device)
        elif args.backend == "torch":
            import torch
            torch.set_num_threads(1)
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
            if args.device == "gpu" and not torch.cuda.is_available():
                parser.error("PyTorch cannot access CUDA")
            mode = args.torch_mode.removeprefix("compile-") if args.torch_mode != "compile" else "default"
            print(f"PyTorch {torch.__version__}, " + ("eager" if args.torch_mode == "eager" else
                                                         f"backend=inductor, mode={mode}, fullgraph=True"))
            if args.device == "gpu":
                print(torch.cuda.get_device_name())
        else:
            from lemma import gpu
            if args.run_cache:
                args.run_cache.mkdir(parents=True, exist_ok=True)
                cache = tempfile.mkdtemp(prefix=f"{args.variant}-", dir=args.run_cache)
            os.environ.update(LEMMA_DEVICE=args.device, LEMMA_LLM="0", LEMMA_QUIET="1", LEMMA_CACHE=cache)
            if args.device == "gpu" and not gpu.available():
                parser.error("Lemma cannot access CUDA")
            origin = "emitted" if args.variant == "emitted" else ("replay" if args.candidate_dir else "live model")
            print(f"Lemma variant={origin} strict={os.getenv('LEMMA_STRICT', '0')} cache={cache}",
                  flush=True)
        print(f"device={args.device} dtype=float32 warmups={args.warmups} samples={args.samples}; median ms",
              flush=True)
        failures = []
        for case in cases(args.suite):
            if args.case and case.name not in args.case:
                continue
            digest = hashlib.sha256()
            data = fixtures(case, 1 + args.warmups + args.samples, digest)
            try:
                if args.backend == "lemma":
                    results, details = lemma_run(case, data, args.device, args.warmups,
                                                 args.variant, args.candidate_dir, args.suite)
                elif args.backend == "jax":
                    results, details = jax_run(case, data, jax_device, args.warmups)
                else:
                    results, details = torch_run(case, data, args.device, args.warmups, args.suite,
                                                 mode=args.torch_mode)
            except (OSError, ValueError, RuntimeError, AssertionError) as error:
                print(f"{case.name:20} FAILED: {error}", flush=True)
                failures.append(case.name)
                continue
            fields = " ".join(f"{mode}={ms:.4f}" for mode, ms in results.items())
            metadata = " ".join(f"{key}={value}" for key, value in details.items())
            print(f"{case.name:20} {fields}  fixtures={digest.hexdigest()[:16]} {metadata}", flush=True)
        if failures:
            raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
