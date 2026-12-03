"""Time Granite 3.1 1B-A400M in Lemma, PyTorch or jax.jit, each in its own environment.

Two measurements, both ending when the next token's id is a Python int on the host:

  forward   a 24-token prompt in one pass
  decode    one token at a time against a key/value cache of fixed length; the
            prompt and then 24 generated tokens go through it, and the time is
            per token

    PYTHONPATH=. .venv/bin/python -m examples.benchmark_granite --backend lemma --mode decode
    PYTHONPATH=. .venv-torch/bin/python -m examples.benchmark_granite --backend torch --mode decode
    PYTHONPATH=. .venv-jax/bin/python -m examples.benchmark_granite --backend jax --mode decode

Lemma is asked for LEMMA_DEVICE=gpu and LEMMA_LLM=0 unless they are set: it runs
the proved candidates next to examples/granite.py (examples/.lemma/), or with
--naive the naive lowering, one launch per tensor. Either way every token must
equal the one Hugging Face generates.

The PyTorch and JAX twins run the experts of an arriving token in one of two ways,
gathering the 8 chosen matrices or applying all 32 with weight zero for the
rest (--mixture gather|every); a prompt always uses the second.
"""
import argparse
import os
from statistics import median
from time import perf_counter

import numpy as np

from examples.granite_weights import CONTINUATION_TOKENS, PROMPT_TOKENS, Config, find_weights, read_weights

CONTEXT = 128


def report(name, samples, note=""):
    print(f"{name:38s} median {median(samples):8.3f} ms   best {min(samples):8.3f} ms   n={len(samples)}{note}",
          flush=True)


def lemma_backend(mode, runs, context, naive=False):
    if naive:
        import tempfile
        os.environ["LEMMA_CACHE"] = tempfile.mkdtemp(prefix="lemma-naive-")     # no candidates there
    os.environ.setdefault("LEMMA_DEVICE", "gpu")
    os.environ.setdefault("LEMMA_LLM", "0")
    os.environ.setdefault("LEMMA_QUIET", "1")
    from lemma import gpu
    from examples.granite import Granite

    begin = perf_counter()
    model = Granite()
    prompt, expected = list(PROMPT_TOKENS), list(CONTINUATION_TOKENS)

    def on_gpu(compiled):
        kernel = compiled.last
        if not isinstance(kernel.executor, gpu.GpuProgram):
            raise RuntimeError(f"{compiled.__name__} is not running on the GPU: {kernel.status} ({kernel.detail})")
        return f"{kernel.status}, {len(kernel.executor.launches)} launches"

    samples = []
    if mode == "forward":
        first = int(np.argmax(model(prompt).numpy()))                   # traces, compiles, verifies
        print(f"first call {perf_counter() - begin:.1f} s (load, trace, compile)")
        assert first == expected[0]
        for k in range(runs):
            start = perf_counter()
            token = int(np.argmax(model(prompt).numpy()))
            samples.append((perf_counter() - start) * 1e3)
            assert token == expected[0]
        units = [model.embed, *(u for attend, _, experts in model.blocks for u in (attend, experts)), model.logits]
    else:
        for k in range(runs + 1):
            cache = model.empty_cache(context)
            out = list(prompt)
            times = []
            for position in range(len(prompt) + len(expected) - 1):
                start = perf_counter()
                logits, cache = model.decode(out[position], position, cache)
                token = int(np.argmax(logits.numpy()))
                times.append((perf_counter() - start) * 1e3)
                if position >= len(prompt) - 1:
                    out.append(token)
            assert out[len(prompt):] == expected, "greedy decoding differs from Hugging Face"
            if k:
                samples.extend(times)
            else:
                print(f"first sequence done {perf_counter() - begin:.1f} s after start (load, trace, compile)")
        units = [model.arrive(context), *(u for _, attend, experts in model.blocks for u in (attend, experts)),
                 model.logits]
    states = [on_gpu(u) for u in units]
    print(f"lemma {mode}: a block is {states[1]} and {states[2]}; "
          f"{sum(len(u.last.executor.launches) for u in units) + len(model.blocks)} launches "
          f"per {'pass' if mode == 'forward' else 'token'}, counting one per block that turns the chosen numbers into indices")
    report(f"lemma {'naive ' if naive else ''}{mode}", samples)


def torch_backend(mode, runs, context, variants, mixture):
    import torch
    from examples.torch_granite import Granite, empty_cache
    from examples.torch_qwen import Positions

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    config = Config()
    model = Granite(config, read_weights(), device, gather=mixture == "gather").eval()
    prompt, expected = list(PROMPT_TOKENS), list(CONTINUATION_TOKENS)
    tokens = torch.tensor(prompt, device=device)
    tag = f" ({mixture})" if mode == "decode" else ""

    def forward_samples(fn):
        where = Positions(config, len(prompt), device)
        samples = []
        with torch.no_grad():
            for k in range(runs + 5):
                torch.cuda.synchronize()
                start = perf_counter()
                token = int(fn(tokens, where.cos, where.sin, where.causal).argmax())
                if k >= 5:
                    samples.append((perf_counter() - start) * 1e3)
                assert token == expected[0]
        return samples

    def decode_samples(step, mark=None):
        where = Positions(config, context, device)
        samples = []
        with torch.no_grad():
            for k in range(runs + 1):
                keys, values = empty_cache(config, context, device)
                out = list(prompt)
                for position in range(len(prompt) + len(expected) - 1):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    if mark:
                        mark()
                    logits, keys, values = step(torch.tensor([out[position]], device=device),
                                                torch.tensor([position], device=device),
                                                where.cos, where.sin, where.causal, where.slots, keys, values)
                    token = int(logits.argmax())
                    if mark:             # CUDA graphs reuse their output memory: keep the cache
                        keys, values = keys.clone(), values.clone()
                    if k:
                        samples.append((perf_counter() - start) * 1e3)
                    if position >= len(prompt) - 1:
                        out.append(token)
                assert out[len(prompt):] == expected, "greedy decoding differs from Hugging Face"
        return samples

    def huggingface():
        from pathlib import Path
        from transformers import AutoModelForCausalLM
        theirs = AutoModelForCausalLM.from_pretrained(Path(find_weights()[0]).parent, dtype=torch.float32).to(device).eval()
        samples = []
        with torch.no_grad():
            if mode == "forward":
                for k in range(runs + 5):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    token = int(theirs(tokens[None]).logits[0, -1].argmax())
                    if k >= 5:
                        samples.append((perf_counter() - start) * 1e3)
                    assert token == expected[0]
            else:
                for k in range(runs + 1):
                    past, out = None, list(prompt)
                    for position in range(len(prompt) + len(expected) - 1):
                        torch.cuda.synchronize()
                        start = perf_counter()
                        result = theirs(torch.tensor([[out[position]]], device=device), past_key_values=past,
                                        use_cache=True)
                        past = result.past_key_values
                        token = int(result.logits[0, -1].argmax())
                        if k:
                            samples.append((perf_counter() - start) * 1e3)
                        if position >= len(prompt) - 1:
                            out.append(token)
                    assert out[len(prompt):] == expected
        return samples

    def measure(variant):
        if variant == "huggingface":
            return huggingface()
        if variant == "eager":
            return forward_samples(model.forward) if mode == "forward" else decode_samples(model.decode)
        options = {} if variant == "compile" else {"mode": variant.removeprefix("compile-")}
        if mode == "forward":
            return forward_samples(torch.compile(model.forward, fullgraph=True, **options))
        mark = torch.compiler.cudagraph_mark_step_begin if options else None
        return decode_samples(torch.compile(model.decode, fullgraph=True, **options), mark)

    for variant in variants:
        begin = perf_counter()
        try:
            samples = measure(variant)
        except Exception as e:               # one variant failing does not cost the others their run
            print(f"torch {variant} {mode}: failed ({type(e).__name__}: {str(e).splitlines()[0][:200]})", flush=True)
            continue
        report(f"torch {variant} {mode}{'' if variant == 'huggingface' else tag}", samples,
               f"   (total {perf_counter() - begin:.0f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("lemma", "torch", "jax"), required=True)
    parser.add_argument("--mode", choices=("forward", "decode"), default="decode")
    parser.add_argument("--runs", type=int, default=None, help="timed passes (forward) or sequences (decode)")
    parser.add_argument("--context", type=int, default=CONTEXT, help="rows of the key/value cache")
    parser.add_argument("--naive", action="store_true", help="lemma only: ignore the candidates")
    parser.add_argument("--variants", default="eager,compile,compile-reduce-overhead,huggingface",
                        help="torch only: which of eager, compile, compile-reduce-overhead, huggingface")
    parser.add_argument("--mixture", choices=("gather", "every"), default="gather",
                        help="PyTorch or JAX decode: how the twin runs the experts of one token")
    args = parser.parse_args()
    runs = args.runs or (50 if args.mode == "forward" else 3)
    if args.backend == "lemma":
        lemma_backend(args.mode, runs, args.context, args.naive)
    elif args.backend == "jax":
        from examples.jax_decoder import benchmark
        samples = benchmark(Config(), read_weights(), PROMPT_TOKENS, CONTINUATION_TOKENS,
                            args.mode, runs, args.context, args.mixture)
        tag = f" ({args.mixture})" if args.mode == "decode" else ""
        report(f"jax.jit {args.mode}{tag}", samples)
    else:
        torch_backend(args.mode, runs, args.context, args.variants.split(","), args.mixture)
