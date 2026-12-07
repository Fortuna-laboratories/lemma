"""Check the local pretrained decoders against a separately loaded Hugging Face model.

Run once per model with --reference in a transformers environment, then without
that flag in the Lemma environment. Both commands use the same output directory.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np


def checkpoints(name):
    if name == "qwen":
        from examples.qwen_weights import PROMPT_TOKENS, find_weights
        return list(PROMPT_TOKENS), Path(find_weights()).parent
    from examples.granite_weights import PROMPT_TOKENS, find_weights
    return list(PROMPT_TOKENS), Path(find_weights()[0]).parent


def hf(tokens, snapshot, path):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(3)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation="eager").eval()
    with torch.inference_mode():
        scores = model(torch.tensor([tokens]), use_cache=False).logits[0].numpy()
    np.savez(path, tokens=tokens, scores=scores, snapshot=snapshot.name)


def file_backed_parameters(model, backing):
    """Allow the OS to reclaim cold expert weights during full-size CPU tracing."""
    for module in [*model.layers, model.head]:
        for weight in module.parameters():
            data = weight._v.data
            if data.nbytes < 1024 * 1024:
                continue
            offset = backing.seek(0, 2)
            backing.truncate(offset + data.nbytes)
            mapped = np.memmap(backing, mode="r+", shape=data.shape, dtype=data.dtype, offset=offset)
            mapped[:] = data
            mapped.flush()
            weight._v.data = mapped


def check(name, tokens, snapshot, path):
    if name == "qwen":
        from examples.qwen import Qwen as Model
    else:
        from examples.granite import Granite as Model
    with np.load(path) as ref:
        assert snapshot.name == str(ref["snapshot"]) and np.array_equal(tokens, ref["tokens"])
        expected = ref["scores"]
    shipped = Path(__file__).resolve().parents[2] / "examples/.lemma"
    with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryFile(dir=Path.cwd()) as backing:
        os.environ.update(LEMMA_CACHE=cache, LEMMA_DEVICE="cpu", LEMMA_LLM="0", LEMMA_STRICT="1",
                          LEMMA_DTYPE="float32", LEMMA_QUIET="1")
        for source in shipped.glob("*/candidate.cu"):
            directory = Path(cache, source.parent.name)
            directory.mkdir(exist_ok=True)
            shutil.copyfile(source, directory / source.name)
        model = Model()
        if name == "granite":
            file_backed_parameters(model, backing)
        units = [model.embed, model.logits, model.arrive(128), *(u for layer in model.blocks for u in layer)]
        for unit in units:
            unit.loops = True
        if name == "granite":
            # The CPU interpreter allocates large temporary arrays for routed experts.
            # Collect its recursive evaluation closures between units.
            def collect_after(unit):
                def run(*args):
                    result = unit(*args)
                    gc.collect()
                    return result
                return run
            model.blocks = [tuple(collect_after(u) for u in layer) for layer in model.blocks]
        # The first call traces a specialization. Repeat it to exercise the installed executor.
        model(tokens)
        prompt = model(tokens).numpy().copy()
        print(name, "prefill complete", flush=True)
        model.decode(tokens[0], 0, model.empty_cache(128))
        memory = model.empty_cache(128)
        scores = []
        for position, token in enumerate(tokens):
            logits, memory = model.decode(token, position, memory)
            scores.append(logits.numpy())
            if (position + 1) % 8 == 0:
                print(name, "decoded", position + 1, flush=True)
        scores = np.stack(scores)
        statuses = [k.status for u in units for k in u.kernels.values()]
        assert all(u.kernels for u in units) and statuses and all(s == "verified" for s in statuses)
        metrics = {"model": name, "snapshot": snapshot.name, "layers": len(model.blocks),
                   "tokens": len(tokens), "unit_specializations_verified": len(statuses),
                   "prefill_max_abs": float(abs(prompt - expected[-1]).max()),
                   "decode_max_abs": float(abs(scores - expected).max()),
                   "top1_matches": int((scores.argmax(-1) == expected.argmax(-1)).sum())}
        print(json.dumps(metrics), flush=True)
        for actual, want in ((prompt, expected[-1]), (scores, expected)):
            assert actual.shape == want.shape and np.isfinite(want).all()
            np.testing.assert_allclose(actual, want, rtol=2e-4, atol=2e-3, equal_nan=False)
            np.testing.assert_array_equal(actual.argmax(-1), want.argmax(-1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen", "granite"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    tokens, snapshot = checkpoints(args.model)
    path = args.directory / f"{args.model}.npz"
    if args.reference:
        hf(tokens, snapshot, path)
    else:
        check(args.model, tokens, snapshot, path)
