"""Run the public compiler on the original on-disk proposal in either checkout.

Set PYTHONPATH to the target checkout and run this script in a fresh process.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import lemma as lm
from examples import transformer
from lemma import control_frontend, prove, verify
from lemma.control_compile import ControlKernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", choices=["0", "1"], required=True)
    parser.add_argument("--fn", choices=["replay", "parallel"], required=True)
    args = parser.parse_args()
    os.environ.update(LEMMA_LLM="0", LEMMA_DEVICE="cpu", LEMMA_QUIET="1", LEMMA_DTYPE="float64",
                      LEMMA_STRICT=args.strict)
    lm.manual_seed(0)
    rng = np.random.default_rng(1234)
    layer = transformer.TransformerLayer(4, 3, 6)
    for projection in vars(layer).values():
        projection.weight = lm.tensor(rng.normal(scale=.5, size=projection.weight.shape))
    x = lm.tensor(rng.normal(size=(1, 16, 4)))
    fn = getattr(transformer, args.fn)
    with tempfile.TemporaryDirectory() as cache:
        os.environ["LEMMA_CACHE"] = cache
        root = Path(lm.__file__).resolve().parents[1]
        proposal = json.loads((root / "examples/proposals/transformer_replay_loop.json").read_text())
        if args.fn == "parallel":
            proposal["body"] = proposal["body"].replace("return tuple(outputs)", "return (*outputs, *keys, *values)")
            proposal["align"] = ["t", "i"]
        compiled = lm.compile(fn, loops=True, model="test/model", effort="high")
        bound = dict(x=x, layer=layer)
        cells, _, _ = compiled._discover(bound)
        captured = control_frontend.capture(fn, bound, cells)
        kernel = ControlKernel(fn, captured, compiled.pi_options)
        directory = Path(verify.kernel_dir(fn, kernel))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "candidate.loop.json").write_text(json.dumps(proposal))
        prove.check_generated.cache_clear()
        start = perf_counter()
        try:
            actual = compiled(x, layer)
        except verify.Rejected as exc:
            status, reason, installed = "refused", str(exc), False
        else:
            status, reason = compiled.status, compiled.last.detail
            installed = getattr(compiled.last, "relational_candidate", None) is not None
        elapsed = perf_counter() - start
        if status != "refused":
            expected = fn(x, layer)
            assert all(np.allclose(y.numpy(), z.numpy(), rtol=2e-6, atol=2e-7)
                       for y, z in zip(actual, expected, strict=True))
        print(json.dumps({"checkout": str(root), "function": args.fn, "strict": args.strict,
                          "status": status, "reason": reason, "cache_rewrite_installed": installed,
                          "seconds_to_first_result": elapsed}))


if __name__ == "__main__":
    main()
