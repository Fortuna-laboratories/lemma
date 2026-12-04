"""Verify the CUDA source with symbolic reductions. Pass a directory to save the Bend claim."""
import os
from pathlib import Path
import sys
from time import perf_counter

from lemma import autoprove, core, kernels, prove
from lemma.core import Add, Const, Def, Fn, IBin, IConst, IVar, Input, Max, Mul, Neg, Program, Read, Sum


def attention_spec():
    tokens, width = 10_000, 64
    r, d = IVar("r"), IVar("d")
    score = Read("score", (r,))
    weight = Read("weight", (r,))
    inputs = [Input("query", (width,)), Input("keys", (tokens, width)), Input("values", (tokens, width))]
    dot = Sum("d", width, Mul(Read("query", (d,)), Read("keys", (r, d))))
    peak = Max("r", tokens - 1, Read("score", (IBin("+", r, IConst(1)),)), Read("score", (IConst(0),)))
    defs = [
        Def("score", ("r",), (tokens,), Mul(dot, Const(width ** -0.5))),
        Def("peak", (), (), peak),
        Def("weight", ("r",), (tokens,), Fn("exp", Add(score, Neg(Read("peak", ()))))),
        Def("total", (), (), Sum("r", tokens, weight)),
        Def("prob", ("r",), (tokens,), Mul(weight, Fn("recip", Read("total", ())))),
        Def("context", ("d",), (width,), Sum("r", tokens, Mul(Read("prob", (r,)), Read("values", (r, d))))),
    ]
    return core.normalize(Program(inputs, defs, ["context"]))


def main():
    os.environ["LEMMA_STRICT"] = "1"
    os.environ["LEMMA_DEVICE"] = "cpu"
    spec = attention_spec()
    src = Path(__file__).with_name("attend.cu").read_text()
    print("Lifting CUDA", flush=True)
    start = perf_counter()
    candidate, plan = kernels.lift(src, spec)
    print(f"Lifted {len(plan.launches)} launch in {perf_counter() - start:.6f} s", flush=True)

    # Supplying the symbolic certificate keeps prove.check on its Bend replay path.
    # It cannot fall back to enumerating the elements of a fixed-shape program.
    print("Proving symbolic equivalence", flush=True)
    start = perf_counter()
    laws = prove.laws(spec, candidate)
    certificate = autoprove.synthesize(spec, candidate, laws)
    result = prove.check(spec, candidate, proof=certificate, timeout=60)
    print(f"Proof took {perf_counter() - start:.6f} s")
    print(f"ok={result.ok}, claim={bool(result.claim)}, reason={result.reason}")
    if not result.ok or not result.claim:
        raise SystemExit(result.output or result.reason)
    if len(sys.argv) > 1:
        directory = Path(sys.argv[1])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "CLAIM.bend").write_text(result.claim)
        (directory / "PROOF.bend").write_text(certificate)
        (directory / "spec.lm").write_text(spec.text())
        (directory / "candidate.lm").write_text(candidate.text())


if __name__ == "__main__":
    main()
