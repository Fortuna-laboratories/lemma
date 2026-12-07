"""Reproduce the CPU experiment from the repository root with PYTHONPATH=."""
import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

import induction
import lemma as lm
from examples import transformer
from lemma import control, control_frontend, prove, relational_terms, structured_proposal, verify

FIXTURE = Path(transformer.__file__).parent / "proposals/transformer_replay_loop.json"


def renamed_cache(x, layer):
    stream, first, second = [], [], []
    for pos in range(x.shape[1]):
        row, a, b = transformer.decode(x[:, pos], first, second, layer)
        stream.append(row)
        first.append(a)
        second.append(b)
    return (*stream, *first, *second)


def copy_rows(x, layer):
    outputs = []
    for t in range(x.shape[1]):
        outputs.append(x[:, t])
    return tuple(outputs)


def copy_with_local(x, layer):
    stream = []
    for pos in range(x.shape[1]):
        item = x[:, pos]
        stream.append(item)
    return tuple(stream)


def captured(fn, x, layer):
    bound = {"x": x, "layer": layer}
    cells, _, _ = lm.compile(fn, loops=True)._discover(bound)
    result = control_frontend.capture(fn, bound, cells)
    if result is None:
        raise ValueError(f"could not capture {fn.__name__}")
    return result


@dataclass
class Case:
    name: str
    reference: control_frontend.Capture
    candidate: control.Program
    hints: dict
    correct: bool


def cases(x, layer):
    prefill = captured(transformer.parallel, x, layer)
    cache = captured(transformer.cached, x, layer)
    renamed = captured(renamed_cache, x, layer)
    replay = captured(transformer.replay, x, layer)
    # All actual functions see the very same tensor handles through their captures.
    for cap in (cache, renamed, replay):
        assert cap.cells.keys() == prefill.cells.keys()
        assert all(cap.cells[k] is prefill.cells[k] for k in cap.cells)
    saved = json.loads(FIXTURE.read_text())
    body = saved["body"]
    invariant = saved["invariant"]

    def decode(reference, body):
        # Empty placeholders are sufficient to parse the historical proposal format.
        raw = json.dumps({"body": body, "align": [], "invariant": {}})
        return structured_proposal.decode(reference.program, raw)[0]

    old = {"align": ["end", "i"], "invariant": invariant}
    direct = {"align": ["t", "t"], "invariant": invariant}
    inline = {"align": ["t", "i"], "invariant": invariant}
    all_rows = body.replace("return tuple(outputs)", "return (*outputs, *keys, *values)")
    assert all_rows != body

    def stale(field):
        parts = ["now[0]", "now[1]", "now[2]"]
        parts[field] = f"first[{field}]"
        return all_rows.replace(
            "query, key, value = project_qkv(row)",
            "now = project_qkv(row)\n    first = project_qkv(x[:, 0])\n    query, key, value = ("
            + ", ".join(parts) + ")",
        )

    variants = [
        ("saved_body_all_returns", all_rows, True),
        ("stale_key", stale(1), False),
        ("stale_value", stale(2), False),
        ("swapped_return_caches", all_rows.replace("*outputs, *keys, *values", "*outputs, *values, *keys"), False),
        ("wrong_output", all_rows.replace("outputs.append(finish_layer(row, attention))",
                                         "outputs.append(row - finish_layer(row, attention))"), False),
    ]
    control_ref = captured(copy_rows, x, layer)
    control_cand = captured(copy_with_local, x, layer)
    return [
        Case("row_copy_control", control_ref, control_cand.program,
             {"align": ["t", "pos"], "invariant": {"stream": {"history": "outputs"}}}, True),
        Case("exact_parallel_cached", prefill, cache.program, direct, True),
        Case("renamed_locals", prefill, renamed.program, {"align": ["t", "pos"], "invariant": {
            "first": invariant["keys"], "second": invariant["values"], "stream": invariant["outputs"]}},
             True),
        Case("historical_replay", replay, decode(replay, body), old, True),
        *(Case(name, prefill, decode(prefill, body), inline, correct)
          for name, body, correct in variants),
    ]


def inputs(n, seed=1234, batch=1):
    lm.manual_seed(0)
    rng = np.random.default_rng(seed)
    layer = transformer.TransformerLayer(4, 3, 6)
    for projection in vars(layer).values():
        projection.weight = lm.tensor(rng.normal(scale=.5, size=projection.weight.shape))
    return lm.tensor(rng.normal(size=(batch, n, 4))), layer


def numeric(case, x, layer):
    actual = control.run(control.lower(case.candidate), (x, layer), case.reference.cells)
    expected = control.run(control.lower(case.reference.program), (x, layer), case.reference.cells)
    return (len(actual) == len(expected) and all(a.shape == b.shape and
            np.allclose(a.numpy(), b.numpy(), rtol=2e-6, atol=2e-7)
            for a, b in zip(actual, expected, strict=True)))


def cold_trial(operation):
    # Discard both the Bend verdict cache and the symbolic term cache between
    # methods and samples; OS/toolchain caches are warm after the first run.
    prove.check_generated.cache_clear()
    relational_terms._normalize_cached.cache_clear()
    calls = 0
    original = subprocess.run
    bend = os.path.realpath(prove.bend_binary())

    def counted(args, *rest, **kwargs):
        nonlocal calls
        if isinstance(args, (list, tuple)) and os.path.realpath(str(args[0])) == bend:
            calls += 1
        return original(args, *rest, **kwargs)

    with patch.object(subprocess, "run", counted):
        start = perf_counter()
        status, detail = operation()
        elapsed = perf_counter() - start
    return {"status": status, "reason": detail.splitlines()[0], "seconds": elapsed, "bend_calls": calls}


def stock(case, supplied):
    r = prove.check(case.reference.program, case.candidate, invariant=case.hints if supplied else None)
    return ("admitted" if r.ok and r.claim is not None else "refused"), r.reason


def experimental(case, directory=None):
    r = induction.compare(case.reference.program, case.candidate, directory)
    status = "certificate checked" if r.checked else "proof failed" if r.stage == "induction" else r.stage
    return status, r.detail


def compiler_checks(x, layer):
    observations = {}
    for fn in (transformer.parallel, transformer.cached):
        with tempfile.TemporaryDirectory() as cache, patch.dict(os.environ, {"LEMMA_CACHE": cache}):
            f = lm.compile(fn, loops=True)
            start = perf_counter()
            try:
                f(x, layer)
            except verify.Rejected as exc:
                status, why = "refused", str(exc)
            else:
                status, why = f.status, f.last.detail
            observations[fn.__name__] = {"status": status, "reason": why, "seconds": perf_counter()-start}
    return observations


def certificate_controls(case, directory):
    """Try to break the proof by changing the guess, data, and candidate independently."""
    spec, candidate = case.reference.program, case.candidate
    claim = (directory / "CLAIM.bend").read_bytes()
    proof = (directory / "Proof.bend").read_bytes()
    guess = induction._guess

    def swapped_guess(reference, loop):
        targets = guess(reference, loop)
        keys, values = loop.outputs[1:]
        targets[keys], targets[values] = targets[values], targets[keys]
        return targets

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        with patch.object(induction, "_guess", swapped_guess):
            bad = induction.compare(spec, candidate, out)
        assert not bad.checked and bad.stage == "induction" and "SOME PROOFS FAIL" in bad.detail
        assert (out / "CLAIM.bend").read_bytes() == claim
        assert (out / "Proof.bend").read_bytes() != proof

        x, layer = inputs(3, seed=927, batch=2)
        moved = induction.compare(captured(transformer.parallel, x, layer).program,
                                  captured(transformer.cached, x, layer).program, out)
        assert moved.checked and (out / "CLAIM.bend").read_bytes() == claim
        assert (out / "Proof.bend").read_bytes() == proof

        entry = candidate.functions[0]
        ret = entry.body[-1].value
        outputs, keys, values = ret.args
        changed_ret = control.Return(replace(ret, args=(outputs, values, keys)))
        changed_entry = replace(entry, body=(*entry.body[:-1], changed_ret))
        changed = replace(candidate, functions=(changed_entry, *candidate.functions[1:]))
        wrong = induction.compare(spec, changed, out)
        assert not wrong.checked and wrong.stage == "induction" and "SOME PROOFS FAIL" in wrong.detail
        assert (out / "CLAIM.bend").read_bytes() != claim
        dependencies = tuple((name, (out / name).read_text()) for name in ("Relational.bend", "CLAIM.bend"))
        reused, log = prove.check_generated("Proof.bend", proof.decode(), dependencies, prove.bend_binary(), 60)
        assert not reused and "SOME PROOFS FAIL" in log
    return {
        "claim_sha256": sha256(claim).hexdigest(),
        "proof_sha256": sha256(proof).hexdigest(),
        "swapped_guess": "same claim, different proof, Bend rejected",
        "different_length_batch_and_weights": "byte-identical claim and proof, Bend checked",
        "swapped_candidate_returns": "different claim, Bend rejected the original proof",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="limit to a named case")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.update(LEMMA_LLM="0", LEMMA_DEVICE="cpu", LEMMA_DTYPE="float64", LEMMA_STRICT="1",
                      LEMMA_QUIET="1")
    if prove.bend_binary() is None:
        raise SystemExit("Bend is required")
    x, layer = inputs(16)
    selected = [c for c in cases(x, layer) if not args.case or c.name in args.case]
    if not selected or (args.case and set(args.case) != {c.name for c in selected}):
        parser.error("unknown case")
    result = {"repeats": args.trials, "python": sys.version, "machine": platform.machine(), "numpy": np.__version__,
              "compiler_16_tokens": compiler_checks(x, layer), "cases": {}}
    for case in selected:
        # Keep weights fixed within each paired comparison. Include more than
        # one batch to exercise the distinction between batch and token axes.
        sample = {}
        for n in (0, 1, 3, 8, 16):
            for batch, seed in ((1, 42), (2, 73)):
                point = lm.tensor(np.random.default_rng(seed).normal(size=(batch, n, 4)))
                sample[f"n{n}_b{batch}"] = numeric(case, point, layer)
        sample["zeros_16"] = numeric(case, lm.zeros(*x.shape), layer)
        assert all(sample.values()) == case.correct
        assert sample["zeros_16"], f"{case.name} should agree on the all-zero example"
        methods = {
            "stock": lambda: stock(case, False),
            "stock_with_hint": lambda: stock(case, True),
            "prototype": lambda: experimental(case),
        }
        observed = {method: [] for method in methods}
        for trial in range(args.trials + 1):
            order = list(methods)
            for method in order[trial % len(order):] + order[:trial % len(order)]:
                row = cold_trial(methods[method])
                if trial:
                    observed[method].append(row)
        for trials in observed.values():
            assert len({r["status"] for r in trials}) == 1
        proof_status = observed["prototype"][0]["status"]
        assert proof_status == ("certificate checked" if case.correct else "proof failed"), (case.name, observed)
        if case.correct:
            assert experimental(case, args.output / case.name)[0] == "certificate checked"
        result["cases"][case.name] = {"correct": case.correct, "numeric_matches": sample, "methods": observed}
        print(case.name, {k: (v[0]["status"], round(median(r["seconds"] for r in v), 3),
                             v[0]["bend_calls"]) for k, v in observed.items()}, flush=True)
        (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for case in selected:
        if case.name == "exact_parallel_cached":
            controls = certificate_controls(case, args.output / case.name)
            (args.output / "certificate-controls.json").write_text(json.dumps(controls, indent=2) + "\n")


if __name__ == "__main__":
    main()
