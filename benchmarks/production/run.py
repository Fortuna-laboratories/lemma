"""Run `lemma verify` over every ported production kernel and report what was proved.

Each kernel lives in its own directory here:

    <name>/spec.py     the Lemma implementation: one @lm.compile function, called once at fixed shapes
    <name>/kernel.cu   the upstream CUDA, flattened (templates instantiated, helpers inlined), not rewritten
    <name>/meta.json   {"kernel": "<compiled function name>", "source": "<pinned URL>", ...}
    <name>/NOTES.md    provenance: every change made while flattening, and why

Usage:
    python benchmarks/production/run.py                 # every kernel
    python benchmarks/production/run.py vllm-rmsnorm    # some kernels
    python benchmarks/production/run.py --timeout 60 --json results.json

Exit code is 0 whatever the verdicts; the report is the result. Nothing runs on a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def kernels(names: list[str]) -> list[Path]:
    dirs = sorted(p for p in HERE.iterdir() if (p / "spec.py").is_file() and (p / "kernel.cu").is_file())
    if names:
        wanted = set(names)
        dirs = [d for d in dirs if d.name in wanted]
        missing = wanted - {d.name for d in dirs}
        if missing:
            sys.exit(f"no such kernel directories: {', '.join(sorted(missing))}")
    return dirs


def verify(d: Path, timeout: float, prover: str | None) -> dict:
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").is_file() else {}
    cmd = [sys.executable, "-m", "lemma", "verify", "spec.py", "kernel.cu"]
    if meta.get("kernel"):
        cmd += ["--kernel", meta["kernel"]]
    if prover:
        cmd += ["--prover", prover]
    env = dict(os.environ)
    env.setdefault("BEND_NO_TELEMETRY", "1")
    env["PATH"] = f"{Path.home() / '.bend' / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    env.setdefault("LEMMA_DEVICE", "cpu")
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=timeout)
        code, out = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        code = None
        out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
    seconds = round(time.monotonic() - t0, 2)
    verdict = {0: "proved", 1: "refused", 2: "undecided", None: "timeout"}.get(code, f"exit {code}")
    stage = re.search(r"^\s*stage\s+(\S+)", out, re.M)
    return {"kernel": d.name, "verdict": verdict, "seconds": seconds,
            "stage": stage.group(1) if stage else None, "output": out[-4000:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--prover", help="a prover overlay directory, as for `lemma verify --prover`")
    ap.add_argument("--json", help="write every result, with the verifier's output, here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the verifier's output of each refusal")
    a = ap.parse_args()
    results = []
    for d in kernels(a.names):
        r = verify(d, a.timeout, a.prover)
        results.append(r)
        print(f"{r['verdict']:9} {r['seconds']:7.1f}s  {r['stage'] or '':10} {r['kernel']}", flush=True)
        if a.verbose and r["verdict"] != "proved":
            print("    " + r["output"].strip().replace("\n", "\n    "))
    proved = [r for r in results if r["verdict"] == "proved"]
    print(f"\n{len(proved)}/{len(results)} proved", end="")
    if proved:
        times = sorted(r["seconds"] for r in proved)
        print(f"; proved in median {times[len(times) // 2]:.1f}s, max {times[-1]:.1f}s", end="")
    print()
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
