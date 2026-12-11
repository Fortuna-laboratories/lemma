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
    python benchmarks/production/run.py --compare baseline.json   # what each change moved, kernel by kernel

Exit code is 0 whatever the verdicts; the report is the result. Nothing runs on a GPU.

A proof is about the text of kernel.cu, so that text has to be one NVIDIA's compiler accepts.
Where NVRTC is installed (`nvrtc_check.py`), every kernel is also compiled with it, and a
kernel counts as proved only if NVRTC accepts the very text that was proved. PORTING.md has
the rules a port follows.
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
sys.path.insert(0, str(HERE))
import nvrtc_check  # noqa: E402  (a sibling file, not part of the lemma package)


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
    for stale in d.glob(".lemma/*/agreed.cu"):
        stale.unlink()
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
            "stage": stage.group(1) if stage else None, "nvrtc": nvrtc(d, meta), "output": out[-4000:]}


def nvrtc(d: Path, meta: dict) -> str:
    """Whether NVIDIA's compiler accepts kernel.cu as it stands: "ok", "rejected: <first error>",
    or "unavailable" where NVRTC is not installed. `"std"` in meta.json picks the dialect."""
    if nvrtc_check.library() is None:
        return "unavailable"
    ok, log, _ = nvrtc_check.compile_cuda((d / "kernel.cu").read_text(), "kernel.cu", meta.get("std", "c++14"))
    if ok:
        # and with what the reading assumed of the compiler's types after it (`lemma verify` writes agreed.cu)
        for agreed in sorted(d.glob(".lemma/*/agreed.cu")):
            ok, log, _ = nvrtc_check.compile_cuda(agreed.read_text(), "agreed.cu", meta.get("std", "c++14"))
            if not ok:
                break
    if ok:
        return "ok"
    first = next((line.strip() for line in log.splitlines() if "error" in line), "no error line")
    return f"rejected: {first[:200]}"


def first_failure(output: str) -> str:
    """The line of a refusal that says why: `candidate rejected by the front-end: ...`, or the
    stage's own message. Empty for a proved kernel."""
    for line in output.splitlines():
        line = line.strip()
        if line.startswith(("candidate rejected", "candidate not proven", "could not", "the spec")):
            return line
    return ""


def compare(old_path: str, results: list[dict]) -> None:
    """Print, for every kernel run, whether its verdict, stage or first failure differs from the
    one in `old_path` (a file written by --json). A change to the reader is meant to cover a
    class of constructs, so it should move the first failure of kernels other than the one
    it was written for: a kernel whose first failure stayed put after a change that was meant
    for its construct is a sign the change served only the kernel it was made for."""
    before = {r["kernel"]: r for r in json.loads(Path(old_path).read_text())}
    moved = same = 0
    print(f"\nagainst {old_path}:")
    for r in results:
        old = before.get(r["kernel"])
        if old is None:
            print(f"  new       {r['kernel']}")
            continue
        was, now = (old["verdict"], old["stage"], first_failure(old["output"])), (r["verdict"], r["stage"], first_failure(r["output"]))
        if was == now:
            same += 1
            continue
        moved += 1
        if now[0] == "proved":
            print(f"  PROVED    {r['kernel']}  (was {was[0]} at {was[1]}: {was[2][:100]})")
        else:
            print(f"  moved     {r['kernel']}: [{was[1]}] {was[2][:90]}\n             -> [{now[1]}] {now[2][:90]}")
    print(f"  {moved} moved, {same} the same")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--prover", help="a prover overlay directory, as for `lemma verify --prover`")
    ap.add_argument("--json", help="write every result, with the verifier's output, here")
    ap.add_argument("--compare", metavar="OLD.json", help="report how each kernel differs from an earlier --json run")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the verifier's output of each refusal")
    a = ap.parse_args()
    results = []
    for d in kernels(a.names):
        r = verify(d, a.timeout, a.prover)
        results.append(r)
        print(f"{r['verdict']:9} {r['seconds']:7.1f}s  {r['stage'] or '':10} nvrtc:{r['nvrtc'].split(':')[0]:11} "
              f"{r['kernel']}", flush=True)
        if a.verbose and r["verdict"] != "proved":
            print("    " + r["output"].strip().replace("\n", "\n    "))
    checked = any(r["nvrtc"] != "unavailable" for r in results)
    accepted = [r for r in results if r["nvrtc"] == "ok"]
    # With NVRTC at hand, a proof counts only for a text NVIDIA's compiler accepts.
    proved = [r for r in results if r["verdict"] == "proved" and (r["nvrtc"] == "ok" or not checked)]
    unusable = [r["kernel"] for r in results if r["verdict"] == "proved" and checked and r["nvrtc"] != "ok"]
    print(f"\n{len(proved)}/{len(results)} proved", end="")
    if checked:
        print(f" (and accepted by NVRTC); {len(accepted)}/{len(results)} texts accepted by NVRTC", end="")
    if unusable:
        print(f"; PROVED BUT REJECTED BY NVRTC, not counted: {', '.join(unusable)}", end="")
    if proved:
        times = sorted(r["seconds"] for r in proved)
        print(f"; proved in median {times[len(times) // 2]:.1f}s, max {times[-1]:.1f}s", end="")
    print()
    if a.compare:
        compare(a.compare, results)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
