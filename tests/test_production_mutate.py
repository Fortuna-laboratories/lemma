"""benchmarks/production/mutate.py: one-token mutants of a kernel, each run through `lemma verify`."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lemma import clang, prove

TOOL = Path(__file__).resolve().parent.parent / "benchmarks" / "production" / "mutate.py"

pytestmark = pytest.mark.skipif(prove.bend_binary() is None or not clang.available(),
                                reason="needs Bend and libclang")

SPEC = "import lemma as lm\n\n@lm.compile\ndef axpy(x, y):\n    return 2.0 * x + y\n\naxpy(lm.rand(8), lm.rand(8))\n"
KERNEL = """// lemma: launch axpy grid 1 block 8
__global__ void axpy(float* ret, const float* x, const float* y) {
    // 2.0f * x[t] + 1 is a comment and is never mutated
    int t = threadIdx.x;
    ret[t] = 2.0f * x[t] + y[t] + 0.0f;
}
"""


def make(root, kernel=KERNEL, curated=None):
    d = root / "axpy"
    d.mkdir()
    (d / "spec.py").write_text(SPEC)
    (d / "kernel.cu").write_text(kernel)
    (d / "meta.json").write_text(json.dumps({"kernel": "axpy"}))
    if curated is not None:
        (d / "mutants.json").write_text(json.dumps(curated))
    return d


def run(d, *args):
    out = d.parent / "out.json"
    env = {**os.environ, "LEMMA_DEVICE": "cpu"}
    p = subprocess.run([sys.executable, str(TOOL), str(d), "--json", str(out), "--timeout", "300", *args],
                       capture_output=True, text=True, env=env)
    return p, (json.loads(out.read_text()) if out.exists() else None)


def test_mutants_are_deterministic_and_stay_out_of_comments(tmp_path):
    d = make(tmp_path)
    a, _ = run(d, "--list")
    b, _ = run(d, "--list")
    assert a.returncode == 0 and a.stdout == b.stdout
    assert "threadIdx" in a.stdout
    assert not any(line.split()[1] == "L2" for line in a.stdout.splitlines() if len(line.split()) > 1)


def test_wrong_kernels_are_killed_and_a_no_op_survives(tmp_path):
    d = make(tmp_path)
    p, report = run(d, "-j", "4")
    assert p.returncode == 1, p.stdout + p.stderr           # a survivor makes the run exit 1
    survivors = [m for m in report["mutants"] if m["status"] == "SURVIVED"]
    # `+ 0.0f` to `- 0.0f` is the one mutant that leaves the value alone
    assert [m["after"] for m in survivors] == ["ret[t] = 2.0f * x[t] + y[t] - 0.0f;"]
    killed = [m for m in report["mutants"] if m["status"] == "killed"]
    assert len(killed) >= 6
    assert {"front-end", "prove"} <= {m["stage"] for m in killed}
    assert report["summary"]["survived"] == 1


def test_curated_mutants_run_and_find_must_match_once(tmp_path):
    d = make(tmp_path, curated=[{"id": "block-of-4", "find": "block 8", "replace": "block 4", "why": "half the threads"}])
    p, report = run(d, "--only-curated")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [m["id"] for m in report["mutants"]] == ["curated:block-of-4"] and report["mutants"][0]["status"] == "killed"
    other = tmp_path / "bad"
    other.mkdir()
    d2 = make(other, curated=[{"id": "x", "find": "float", "replace": "int", "why": "occurs several times"}])
    p, _ = run(d2, "--only-curated")
    assert p.returncode == 2


def test_an_unproved_kernel_exits_2(tmp_path):
    d = make(tmp_path, kernel=KERNEL.replace("2.0f * x[t]", "3.0f * x[t]"))
    p, _ = run(d, "--limit", "2")
    assert p.returncode == 2 and "not proved" in p.stdout + p.stderr
