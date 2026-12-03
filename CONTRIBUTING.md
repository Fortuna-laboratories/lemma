# Contributing to Lemma

Lemma's quality is mainly bottlenecked by **false negatives** in the verifier: valid, equivalent CUDA kernels or IR rewrites that the prover cannot yet prove.

Because Lemma separates **untrusted proof search** from the **Trusted Computing Base (TCB)**, fixes to the untrusted prover layer are verified mechanically by Bend in CI and fast-tracked for maintainer review.

---

## Two-tier PR system

### Tier 1 — Untrusted prover, Bend lemmas, and false-negative tests (fast-track)

A PR is classified as **Tier 1** if it touches **only** these paths:

- Proof search & certificate generation:
  - `lemma/autoprove.py`
  - `lemma/normal.py`
  - `lemma/algebra.py`
  - `lemma/sumproof.py`
  - `lemma/glue.py`
  - `lemma/loop_glue.py`
- Proved Bend lemma libraries (checked with `bend --check-only`, no axioms or holes):
  - `lemma/bend/Lemmas.bend`
  - `lemma/bend/LoopLemmas.bend`
- False-negative regression tests:
  - `tests/false_negatives/*.py`

**Why Tier 1 PRs are fast-tracked:**
1. The claim (`prove.claim` / `loop_claim.claim`) and Bend's checker (`bend --check-only`) live in Tier 2 and cannot be modified by a Tier 1 PR.
2. CI runs `scripts/check_tier1_pr.py` from the unmodified `main` branch to verify the file allowlist, check Bend lemma files for holes/axioms, and statically audit Tier 1 Python files against I/O, dynamic execution, or TCB monkey-patching.
3. CI runs the strict Bend soundness & proof suite (`LEMMA_STRICT=1`).
4. Any Tier 1 prover/lemma PR must include at least one regression test in `tests/false_negatives/` asserting `result.ok` and `result.claim`.

When all checks pass, CI labels the PR `tier-1-verified` and pings the maintainer for quick review and merge.

### Tier 2 — Trusted Computing Base (maintainer review required)

Everything else is **Tier 2**, including:
- `lemma/prove.py`, `lemma/loop_claim.py`, `lemma/verify.py` (claim generation, axioms, admission gate)
- `lemma/kernels.py`, `lemma/cuda.py`, `lemma/clang.py`, `lemma/ipoly.py` (CUDA lifter and bounds checking)
- `lemma/bend/Kernel.bend`, `lemma/bend/Prelude.bend`, `lemma/bend/Loop.bend` (trusted semantics)
- `lemma/core.py`, `lemma/gpu.py`, `lemma/compiler.py`, `lemma/grad.py`
- `scripts/check_tier1_pr.py` and `.github/`

Bugs in Tier 2 can introduce **false positives** (soundness bugs), so Tier 2 PRs always require manual maintainer review.

---

## How to submit a false-negative fix

1. Reproduce the false negative as a minimal `(spec, candidate)` test in `tests/false_negatives/test_<name>.py` (see `tests/false_negatives/test_example_false_negative.py`).
2. Improve proof search in one of the Tier 1 Python modules and/or add proved lemmas to `lemma/bend/Lemmas.bend` or `lemma/bend/LoopLemmas.bend`.
3. Verify locally:
   ```bash
   python scripts/check_tier1_pr.py --base origin/main
   LEMMA_STRICT=1 PYTHONPATH=. pytest tests/false_negatives tests/test_tier1_pr_checker.py tests/test_kernel_claim.py tests/test_loop_claim.py tests/test_autoprove.py tests/test_normal.py tests/test_prove.py tests/test_fold_soundness.py tests/test_specialization_soundness.py -q
   ```
4. Open a PR against `main`.

## Reporting a false negative without a fix

If you hit a false negative (e.g., a fast, numerically matching CUDA kernel that Lemma rejects) and don't have a prover fix yet, open an issue with the generated `.lemma/<fn>-<hash>/spec.lm`, `rejected-N.cu`, and `report.txt`. That gives contributors and coding agents a concrete target for a Tier 1 PR.
