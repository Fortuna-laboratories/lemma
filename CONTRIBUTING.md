# Contributing to Lemma

Lemma's quality is mainly bottlenecked by **false negatives** in the verifier: valid, equivalent CUDA kernels or IR rewrites that the prover cannot yet prove.

Because Lemma separates **untrusted proof search** from the **Trusted Computing Base (TCB)**, fixes to the untrusted prover layer are verified mechanically by Bend in CI and fast-tracked for maintainer review.

---

## Two-tier PR system

### Tier 1 — Untrusted prover, Bend lemmas, and false-negative tests (fast-track)

A PR is classified as **Tier 1** if it touches **only** these paths:

- Proof search & certificate generation:
  - `lemma/algebra.py`
  - `lemma/autoprove.py`
  - `lemma/glue.py`
  - `lemma/loop_glue.py`
  - `lemma/lower_fusion.py`, `lemma/lower_glue.py` (loop-lowering derivations, checked against `lower_claim.claim`)
  - `lemma/normal.py`
  - `lemma/recur.py`
  - `lemma/sumproof.py`
- Proved Bend lemma libraries (checked with `bend --check-only`, no axioms or holes):
  - `lemma/bend/Lemmas.bend`
  - `lemma/bend/LoopLemmas.bend`
  - `lemma/bend/LowerLemmas.bend`
- False-negative regression tests and CUDA fixtures:
  - `tests/false_negatives/**/*.py`
  - `tests/false_negatives/**/*.cu`

**Why Tier 1 PRs are fast-tracked:**
1. The claim (`prove.claim` / `loop_claim.claim` / `lower_claim.claim`) and Bend's checker (`bend --check-only`) live in Tier 2 and cannot be modified by a Tier 1 PR.
2. CI runs `scripts/check_tier1_pr.py` from the unmodified `main` branch to verify the file allowlist, check Bend lemma files for holes/axioms, and statically audit Tier 1 Python files against unsafe I/O, dynamic execution, or TCB monkey-patching.
3. CI runs the strict Bend soundness & prover suite (`LEMMA_STRICT=1`), followed by `tests/false_negatives` in an isolated process.
4. Any Tier 1 prover/lemma PR must include at least one regression test (`.py`) in `tests/false_negatives/` asserting `result.ok` and `result.claim`.

When all checks pass, CI labels the PR `tier-1-verified` and pings the maintainer for quick review and merge.

### Tier 2 — Trusted Computing Base (maintainer review required)

Everything else is **Tier 2**, including:
- `lemma/prove.py`, `lemma/loop_claim.py`, `lemma/verify.py`, `lemma/prover_overlay.py` (claim generation, axioms, admission gate)
- `lemma/kernels.py`, `lemma/cuda.py`, `lemma/clang.py`, `lemma/libclang_tree.py`, `lemma/ipoly.py` (CUDA lifter and bounds checking)
- `lemma/stablehlo.py`, `lemma/xla.py` (StableHLO reader for JAX candidates, and their admission)
- `lemma/bend/Kernel.bend`, `lemma/bend/Prelude.bend`, `lemma/bend/Loop.bend` (trusted semantics)
- `lemma/core.py`, `lemma/gpu.py`, `lemma/compiler.py`, `lemma/grad.py`, `lemma/llm.py`, `lemma/agent_workspace.py`, `lemma/kernel_tools.ts`
- `scripts/check_tier1_pr.py` and `.github/`

Bugs in Tier 2 can introduce **false positives** (soundness bugs), so Tier 2 PRs always require manual maintainer review. See [docs/verification-boundaries.md](docs/verification-boundaries.md) for the full list of what is proved vs. trusted.

---

## Measuring verifier speed

The benchmark exercises the public compiler with its default loop handling. It
measures saved architecture candidates, transformer prefill and cached decode,
and XLA candidates including a scan and an incorrect MLP. The prefill case
includes 16 tokens and checks that compilation preserved the loop. Record the
same workload on both revisions:

```bash
bash scripts/benchmark_verifier.sh --verify-times=base.json
bash scripts/benchmark_verifier.sh --verify-times=new.json
python scripts/verify_times.py base.json new.json
```

Each test records its wall time, the time spent in Bend, and the number of Bend
checks. Run both measurements on the same idle machine, one test process at a
time. The comparison shows totals for tests that passed in both runs and lists
individual timing changes above 1.3x and 0.5 s in either direction, along with
any change in Bend check count.

On PRs that touch the verifier, *Verifier speed* runs the architecture tests on
the base, the PR, and the base again on one runner. A PR comment compares the
warmed base with the PR and links to the run for warm-up timings and raw data.
CI uses display thresholds of 1.5x and 2 s. Performance changes are informational.

## How to submit a false-negative fix

1. Reproduce the false negative as a minimal `(spec, candidate)` or lifted-CUDA test in `tests/false_negatives/test_<name>.py` (or un-`xfail` an existing case in `tests/false_negatives/`, such as `test_astra_cumsum.py`, `test_carried_prefix.py`, or `test_sums_and_maxima.py`).
2. Improve proof search in one of the Tier 1 Python modules and/or add proved lemmas to `lemma/bend/Lemmas.bend` or `lemma/bend/LoopLemmas.bend`.
   - If you fixed it locally via `.lemma/prover/` (`lemma.propose_proof()`), run `lemma prover diff` to export the patch.
3. Verify locally:
   ```bash
   python scripts/check_tier1_pr.py --base origin/main
   LEMMA_STRICT=1 PYTHONPATH=. pytest \
     tests/test_tier1_pr_checker.py tests/test_prover_overlay.py \
     tests/test_kernel_claim.py tests/test_loop_claim.py \
     tests/test_autoprove.py tests/test_normal.py tests/test_prove.py \
     tests/test_fold_soundness.py tests/test_recurrence.py \
     tests/test_kernel_recurrence.py tests/test_tiled_prefix.py \
     tests/test_varying_sums.py tests/test_carried_loop.py \
     tests/test_lower_validation.py -q
   LEMMA_STRICT=1 PYTHONPATH=. pytest tests/false_negatives -q
   ```
4. Open a PR against `main` on [Fortuna-laboratories/lemma](https://github.com/Fortuna-laboratories/lemma).

## Reporting a false negative without a fix

If you hit a false negative (a fast, numerically matching CUDA kernel that Lemma rejects) and don't have a prover fix yet, open an issue with the generated `.lemma/<fn>-<hash>/spec.lm`, `rejected-1.cu` (or the candidate `.cu`), and `report.txt`. That gives contributors and coding agents a concrete target for a Tier 1 PR.
