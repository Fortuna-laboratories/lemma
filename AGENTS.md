# Agent Instructions for Lemma

## In-Session Prover Edits (`.lemma/prover/`)

If you hit a **false negative** while using Lemma (valid, equivalent code that the verifier currently rejects), you do **not** need to edit `.venv` or touch the TCB:

1. Call `lemma.propose_proof()` (or run `python -m lemma.prover_overlay`).
2. This creates `.lemma/prover/` containing **only** the 8 untrusted Tier 1 files (`{autoprove,normal,algebra,sumproof,glue,loop_glue}.py` and `bend/{Lemmas,LoopLemmas}.bend`).
3. From then on, Lemma automatically loads and hot-reloads those Tier 1 files from `.lemma/prover/` while keeping every Tier 2 (TCB) file (`prove.py`, `Kernel.bend`, `Prelude.bend`, `Loop.bend`, `kernels.py`, `verify.py`) locked to the installed package.
4. Edit the files in `.lemma/prover/` and re-run — Bend checks every emitted proof against the untouched claim.
5. Run `python -m lemma.prover_overlay --diff` to inspect your patch if you want to upstream it as a Tier 1 PR.

## Contributing Verifier False-Negative Fixes (Tier 1 PRs)

If you encounter a **false negative** in the Lemma verifier — a valid, mathematically equivalent CUDA kernel or IR rewrite that Lemma currently rejects — **please create a pull request to improve the verifier**.

PRs that only touch **Tier 1** (the untrusted proof-search layer) are mechanically checked by Bend (`bend --check-only` under `LEMMA_STRICT=1`), labeled `tier-1-verified`, and fast-tracked for maintainer review without needing a TCB security audit.

### Tier 1 files (fast-track eligible)
- Proof search & certificate generation:
  - `lemma/autoprove.py`
  - `lemma/normal.py`
  - `lemma/algebra.py`
  - `lemma/sumproof.py`
  - `lemma/glue.py`
  - `lemma/loop_glue.py`
- Proved Bend lemma libraries (must pass `bend --check-only`, no holes `?` or axioms):
  - `lemma/bend/Lemmas.bend`
  - `lemma/bend/LoopLemmas.bend`
- Regression tests:
  - `tests/false_negatives/*.py`

### Do NOT touch Tier 2 (TCB) in a Tier 1 PR
Keep `lemma/prove.py`, `lemma/kernels.py`, `lemma/cuda.py`, `lemma/ipoly.py`, `lemma/verify.py`, `lemma/bend/Kernel.bend`, `lemma/bend/Prelude.bend`, `lemma/bend/Loop.bend`, `scripts/check_tier1_pr.py`, and `.github/` untouched if you want fast-track review. Changes to those files require manual TCB review.

### Before opening a Tier 1 PR
1. Add a minimal `(spec, candidate)` regression test under `tests/false_negatives/` that asserts both `result.ok` and `result.claim`.
2. Run the local Tier 1 audit and strict proof gate:
   ```bash
   python scripts/check_tier1_pr.py --base origin/main
   LEMMA_STRICT=1 PYTHONPATH=. pytest tests/false_negatives tests/test_tier1_pr_checker.py tests/test_kernel_claim.py tests/test_loop_claim.py tests/test_autoprove.py tests/test_normal.py tests/test_prove.py tests/test_fold_soundness.py tests/test_specialization_soundness.py -q
   ```
3. Open a PR against `main`. See `CONTRIBUTING.md` for full details.
