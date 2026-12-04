# Handling Verifier False Negatives

When Lemma rejects a candidate kernel, there are two possibilities:

1. **The kernel is actually wrong** (not equivalent to `spec.lm` over real arithmetic), or
2. **It is a verifier false negative** — the kernel is mathematically equivalent to `spec.lm`, but Lemma's automatic prover doesn't yet know how to prove that rewrite.

## Your two options

### Option 1 — Rewrite the kernel
If you just want to move forward quickly, rewrite the CUDA kernel into a structure the current prover already follows (e.g., matching `spec.lm`'s reduction order, avoiding unsupported index arithmetic, or naming intermediate buffers after `spec.lm` tensors so the proof splits cleanly).

### Option 2 — Improve the Tier 1 prover locally (`.lemma/prover/`)
If you'd rather keep your optimized kernel and teach Lemma how to prove it:

1. **Initialize and opt into the local Tier 1 overlay:**
   - Inside a Pi workspace session (`LEMMA_PI_WORKSPACE=1`): call the `propose_proof()` tool (activates the overlay for that session).
   - From Python:
     ```python
     import lemma as lm
     lm.propose_proof()  # activates .lemma/prover/ for this process
     ```
   - From the command line (then opt in explicitly with `LEMMA_PROVER_DIR`):
     ```bash
     python -m lemma.prover_overlay
     LEMMA_PROVER_DIR=.lemma/prover python your_script.py
     ```
   This creates `.lemma/prover/` containing only the 9 Tier 1 files:
   - Proof search & certificate generation: `algebra.py`, `autoprove.py`, `glue.py`, `loop_glue.py`, `normal.py`, `recur.py`, `sumproof.py`
   - Proved Bend lemma libraries: `bend/Lemmas.bend`, `bend/LoopLemmas.bend`

   **Explicit opt-in:** Lemma never activates a `.lemma/prover/` directory silently from the working directory. Outside a process that called `propose_proof()`, you must explicitly set `LEMMA_PROVER_DIR`.

   **Trust boundary:** Only those 9 Tier 1 files are loaded from the overlay (Tier 2 files like `prove.py`, `Kernel.bend`, `Prelude.bend`, `Loop.bend`, `kernels.py`, and `verify.py` are never loaded from it). However, because the overlaid Python modules execute in the same process as `prove.py`, they could patch trusted code in memory. **Local results produced with `.lemma/prover/` edits are therefore only as trustworthy as those edits** — Bend's local check does not independently guarantee soundness while local Python overlay edits are active. Results that go through a **Tier 1 PR** are fine, because CI audits the diff with `scripts/check_tier1_pr.py` from unmodified `main` and runs against the stock trusted code.

2. **Edit `.lemma/prover/` and re-check:**
   While the overlay is active, Lemma hot-reloads edits to `.lemma/prover/` on the next `check_kernel()` or `prove.check()`. You can make a quick targeted fix for your current session, or — if you want — structure it generally so it handles a whole class of algorithms. That choice is completely up to you.

3. **Alternative — one-off manual `PROOF.bend`:**
   For a single cached specialization, you can also fill in `.lemma/<fn>-<hash>/PROOF.skeleton.bend` and save it as `.lemma/<fn>-<hash>/PROOF.bend`. Lemma replays it offline through Bend against the regenerated `CLAIM.bend` without loading any custom Python modules.

4. **Optional — contribute it upstream as a Tier 1 PR:**
   If your proof passes and you think the solution is elegant and general, inspect your patch with:
   ```bash
   python -m lemma.prover_overlay --diff
   ```
   and open a Tier 1 PR against [Fortuna-laboratories/lemma](https://github.com/Fortuna-laboratories/lemma) (see [CONTRIBUTING.md](../CONTRIBUTING.md)). Tier 1 PRs are statically audited and checked by Bend (`LEMMA_STRICT=1`) against the stock trusted code in CI, then fast-tracked for review.

5. **Resetting:**
   Unset `LEMMA_PROVER_DIR` (and optionally delete `.lemma/prover/` or call `lemma.prover_overlay.reset_prover(delete=True)`) to return to stock Lemma.
