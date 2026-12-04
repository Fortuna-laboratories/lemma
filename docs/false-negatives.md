# Handling Verifier False Negatives

When Lemma rejects a candidate kernel, there are two possibilities:

1. **The kernel is actually wrong** (not equivalent to `spec.lm` over real arithmetic), or
2. **It is a verifier false negative** — the kernel is mathematically equivalent to `spec.lm`, but Lemma's automatic prover doesn't yet know how to prove that rewrite.

## Your two options

### Option 1 — Rewrite the kernel
If you just want to move forward quickly, rewrite the CUDA kernel into a structure the current prover already follows (e.g., matching `spec.lm`'s reduction order, avoiding unsupported index arithmetic, or naming intermediate buffers after `spec.lm` tensors so the proof splits cleanly).

### Option 2 — Improve the Tier 1 prover locally (`.lemma/prover/`)
If you'd rather keep your optimized kernel and teach Lemma how to prove it:

1. **Initialize the local Tier 1 overlay:**
   - Inside a Pi workspace session (`LEMMA_PI_WORKSPACE=1`): call the `propose_proof()` tool.
   - From Python:
     ```python
     import lemma as lm
     lm.propose_proof()
     ```
   - From the command line:
     ```bash
     python -m lemma.prover_overlay
     ```
   This creates `.lemma/prover/` containing **only** the 9 untrusted Tier 1 files:
   - Proof search & certificate generation: `algebra.py`, `autoprove.py`, `glue.py`, `loop_glue.py`, `normal.py`, `recur.py`, `sumproof.py`
   - Proved Bend lemma libraries: `bend/Lemmas.bend`, `bend/LoopLemmas.bend`

   Everything in Tier 2 (the Trusted Computing Base: `prove.py`, `Kernel.bend`, `Prelude.bend`, `Loop.bend`, `kernels.py`, `verify.py`) stays locked to the installed `lemma` package, and Bend checks every emitted proof against the untouched claim.

2. **Edit `.lemma/prover/` and re-check:**
   Lemma automatically loads and hot-reloads the Tier 1 files from `.lemma/prover/` on the next `check_kernel()` or `prove.check()`. You can make a quick targeted fix for your current session, or — if you want — structure it generally so it handles a whole class of algorithms. That choice is completely up to you.

3. **Alternative — one-off manual `PROOF.bend`:**
   For a single cached specialization, you can also fill in `.lemma/<fn>-<hash>/PROOF.skeleton.bend` and save it as `.lemma/<fn>-<hash>/PROOF.bend`. Lemma replays it offline through Bend against the regenerated `CLAIM.bend`.

4. **Optional — contribute it upstream as a Tier 1 PR:**
   If your proof passes and you think the solution is elegant and general, inspect your patch with:
   ```bash
   python -m lemma.prover_overlay --diff
   ```
   and open a Tier 1 PR against [Fortuna-laboratories/lemma](https://github.com/Fortuna-laboratories/lemma) (see [CONTRIBUTING.md](../CONTRIBUTING.md)). Tier 1 PRs are mechanically checked by Bend (`LEMMA_STRICT=1`) and fast-tracked for review.

5. **Resetting:**
   Delete `.lemma/prover/` (or call `lemma.prover_overlay.reset_prover(delete=True)`) at any time to return to stock Lemma.
