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
   - From the command line, for any coding agent (see `lemma guide`):
     ```bash
     lemma prover init                                          # creates .lemma/prover/
     lemma verify script.py kernel.cu --prover .lemma/prover    # this check only
     LEMMA_PROVER_DIR=.lemma/prover python script.py            # a whole run
     ```
   This creates `.lemma/prover/` containing only the 9 untrusted Tier 1 files of the flat and row-loop provers (the loop-lowering derivations, `lower_glue.py` and `lower_fusion.py`, are Tier 1 too but are not part of the overlay):
   - Proof search & certificate generation: `algebra.py`, `autoprove.py`, `glue.py`, `loop_glue.py`, `normal.py`, `recur.py`, `sumproof.py`
   - Proved Bend lemma libraries: `bend/Lemmas.bend`, `bend/LoopLemmas.bend`

   **Explicit opt-in:** Lemma never activates a `.lemma/prover/` directory silently from the working directory. Outside a process that called `propose_proof()`, you must explicitly set `LEMMA_PROVER_DIR`.

   **Process-isolated soundness boundary:** The parent process never imports or executes `.lemma/prover/*.py`. When an overlay is active, Lemma runs those 7 Tier 1 Python modules in a disposable child subprocess that returns only plain text (`LAWS.bend`, `PROOF.bend`, `GLUE.bend`) over JSON. The trusted parent builds `CLAIM.bend` itself from the untouched `(spec, cand)`, screens every returned Bend file and overlaid lemma library, supplies stock `Prelude.bend` / `Kernel.bend` / `Loop.bend`, and invokes Bend itself. An edit in `.lemma/prover/` cannot patch `prove.py` in memory or introduce a false positive. (As with any local Python code you run, only enable `LEMMA_PROVER_DIR` for overlays you trust to execute on your machine; in CI, `scripts/check_tier1_pr.py` from `main` also runs a static AST audit blocking I/O and unsafe imports.)

2. **Edit `.lemma/prover/` and re-check:**
   Every check spawns a fresh worker subprocess, so edits to `.lemma/prover/` take effect immediately on the next `check_kernel()` or `prove.check()`. You can make a quick targeted fix for your current session, or — if you want — structure it generally so it handles a whole class of algorithms. That choice is completely up to you.

3. **Alternative — one-off manual `PROOF.bend`:**
   For a single cached specialization, you can also fill in `.lemma/<fn>-<hash>/PROOF.skeleton.bend` and save it as `.lemma/<fn>-<hash>/PROOF.bend`. Lemma replays it offline through Bend against the regenerated `CLAIM.bend` without running any overlay Python.

4. **Optional — contribute it upstream as a Tier 1 PR:**
   If your proof passes and you think the solution is elegant and general, inspect your patch with:
   ```bash
   lemma prover diff
   ```
   and open a Tier 1 PR against [Fortuna-laboratories/lemma](https://github.com/Fortuna-laboratories/lemma) (see [CONTRIBUTING.md](../CONTRIBUTING.md)). Tier 1 PRs are statically audited and checked by Bend (`LEMMA_STRICT=1`) against the stock trusted code in CI, then fast-tracked for review.

5. **Resetting:**
   Unset `LEMMA_PROVER_DIR` (and optionally delete `.lemma/prover/` or call `lemma.prover_overlay.reset_prover(delete=True)`) to return to stock Lemma.

## Known false negatives

- **A sum over a small axis written out term by term.** A JAX function that loops over
  attention heads in Python and adds each head's output projection is not proved equal to one
  that contracts over a head axis (`per_head_loop` in
  [examples/jax_attention.py](../examples/jax_attention.py)). The prover would have to unroll
  `sum[h:4](...)` into four terms and substitute each literal head into the index arithmetic.
  Its rule for short sums written out by hand (`float4`) does not get through this pair, even
  when every offset is a small literal.
- **The direction of a proof.** Between two programs that are both read from JAX
  (`lemma equiv`), a proof found with one as the reference may not be found the other way
  round: the proof search is not symmetric.
