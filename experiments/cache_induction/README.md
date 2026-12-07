# Recognizing a transformer cache by induction

The experiment compares the verifier on `main` at `69833a9` with a prototype that reuses the original compiler’s symbolic loop evaluator. The main test is the actual `examples.transformer.parallel` and `cached` pair. Both return all layer outputs, keys, and values. All compiler calls use `loops=True`.

## What the proof checks

After processing `t` tokens, the streaming program should hold the first `t` outputs, keys, and values of the reference. The prototype proposes that correspondence from the order the programs return their histories. For the historical replay proposal, only the outputs are public. The prototype infers the private key and value histories from the rows the candidate actually appends.

The checker translates the reference and the candidate’s one-token update separately. The candidate can read arbitrary old cache contents. A generated Bend claim asks whether running that update for the whole input produces every reference history in the order returned. The proposed correspondence appears only in the proof. Bend checks that the histories start empty and that one more token preserves the correspondence. The final theorem quantifies over sequence length.

This is a proof about symbolic tensor rows. The Python translation gives the row operations their meaning, including the correspondence between a batched projection and a row projection. The production compiler also requires a checked connection from the source to the executable candidate. Its existing lowering claim represents one returned tensor history. The full layer returns three histories with two different row widths. Using the proof in production requires a checked translation for all three and an executable candidate bound to that claim. [Production lowering claim](../../lemma/lower_claim.py) · [Checked row model](results/exact/CLAIM.bend) · [Induction proof](results/exact/Proof.bend)

## Results

Times are median verifier wall times in seconds. All three methods received the same pair of captured programs. The stock verifier ran in strict mode with and without a supplied loop invariant. The prototype inferred its invariant in every case.

| Program pair | Stock strict | Stock strict with hints | Prototype |
|---|---|---|---|
| Full transformer, 16-token capture | Declined | Declined | Proved in 0.84 s |
| Same transformer with renamed streaming locals | Declined | Declined | Proved in 0.84 s |
| Original output-only replay proposal | Declined | Declined in 1.43 s | Proved in 1.22 s |
| Original proposal modified to return both caches too | Declined | Declined | Proved in 0.85 s |
| Simple row-copy loop | Declined | Proved in 0.080 s | Proved in 0.81 s |
| Stale keys, stale values, swapped returned caches, wrong output | Declined all four | Declined all four | Bend rejected all four proofs |

On the full transformer, the stock verifier declined before starting Bend. The public compiler separately declined to lower the sequence concatenation in `parallel` and the loop body in `cached`. A repeat on PR #36’s head (`7c97f3f`) gave the same outcome for stock strict and a median of 0.83 s for the prototype. The timings measure CPU verification. [Main samples](results/main.json) · [PR #36 samples](results/pr36.json)

The captured programs also ran on random inputs at lengths 0, 1, 3, 8, and 16 with batch sizes 1 and 2. Each correct rewrite matched the reference at every point. Every broken rewrite matched on all-zero inputs and disagreed on random inputs. For a separate control, swapping the guessed keys and values left the claim byte-identical and Bend rejected the proof. Changing the actual returned cache order changed the claim and defeated the original proof. Changing the length, batch and weights together produced byte-identical claim and proof files. [Certificate controls](results/certificate-controls.json)

## What the old compiler actually ran

At `77fc3e0`, immediately before the structured proposal route was removed, the public compiler installed the original output-only replay proposal with strict mode off. Strict mode declined that translated proof. With the proposal expanded to return the caches, the old compiler ran the reference implementation. The current compiler also ran the replay reference when supplied with the old JSON proposal. Its separate production route already proves the shipped CUDA implementations for output-only replay and single-token decode. Both existing CPU tests passed. [Public compiler runs](results/compilers.json) · [Original implementation](https://github.com/Fortuna-laboratories/lemma/commit/8c2ebf0c268ac7d60c4c9115f754776121e67b66) · [Production replay and decode tests](../../tests/test_shipped_candidate.py)

## Reproduce

Use the repository Python environment with NumPy and Bend on the path. Measurements used an AMD Ryzen 9 9900X, Python 3.14.4, NumPy 2.5.5 and Bend 2.0.40. Each method had one warmup and five timed samples. The harness rotated method order and cleared the in-process verifier and term caches before every trial. Capture, numerical checks, and saving certificates happened outside the timed section.

```bash
PYTHONPATH=. PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 \
  python experiments/cache_induction/compare.py --output /tmp/cache-induction-results --trials 5
bend /tmp/cache-induction-results/exact_parallel_cached/Proof.bend --verdict
```

For the historical public compiler comparison, run the following from the experiment checkout. Set `HISTORICAL` to a checkout of `77fc3e0a8c63ab939f9b4277078d3da75e67defb`. Each invocation starts a fresh process, seeds that compiler’s cache with the historical proposal, and disables the live proposer.

```bash
for tree in "$HISTORICAL" "$PWD"; do
  for fn in replay parallel; do
    for strict in 0 1; do
      PYTHONPATH="$tree" OPENBLAS_NUM_THREADS=1 \
        python experiments/cache_induction/replay_compiler.py --fn "$fn" --strict "$strict"
    done
  done
done
```
