# Cache and recurrent-state induction: prototypes

Two prototype checkers for proofs by induction over the token count. Neither one is
part of Lemma's verifier, and nothing in `lemma/` imports them.

- `induction.py` proves that a transformer layer that appends to a key/value cache
  (`examples.transformer.cached`) returns the same outputs, keys and values as the layer
  that reads the whole sequence (`examples.transformer.parallel`). It writes its own Bend
  claim, from its own translation of the two programs.
- `token_scan.py` with `TokenScan.bend` takes the production gate's proof that two
  one-token steps agree (`prove.check`) and extends it to every sequence length. It
  covers cells whose next step reads more than one state, such as LSTM, Mamba and
  Gated DeltaNet (`examples/recurrent_blocks.py`).

`ChunkedDelta.lean` is a standalone Lean proof that the chunked Gated DeltaNet recurrence
gives the same queries and final state as the token-by-token one.

Before either checker can admit a lowering, the claim it proves has to be derived from the
source and the executable candidate, as `lemma/lower_claim.py` does for one returned history.

The tests run apart from the main suite, with Bend (and Lean 4 for the theorem) on the path:

```bash
PYTHONPATH=. python -m pytest -q experiments/cache_induction
```

The measurements behind this work, and the earlier write-ups, are recorded on pull request
[#41](https://github.com/Fortuna-laboratories/lemma/pull/41).
