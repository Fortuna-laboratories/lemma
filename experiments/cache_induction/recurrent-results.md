# Induction on recurrent state

Tested PR #36 at `81bcc985`. The shipping loop verifier checked the gated linear scan, a dense ReLU RNN, and the Gated DeltaNet matrix update at 4 and 65,536 tokens. Each checked program had the same number of tensor IR definitions at both lengths. For Gated DeltaNet, returning the history of the 3 × 2 state matrices and returning the history of the query readouts were checked separately. These tests cover the recurrent operator with supplied inputs and gates. [Gated DeltaNet paper](https://jankautz.com/publications/GatedDeltaNet_ICLR25.pdf)

| Gated DeltaNet comparison | Result |
|---|---|
| Reference update and its generated loop equations | Checked at 4 and 65,536 tokens |
| Algebraically reordered update, on an arbitrary incoming state and one token | Strict proof of both output and next state |
| Reference loop compared to equations from the reordered loop | No derivation at either length |
| Correct one-token output and stale returned state | Strict proof refused. Nonzero data exposed the stale state |
| Readout using the previous state | Whole-loop verifier refused at both lengths |

The append-only prototype declined the geometric convolution, gated scan, dense RNN, and Gated DeltaNet examples at capture length 4. In the geometric example its reference reader requires one outer loop. In the others it declined while reading shapes or indices. Its candidate reader also requires each piece of persistent state to be a list that appends one row per iteration. The production loop checks above use a separate verifier.

The RNN and Gated DeltaNet prefix-replay and streaming functions returned all outputs and the final carried state. They agreed numerically at lengths 0, 1, 4 and 8. An independent NumPy implementation composed the Gated DeltaNet affine maps at chunk widths 1, 3 and 8 with a nonzero initial state. The streaming outputs and continuation matched. The comparison with chunked evaluation is numerical.

On the same revision, 14 existing causal-convolution cases passed, including dense geometric convolution, rejection of a stale continuation and the three-tap filter invariant. Ten existing tests for the gated and leaky integrate-and-fire loops also passed. The historical convolution cases include shape-specific correctness tests. The 65,536-token checks use structured loops and run at the proof stage on CPU.

Run from the repository root with Bend and the project's Python environment available.

```bash
PYTHONPATH=. python experiments/cache_induction/check_recurrences.py
PYTHONPATH=. python experiments/cache_induction/state_lowering_probe.py
```
