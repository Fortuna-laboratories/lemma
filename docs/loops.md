# Loops, recursion and the transformer replay

## Keeping loops and recursion in the IR

```python
import lemma as lm

@lm.compile(model="openai/gpt-5.4", effort="high")
def filter_rows(x, state):
    rows = []
    for row in x:
        state = 0.5 * state + row
        rows.append(state)
    return tuple(rows)

rows = filter_rows(lm.ones(8, 3), lm.zeros(3))
print(filter_rows.spec.text())
```

The IR contains one fold. Its body reads a row, updates the state, and appends the output. A `while` loop keeps its guard, which can read a scalar tensor with `.item()`. Calls refer to function definitions by number, so a recursive function keeps its base case and recursive call. For branching recursion the interpreter saves pending work on an explicit stack, and it reuses the frame for tail calls. On a GPU the host runs the control flow and CuPy evaluates the tensor equations.

The backend keeps each loop in the executable graph and writes the structured specification to `control.lm`. When the verifier compares a loop with a transformed graph, Bend can check that they take equivalent steps along every finite path. A single certificate then covers every iteration count and every input value. A change to a guard, a live value or a return edge can invalidate it.

Two independently compiled specifications can also be compared with `from lemma import prove` and `prove.check(a.spec, b.spec)`. The checker pairs the entry arguments by position. For example, the verifier proves that repeated addition in a `while` loop returns the same tensor as a tail-recursive function that passes the accumulator and remaining count as arguments. It tracks which values each step reads and carries into the next step. Algorithms that need a new algebraic invariant still need a proof of that invariant. [Executable examples and negative tests](../tests/test_control.py)

Structural capture supports source-defined pure functions and module methods, local assignments and lists, nested loops, single-clause comprehensions, conditionals, `break` and `continue`. Code with external mutation or other unsupported Python constructs goes through the [flat tracer](flat-compilation.md). Use `loops=False` to request that trace explicitly.

## Compiling a transformer inference loop

The one-layer transformer takes `x[batch, sequence, channel]`. Its Python spec recomputes the layer on every growing prefix (see the README for the code and benchmark).

The compiler keeps the loop over `end`, the loop over query positions inside the layer, and the reductions over visible keys and values. The layer's weights remain tensor inputs to its projections. Replay runs the same graph at 3 and 8 tokens. A verifier test groups two iterations in the backend graph and checks one Bend certificate across both lengths. [Layer, replay and cached implementation](../examples/transformer.py)

### The loop proposal

With a fresh cache, the structured optimizer can ask the LLM, through pi, for a replacement loop, an alignment between the two loops, and an invariant for each carried list. It sends the structured IR and proposal instructions. The checker parses each proposed rewrite as restricted syntax that can call existing IR helpers. Pi can revise, check and submit throughout the session. Lemma uses its last explicit submission when the session finishes. A session without a submission raises `lemma.verify.Rejected`. Set `LEMMA_LLM=0` to run offline; a saved `candidate.loop.json` can still be checked in that mode.

In one live proposal, the model computed Q, K and V for each new token and appended K and V to their lists. It proposed that every cached key and value equals the corresponding projection of its input row. At eight tokens this reduces the projected rows per sequence from 36 to 8 for each of K and V. [Actual optimizer reply](../examples/proposals/transformer_replay_loop.json)

### Proving it

Lemma symbolically evaluates each loop with the proposed histories. It checks the initially empty lists, the row each loop appends at an arbitrary step, and the final output under the invariant. Bend checks the resulting equalities and an induction over the length of the accumulated histories.

The Python translation from the IR to these obligations, including the rowwise tensor and sequence identities, is trusted. The supported domain is pure, shape-compatible real tensors with a single sequence input shaped `[batch, length, channels]` and append-only list state. The proof concerns values on defined executions. Kernel generation and floating-point rounding are separate concerns. Tests exercise both a corrupted cache on an all-zero input and a different rowwise algorithm. [Integration tests](../tests/test_relational.py) · [Induction theorem](../lemma/bend/Relational.bend)

### GPU specialization

For a small GPU specialization, Lemma traces the **verified cached loop** at the concrete shape into tensor equations. A second optimizer request can send the dependency table and element counts and ask for a CUDA schedule. The model chooses the thread count and the stages between barriers. Lemma emits the element functions, packs their intermediate values into shared memory, and checks the expanded CUDA source before passing that exact source to NVRTC.

The checker recovers each scalar equation, bounds every access, checks that each output has exactly one owner, and verifies that scratch reuse and dependencies respect the barriers. Bend checks the dependency-order certificate. The CUDA compiler, driver, hardware and Python verifier are trusted. Each specialization records its `kernel.cu`, `spec.lm` and `Schedule.bend`. [Actual model schedule](../examples/proposals/transformer_replay_8.schedule) · [CUDA source checker](../lemma/native_match.py)

At `[2, 8, 16]` with head width 8 and MLP width 32, the model scheduled all 528 equations in a **single launch** with 32 threads and 50 barrier phases.
