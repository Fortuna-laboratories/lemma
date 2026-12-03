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

The IR contains one fold. Its body reads a row, updates the state, and appends the output. A `while` loop keeps its guard, which can read a scalar tensor with `.item()`. Calls refer to function definitions by number, so a recursive function keeps its base case and recursive call. For branching recursion the interpreter saves pending work on an explicit stack, and it reuses the frame for tail calls. A function compiled with its loops kept runs on the CPU interpreter. Nothing of it reaches a GPU: Lemma writes no CUDA, and the LLM's CUDA is read only against a flat trace so far.

The backend keeps each loop in the executable graph and writes the structured specification to `control.lm`. When the verifier compares a loop with a transformed graph, Bend can check that they take equivalent steps along every finite path. A single certificate then covers every iteration count and every input value. A change to a guard, a live value or a return edge can invalidate it.

Two independently compiled specifications can also be compared with `from lemma import prove` and `prove.check(a.spec, b.spec)`. The checker pairs the entry arguments by position. For example, the verifier proves that repeated addition in a `while` loop returns the same tensor as a tail-recursive function that passes the accumulator and remaining count as arguments. It tracks which values each step reads and carries into the next step. Algorithms that need a new algebraic invariant still need a proof of that invariant. [Executable examples and negative tests](../tests/test_control.py)

Structural capture supports source-defined pure functions and module methods, local assignments and lists, nested loops, single-clause comprehensions, conditionals, `break` and `continue`. Code with external mutation or other unsupported Python constructs goes through the [flat tracer](flat-compilation.md). Use `loops=False` to request that trace explicitly.

## The transformer replay

The one-layer transformer takes `x[batch, sequence, channel]`. Its Python spec recomputes the layer on every growing prefix (see the README for the code).

The compiler keeps the loop over `end`, the loop over query positions inside the layer, and the reductions over visible keys and values. The layer's weights remain tensor inputs to its projections. Replay runs the same graph at 3 and 8 tokens. A verifier test groups two iterations in the backend graph and checks one Bend certificate across both lengths. [Layer, replay and cached implementation](../examples/transformer.py)

### What runs

`replay` compiled as written keeps its loops and runs on the CPU interpreter, with the status `reference`. Lemma generates no CUDA for it, and the LLM is not asked to rewrite the loop in Python: the only thing an LLM writes for Lemma is CUDA, and only its CUDA is checked against a specification. With `LEMMA_DEVICE=gpu` the call raises `lemma.verify.Rejected` instead of moving to the CPU quietly.

With `loops=False` the function is unrolled at the called shape into tensor equations, the LLM writes CUDA for them, and the flat gate checks that CUDA ([flat-compilation.md](flat-compilation.md)). Each sequence length is then its own specification.

### Comparing two loops, for every length

The provers that compare two loop programs are a library, reached through `prove.check(spec, candidate, invariant=...)`. They take a second loop, an alignment between the two loops and an invariant for each list the second one carries. Nothing asks an LLM for these, and `lm.compile` installs nothing they accept. [A cached replay and its invariant, kept as a test input](../examples/proposals/transformer_replay_loop.json)

Lemma symbolically evaluates each loop with the stated histories. It checks the initially empty lists, the row each loop appends at an arbitrary step, and the final output under the invariant. Bend checks the resulting equalities and an induction over the length of the accumulated histories.

The Python translation from the IR to these obligations, including the rowwise tensor and sequence identities, is trusted. The supported domain is pure, shape-compatible real tensors with a single sequence input shaped `[batch, length, channels]` and append-only list state. The proof concerns values on defined executions. Kernel generation and floating-point rounding are separate concerns. Tests exercise both a corrupted cache on an all-zero input and a different rowwise algorithm. [Integration tests](../tests/test_relational.py) · [Induction theorem](../lemma/bend/Relational.bend)
