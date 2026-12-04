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

The IR contains one fold. Its body reads a row, updates the state, and appends the output. A `while` loop keeps its guard, which can read a scalar tensor with `.item()`. Calls refer to function definitions by number, so a recursive function keeps its base case and recursive call. For branching recursion the interpreter saves pending work on an explicit stack, and it reuses the frame for tail calls. A function compiled with its loops kept, like this one, runs on the CPU interpreter: each row needs the one before it, and that is not read as equations yet. A loop whose iterations do not carry a value into the next is read once for all iterations and gets CUDA from the LLM (see the transformer replay below). Lemma itself writes no CUDA in either case.

The backend keeps each loop in the executable graph and writes the structured specification to `control.lm`. When the verifier compares a loop with a transformed graph, Bend can check that they take equivalent steps along every finite path. A single certificate then covers every iteration count and every input value. A change to a guard, a live value or a return edge can invalidate it.

Two independently compiled specifications can also be compared with `from lemma import prove` and `prove.check(a.spec, b.spec)`. The checker pairs the entry arguments by position. For example, the verifier proves that repeated addition in a `while` loop returns the same tensor as a tail-recursive function that passes the accumulator and remaining count as arguments. It tracks which values each step reads and carries into the next step. Algorithms that need a new algebraic invariant still need a proof of that invariant. [Executable examples and negative tests](../tests/test_control.py)

Structural capture supports source-defined pure functions and module methods, local assignments and lists, nested loops, single-clause comprehensions, conditionals, `break` and `continue`. Code with external mutation or other unsupported Python constructs goes through the [flat tracer](flat-compilation.md). Use `loops=False` to request that trace explicitly.

## The transformer replay

The one-layer transformer takes `x[batch, sequence, channel]`. Its Python spec recomputes the layer on every growing prefix (see the README for the code).

The compiler keeps the loop over `end`, the loop over query positions inside the layer, and the reductions over visible keys and values. The layer's weights remain tensor inputs to its projections. Replay runs the same graph at 3 and 8 tokens. A verifier test groups two iterations in the backend graph and checks one Bend certificate across both lengths. [Layer, replay and cached implementation](../examples/transformer.py)

### What runs

`replay` compiled as written is read once for all iterations of its loops (`lemma/loops.py`). Every tensor computed inside a loop gets that loop's counter as a leading axis, and the attention over a prefix becomes sums and a maximum over the first `t + 1` rows: `sum[v4:v1 + 1](...)`. That is 45 equations at every length, where unrolling gives 616 at 8 tokens. The reading is trusted, so it is naive: nothing is hoisted or shared, and a slice or a position it cannot show to fit at every iteration is refused. On each call that runs the loops, the equations are also evaluated and compared with what the loops returned.

The LLM writes CUDA against those equations, the CUDA reader lifts it (a loop `for (int j = 0; j < t + 1; j++)` is a sum of `t + 1` terms), and Bend derives the claim. For CUDA that projects each token once and lets row `t` attend to the first `t + 1` rows, the claim holds the sizes of the layer and no row count: it is the same text at 3 tokens and at 24. [The CUDA pi wrote](../examples/.lemma/replay-aa13a69a0887/candidate.cu) for `replay(lm.rand(2, 8, 16), layer)` is one launch in which every output row computes its own attention over the rows seen so far. It names its length, so the same text is read and proved again at other lengths: every length from 1 to 16. Below 16 tokens it fills a tile of 16 rows by repeating rows (`row % n`), so past the end of the output it reads other rows than the spec. A claim covers each output only inside its axes, where every such remainder is a no-op, and the proof writer shows that from the bounds of the outputs and of the sums.

With no CUDA for it, `replay` runs as written on the CPU interpreter, with the status `reference`. With `LEMMA_DEVICE=gpu` and no proved CUDA the call raises `lemma.verify.Rejected` instead of moving to the CPU quietly. `loops=False` still unrolls the function at the called shape ([flat-compilation.md](flat-compilation.md)).

A tensor carried from one iteration of the outermost loop to the next (`state = 0.5 * state + row`, a running filter) is read as a recurrence, `core.Scan`: a tensor with a row for every iteration and one more. Row 0 is what the name held before the loop, row t + 1 is what the body makes of row t, and the last row is what it holds after the loop; everything else the body computes reads row t. [Kernel.bend](../lemma/bend/Kernel.bend) has that definition (`Rec`), and its three laws are proved for programs that hold one.

CUDA may carry the same value in a float: `float s = state[c]; for (int t = 0; t < n; t++) { s = 0.5f * s + x[t * 3 + c]; ret[t * 3 + c] = s; }`. The reader lifts the float to a recurrence of its own, over the threads. Lemma then states two flat obligations, that the bases are equal and that the steps are equal over the same row before, and Bend checks the induction over the row from those and the kernel's equations. Where the function writes every running total as its own sum (`sum(rows[:end])`) and the CUDA carries the total, the obligations say instead that the sum of the first t terms satisfies the recurrence. [Running totals and a running filter](../examples/running.py) · [hand-written kernels for the CPU tests](../examples/proposals/recurrence)

A function that carries anything else between iterations (the `cached` function, which appends to lists it reads; one carried value whose update reads another) is not read this way yet and stays on the interpreter.

### Comparing two loops, for every length

The provers that compare two loop programs are a library, reached through `prove.check(spec, candidate, invariant=...)`. They take a second loop, an alignment between the two loops and an invariant for each list the second one carries. Nothing asks an LLM for these, and `lm.compile` installs nothing they accept. [A cached replay and its invariant, kept as a test input](../examples/proposals/transformer_replay_loop.json)

Lemma symbolically evaluates each loop with the stated histories. It checks the initially empty lists, the row each loop appends at an arbitrary step, and the final output under the invariant. Bend checks the resulting equalities and an induction over the length of the accumulated histories.

The Python translation from the IR to these obligations, including the rowwise tensor and sequence identities, is trusted. The supported domain is pure, shape-compatible real tensors with a single sequence input shaped `[batch, length, channels]` and append-only list state. The proof concerns values on defined executions. Kernel generation and floating-point rounding are separate concerns. Tests exercise both a corrupted cache on an all-zero input and a different rowwise algorithm. [Integration tests](../tests/test_relational.py) · [Induction theorem](../lemma/bend/Relational.bend)
