# Flat compilation

Straight-line code (and anything the structural capture in [loops.md](loops.md) can't handle) goes through the flat tracer. The pipeline for a function marked `@lm.compile` has six stages.

1. **Trace.** The first call runs the function as written and records it as a program in the [core calculus](design.md#core-calculus-what-gets-formalized): one equation per tensor, "element `[i, j]` equals ...". `opt.step()` is desugared on the way: every tensor that is read but not created becomes an input, and every handle that is re-assigned becomes an output. Gradients come from one transformation rule on that calculus ([grad.py](../lemma/grad.py)); no operation has a hand-written backward.
2. **Lower, naively.** [cuda.py](../lemma/cuda.py) prints one `__global__` kernel per tensor. This is deliberately dumb: it is what the spec means as CUDA, and the thing a faster version has to beat.
3. **Propose.** Lemma checks for a cached `candidate.cu` first. With `fuse=True` it can also try built-in fusion. When it needs generated CUDA, Lemma starts one Pi session with the function source when available, the specialized equations and the baseline CUDA. A candidate may specify its own launches (`// lemma: launch KERNEL grid G block B`), use shared memory and barriers, and distribute a reduction across threads. Pi can use `check_kernel` and `submit_kernel` throughout the session. When Pi stops, Lemma verifies and installs its latest explicit submission. An agent session that ends without a submission raises `lemma.verify.Rejected`. Set `LEMMA_LLM=0` to compile offline.
4. **Lift.** A strict front end reads that CUDA back into the same calculus. clang (the libclang wheel) parses the text; [kernels.py](../lemma/kernels.py) then follows one thread that stands for all of them and turns every store into an equation. A loop over tiles, with barriers inside it and `__shared__` memory rewritten on every iteration, is read as a sum over the tiles. It rejects whatever it cannot account for: two threads writing one element, a buffer read and written between the same two barriers, a barrier some threads do not reach, a load it cannot show in bounds. CUDA without launch lines is read by the older front end in [cuda.py](../lemma/cuda.py), which accepts one guarded store per kernel.
5. **Prove.** Lemma compares every declared output for the same inputs, including returned cache entries and updated state. It can split a proof at matching intermediates or unfold their definitions. For bounded fixed shapes it can also prove each output element using exact index arithmetic and symbolic input values. Private buffers may have different names, layouts and values. Bend independently checks the resulting certificate against the equations generated from both programs. Identical equations pass by structural comparison. Functions that trace to the same specification and read the same candidate, such as the layers of one model, are one proof: within a process Bend is asked once. You can inspect the accepted certificate in `PROOF.auto.bend` and the admission decision in `report.txt`. [Automatic prover](../lemma/autoprove.py) · [Bend checker](../lemma/prove.py)
6. **Execute.** The GPU backend compiles the candidate's own text, the text that was lifted and proved, and runs the launches it asked for. Inputs reach the GPU in one copy and stay there for as long as the same tensors are passed. What a call returns stays on the GPU too: a tensor it produces (new weights, optimizer moments) holds its elements there, the next call reads them in place, and they are downloaded only when Python reads them (`.numpy()`, `.item()`). A failed proof is a refusal (step 3). Every output is also compared against the eager result on the tracing batch, element by element, allowing for float32 rounding at the scale of the tensor's largest element; a mismatch there raises a warning (`lemma.verify.NumericMismatch`) and refuses nothing, because the proof is the gate. The tracing call itself returns the eager result.

Each specialization has a directory next to its source under `.lemma/<function>-<spec hash>/`.

## Checking and submitting kernels

`check_kernel(source)` checks the supplied source against the specialization and returns diagnostics. Each passing check becomes eligible for submission. A failed check preserves the previous passing source. On CUDA, the flat checker also reports median latency over nine warmed calls for both the candidate and the baseline, reusing inputs and copying outputs back to the host.

`submit_kernel()` saves a snapshot of the most recent passing check. Pi can keep working and submit again. For example, if Pi checks and submits A, then checks B and stops, Lemma installs A. If Pi also submits B before stopping, Lemma installs B. Submitting before the first passing check returns an error to Pi so it can continue.

There is no fixed check count. Set the optional `token_budget` on `lm.compile` to bound each Pi session by model output tokens. Pi accounts for usage after each turn and its tool calls, so the final turn can cross the budget. A budgeted session also stops if the provider omits output-token usage on a tool turn. Set `LEMMA_LLM_TIMEOUT` for an optional wall-clock limit in seconds. When a limit ends a session, Lemma uses the latest explicit submission or raises `Rejected` if there is none.

### Optimize in a Pi workspace

Set `LEMMA_PI_WORKSPACE=1` to enable Pi’s shell and file tools with the compiler user’s permissions. The persistent workspace contains the function source, equations, baseline CUDA, tracing inputs and expected outputs. Pi can edit `candidate.cu` and call `check_kernel()` with no arguments to check its current contents. The workspace also includes a standalone `check.py` for profiling. The compiler tracks checks and submissions in memory and independently verifies the selected source before installation.

### Model, effort, and session history

Use `@lm.compile(model="provider/model-id", effort="high")` or `lm.compile(fn, model=..., effort=...)`. Both keywords are required, including for offline compilation and cache hits. Effort maps to Pi’s `--thinking` flag and accepts `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`. The available reasoning levels depend on the model. These options apply to new flat CUDA, loop, and native schedule proposals. Existing candidates keep their original provenance.

When Lemma invokes Pi, it emits a Python `AgentCapabilityWarning` if that invocation disables terminal tools, requires an unavailable shell, targets CPU-only execution, or cannot find either NVIDIA profiler (`ncu` or `nsys`) on PATH. The GPU benchmark can still measure latency without an NVIDIA profiler.

Each agent session has its own directory under `pi-sessions/`. A generated `candidate.cu` or `candidate.schedule` records the session transcript in its first-line `// Pi session:` comment. A loop proposal stores the same relative path in the `pi_session` JSON field. From the directory containing the candidate, run `pi --session <path-from-candidate>` to reopen that conversation in its original workspace. Keep the session directory with the candidate when archiving a specialization.

## Proving the Python lowering

`verified_source=True` asks Bend to check the source lowering before the first execution of each specialization. For example, put this function in a Python file so Lemma can recover its source.

```python
import lemma as lm

@lm.compile(model="ai-lab/model", effort="high", verified_source=True)
def affine(x, scale, bias):
    scaled = x * scale
    return scaled + bias

y = affine(lm.ones(3, 5), lm.ones(5), lm.ones(5))
```

In this example the proof establishes that the output has shape `(3, 5)` and its element at every valid `(i, j)` is `x[i, j] * scale[j] + bias[j]`. The theorem applies to all input values of these shapes. Set `LEMMA_LLM=0` to check and execute the source specialization offline.

Verified functions take unannotated positional parameters without defaults and return a computed tensor. Inputs are plain real Lemma tensors with positive dimensions and unnamed axes. Straight-line assignments can use `+`, `*`, unary `-`, matrix–matrix `@`, `.relu()`, single-axis matrix sums, and batch-preserving flattening. Pointwise operations accept equal shapes and a vector whose length matches the matrix's last axis. Unsupported syntax or an unsuccessful proof raises an error before execution.

For example, this block takes `x` of shape `(M, K)`, `w` of shape `(K, N)`, and `bias` of shape `(N,)`. It returns an `(M, N)` matrix. Each output is the ReLU of a length-`K` dot product plus the bias for that column.

```python
@lm.compile(model="ai-lab/model", effort="high", verified_source=True)
def dense(x, w, bias):
    projection = x @ w
    return (projection + bias).relu()
```

**Dense blocks.** For functions using `@`, `.relu()`, `.sum(dim)`, or `.flatten(1)`, the Python reader resolves names and records tensor operations in execution order. Each operation can reference an input or a previous result. Bend compiles this block to flat IR and proves that evaluating each generated definition agrees with the corresponding source operation, for every input value under the real-arithmetic model. Bend’s independent kernel checks the lowering of each supported operation, including induction over the inner dimension of a matrix product. The main checker connects the operations to the flat evaluator and proves preservation for the whole block. Locals used more than once share one tensor definition. At specialization time, Lemma checks the exact IR bodies, intermediate and output shapes, and input and intermediate read bounds, including each index inside a dot product. The repository's residual MLP uses two contractions in one verified block. [Compiler and preservation theorem](../lemma/bend/Dense.bend) · [Residual MLP](../examples/small_architectures.py)

A matrix sum takes a literal axis (`0`, `1`, `-2`, or `-1`) and removes it. In `linear_readout`, for example, `(x * weight).sum(-1)` returns one weighted sum per row. An input of rank two or higher can use `x.flatten(1)` to retain the batch axis and collapse the rest into one feature axis. At each legal output column, the proof checks the read from every original axis against its row-major coordinate. This also covers singleton axes, where the generated IR can use the constant zero. The MNIST MLP uses this operation to turn an image batch of shape `(1, 1, 28, 28)` into a `(1, 784)` matrix before its first matrix multiply. [Linear readout](../examples/small_architectures.py) · [MNIST MLP](../examples/historical_mnist.py)

Replay the dense specialization from its cache directory:

```bash
bend SHAPES.bend --verdict
bend SOURCE.bend --check-only
bend GLUE.bend --check-only  # for an admitted CUDA candidate
```

**Pointwise blocks.** Matrix-valued functions using only `+`, `*` and unary `-` use the original proof when all inputs have the output shape or are matching row vectors. Other supported layouts, including vector-valued results, use the dense proof. The compiler expands local assignments into one expression, limited to 4,096 nodes, and proves the expansion preserves its value. Bend's independent kernel checks this lowering. The main checker checks its embedding into the general flat evaluator. [Pointwise source theorem](../lemma/bend/PythonBlock.bend) · [Embedding](../lemma/bend/PythonKernelBridge.bend)

```bash
bend SOURCE.bend --verdict
bend FLAT_SOURCE.bend --check-only
bend GLUE.bend --check-only  # for an admitted CUDA candidate
```

## Worked examples

**MLP training step.** The shipped batch-4 MLP has 101 equations and an estimated 7,252,493 scalar operations per step. The candidate uses 29 kernels and 5,720,244 operations. Bend checks 20 equality obligations, including the sparse cross-entropy gradient and the regrouped Adam updates. [MLP artifacts](../examples/.lemma/step-98e8175e988e/)

**Row energy.** This workload computes the sum of squares in each of 2,048 rows of width 256. Fusion removes the intermediate array of squares. A further GPU optimization gives each row one block and uses a shared-memory tree to sum its elements. Bend checks the lane order and reassociation for widths 32, 64, 128 and 256. The CUDA template and barrier implementation are trusted. [Row-energy example](../examples/row_energy.py) · [Reduction theorem](../lemma/bend/Reduction.bend)

For this specific tree there is also a floating-point error estimate. Starting from the float32 inputs on the device, each square rounds once and passes through `log2(width)` rounded additions. With round-to-nearest and every intermediate normal or exactly zero, each rounding contributes a relative factor within `1 ± 2^-24`. All terms are nonnegative, so for a nonzero row the relative error is at most `(1 + 2^-24)^(1 + log2(width)) - 1`, below `5.37e-7` at width 256. This estimate follows from the schedule and those arithmetic assumptions. The Bend theorem establishes the algebraic equality.
