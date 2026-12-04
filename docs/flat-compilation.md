# Flat compilation

Straight-line code (and anything the structural capture in [loops.md](loops.md) can't handle) goes through the flat tracer. The pipeline for a function marked `@lm.compile` has five stages. Lemma writes no CUDA at any of them: the LLM is the only source of the CUDA that runs.

1. **Trace.** The first call runs the function as written and records it as a program in the [core calculus](design.md#core-calculus-what-gets-formalized): one equation per tensor, "element `[i, j]` equals ...". `opt.step()` is desugared on the way: every tensor that is read but not created becomes an input, and every handle that is re-assigned becomes an output. Gradients come from one transformation rule on that calculus ([grad.py](../lemma/grad.py)); no operation has a hand-written backward.
2. **Propose.** Lemma checks for a cached `candidate.cu` first. When there is none, it starts one Pi session with the function source when available and the specialized equations. A candidate may specify its own launches (`// lemma: launch KERNEL grid G block B`), use shared memory and barriers, and distribute a reduction across threads. Pi can use `check_kernel` and `submit_kernel` throughout the session. When Pi stops, Lemma verifies and installs its latest explicit submission. An agent session that ends without a submission raises `lemma.verify.Rejected`. Set `LEMMA_LLM=0` to compile offline: only cached CUDA can run then, and with `LEMMA_DEVICE=gpu` and nothing cached the call raises `Rejected`.
3. **Lift.** A strict front end reads that CUDA back into the same calculus. clang (the libclang wheel) parses the text. Bend compiles and verifies the pointwise launches described below. For other launch-line kernels, [kernels.py](../lemma/kernels.py) follows one thread that stands for all of them and turns every store into an equation. A loop over tiles, with barriers inside it and `__shared__` memory rewritten on every iteration, is read as a sum over the tiles. It rejects whatever it cannot account for: two threads writing one element, a buffer read and written between the same two barriers, a barrier some threads do not reach, a load it cannot show in bounds. CUDA without launch lines is read by the older front end in [cuda.py](../lemma/cuda.py), which accepts one guarded store per kernel.
4. **Prove.** Lemma compares every declared output for the same inputs, including returned cache entries and updated state. It can split a proof at matching intermediates or unfold their definitions. The prover library can also check each output element of a bounded fixed shape with exact index arithmetic and symbolic input values, but that route derives no claim, so the compiler does not admit a candidate on it: a candidate is installed, timed or cached only when Bend has derived the claim that it equals the spec. Private buffers may have different names, layouts and values. Bend independently checks the resulting certificate against the equations generated from both programs. Identical equations pass by structural comparison. Functions that trace to the same specification and read the same candidate, such as the layers of one model, are one proof: within a process Bend is asked once. You can inspect the accepted certificate in `PROOF.auto.bend` and the admission decision in `report.txt`. [Automatic prover](../lemma/autoprove.py) · [Bend checker](../lemma/prove.py)
5. **Execute.** The GPU backend compiles the candidate's own text, the text that was lifted and proved, and runs the launches it asked for. Inputs reach the GPU in one copy and stay there for as long as the same tensors are passed. What a call returns stays on the GPU too: a tensor it produces (new weights, optimizer moments) holds its elements there, the next call reads them in place, and they are downloaded only when Python reads them (`.numpy()`, `.item()`). A failed proof is a refusal (step 2). Every output is also compared against the eager result on the tracing batch, element by element, allowing for float32 rounding at the scale of the tensor's largest element; a mismatch there raises a warning (`lemma.verify.NumericMismatch`) and refuses nothing, because the proof is the gate. The tracing call itself returns the eager result.

Each specialization has a directory next to its source under `.lemma/<function>-<spec hash>/`.

## Verified CUDA lowering

Bend compiles a pointwise CUDA launch from clang’s typed tree. For example, with `x`, `y` and `ret` vectors of length 256, this candidate has exactly one writer per element.

```cuda
// lemma: launch ret grid 4 block 64
__global__ void ret(float* out, const float* x, const float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = x[i] * (x[i] - y[i]);
}
```

The fragment accepts one exact one-dimensional launch, one rank-one output, and same-length read-only float inputs. The body contains a single store, optionally preceded by an `int` or `unsigned` declaration for the lane index. In a single block the index can also be `threadIdx.x`. Scalar expressions support reads at that index, addition, subtraction, multiplication and unary negation. An accepted multi-block store indexed by the global thread position has exactly one owner even if the blocks finish in an arbitrary order.

Set **`LEMMA_VERIFIED_CUDA=1`** to require this frontend for every candidate checked, profiled or installed. By default Lemma uses the verified frontend for this fragment and the existing readers for other kernels, including reductions, barriers, recurrences and CUDA without launch directives. A failed Bend check on a recognized lowering refuses the candidate. `report.txt` records which reader handled it. A caller can also use `kernels.lift_verified(source, spec)` to require the proof directly.

After admission, the specialization directory contains three related artifacts.

| Artifact | What it establishes |
| --- | --- |
| `CUDA-VECTOR.bend` | Bend’s independent proof kernel checks this particular translation. For arbitrary input contents and physical thread coordinates, the clang body writes the value of the materialized vector IR at that thread’s flat index. |
| `CUDA-LOWERING.bend` | Bend’s main checker instantiates the universal compiler theorem against the same source and IR. Every load reads an input at its lane, and the general IR evaluator agrees with the output after any complete lane schedule. |
| `CLAIM.bend` | The separately derived admission claim equates the candidate IR with the specification IR. |

Replay both lowering checks in the specialization directory. The first line of each file identifies the CUDA text by SHA-256.

```sh
bend CUDA-VECTOR.bend --verdict
bend CUDA-LOWERING.bend --check-only
```

[Compiler soundness](../lemma/bend/CudaGridKernel.bend) · [Grid ownership](../lemma/bend/CudaGridCoverage.bend) · [Launch theorem](../lemma/bend/CudaPhysicalLaunch.bend) · [Trust boundary](verification-boundaries.md)

## Checking and submitting kernels

`check_kernel(source)` checks the supplied source against the specialization and returns diagnostics. Each passing check becomes eligible for submission. A failed check preserves the previous passing source. On CUDA, the flat checker also reports the candidate's median latency over nine warmed calls, reusing inputs and copying outputs back to the host, so Pi can compare its own passing versions.

`submit_kernel()` saves a snapshot of the most recent passing check. Pi can keep working and submit again. For example, if Pi checks and submits A, then checks B and stops, Lemma installs A. If Pi also submits B before stopping, Lemma installs B. Submitting before the first passing check returns an error to Pi so it can continue.

There is no fixed check count. Set the optional `token_budget` on `lm.compile` to bound each Pi session by model output tokens. Pi accounts for usage after each turn and its tool calls, so the final turn can cross the budget. A budgeted session also stops if the provider omits output-token usage on a tool turn. Set `LEMMA_LLM_TIMEOUT` for an optional wall-clock limit in seconds. When a limit ends a session, Lemma uses the latest explicit submission or raises `Rejected` if there is none.

### Optimize in a Pi workspace

Set `LEMMA_PI_WORKSPACE=1` to enable Pi’s shell and file tools with the compiler user’s permissions. The persistent workspace contains the function source, equations, tracing inputs and expected outputs. Pi can edit `candidate.cu` and call `check_kernel()` with no arguments to check its current contents. The workspace also includes a standalone `check.py` for profiling. The compiler tracks checks and submissions in memory and independently verifies the selected source before installation.

### Model, effort, and session history

Use `@lm.compile(model="provider/model-id", effort="high")` or `lm.compile(fn, model=..., effort=...)`. Both keywords are required, including for offline compilation and cache hits. Effort maps to Pi’s `--thinking` flag and accepts `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`. The available reasoning levels depend on the model. These options apply to new CUDA proposals. Existing candidates keep their original provenance.

When Lemma invokes Pi, it emits a Python `AgentCapabilityWarning` if that invocation disables terminal tools, requires an unavailable shell, targets CPU-only execution, or cannot find either NVIDIA profiler (`ncu` or `nsys`) on PATH. The GPU benchmark can still measure latency without an NVIDIA profiler.

Each agent session has its own directory under `pi-sessions/`. A generated `candidate.cu` is the submission byte for byte, and `candidate.session` beside it names the session transcript. From the directory containing the candidate, run `pi --session <path in candidate.session>` to reopen that conversation in its original workspace. Keep the session directory with the candidate when archiving a specialization.

## Worked examples

**MLP training step.** The shipped batch-4 MLP has 101 equations and an estimated 7,252,493 scalar operations per step. The candidate uses 29 kernels and 5,720,244 operations. Bend checks 20 equality obligations, including the sparse cross-entropy gradient and the regrouped Adam updates. [MLP artifacts](../examples/.lemma/step-98e8175e988e/)
