"""Ask the configured Codex CLI for a proposal on a specialization miss."""
import inspect
from pathlib import Path
import subprocess
import tempfile
import textwrap

from . import cuda


def propose(fn, ir, baseline):
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        source = "(Python source unavailable)"
    prompt = f"""Optimize the following Lemma function for this traced specialization.
Return only the full candidate CUDA translation unit, without Markdown or commentary.
Use the equations in spec.lm as the correctness reference. Preserve every output
and its name. Try to fuse intermediates and reduce memory traffic or arithmetic.
Follow the syntax of spec.cu exactly where possible.
For long programs, prefer a small number of high-confidence fusions, such as a
single-use bias or activation into its consumer or producer. Preserve expensive
reductions across fanout and broadcasting; avoid duplicating a contraction in
many threads. Keep untouched kernels unchanged. The accepted subset has one
guarded out[i] store per kernel. Use its explicit constant loop bounds and index
expressions; derivatives of the baseline must not need CUDA libraries or intrinsics.

{cuda.__doc__}

Python function:
{source}

spec.lm:
{ir}

spec.cu:
{baseline}
"""
    return _request(prompt)


def propose_control(ir):
    return _request(f"""Optimize the first function in the following structured tensor IR.
Reduce repeated work across iterations. Return one JSON object with three required fields:
"body": a string containing the replacement function body in ordinary indented Python syntax (no def).
Use one outer for over a unit-stride range. You may peel initial iterations into
straight-line code before the loop, guarded by a length comparison for short inputs.
Initialize carried lists or tensor values before the loop. Return a tuple of output rows.
You may call named helper functions from the IR with their displayed signatures, use
ordinary local and tuple assignment, integer indexing and slicing, .shape, .sum(1), +, -, tuple(),
and tuple packing or starred expansion. Treat helpers as immutable. No imports or new helpers.
"align": {{"reference":{{"loop":"original loop variable","peel":0}},
"candidate":{{"loop":"candidate loop variable","peel":0}}}}. For each side, peel counts
initial iterations of its actual loop to execute before synchronizing the remaining iterations
one for one. The verifier checks the ranges and the short-input cases.
"invariant": object with entries for candidate carried state. Use {{"history":"name"}} if a list
contains the same rows as an original loop's list. Use {{"map":"expression"}} if its ith
entry is that expression on the input tensor row at position i. In this expression the
variable row denotes one input row. For a carried tensor use {{"value":"expression"}},
where x is the input and i counts completed synchronized iterations. For example a window
accumulator can denote x[:, i:i+3].sum(1). You may call original named helpers and index their results.
If the original loop also updates carried tensor values, add an optional "reference_invariant"
mapping those variables to value expressions in the same syntax.
Return only JSON without markdown. A valid proposal must preserve every returned tensor.

Structured IR:
{ir}
""")


def _request(prompt):
    with tempfile.TemporaryDirectory() as work:
        result = Path(work, "candidate.txt")
        subprocess.run(
            ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox",
             "read-only", "--output-last-message", str(result), "-"],
            input=prompt, text=True, cwd=work, capture_output=True, check=True, timeout=300,
        )
        return result.read_text().strip()


def propose_native(stages):
    return _request(f"""Schedule these native GPU stages for low latency, using one CUDA block.
Each stage computes one fixed tensor equation with a thread-strided loop over element_count.
The template compiler offers phase<stage_id,...>();: all listed stages execute between two
uniform CTA barriers, so every prerequisite must belong to a strictly earlier phase.
Return only the full schedule template:
__launch_bounds__(THREADS) void schedule() {{
  phase<...>();
  ...
}}
Choose THREADS from 32,64,128,256,512,1024 for the small tensor extents on RTX 5090.
List every stage exactly once. Batch independent jobs to reduce barrier overhead, while
limiting peak shared memory. You may use local arithmetic or scripts to schedule and check
the DAG. The validator rejects missing stages, races, and reusing a slot that is still live.
No comments, markdown, preprocessor, ellipses, or arbitrary C++ in the reply.

Stage dependencies and tensor sizes:
{stages}
""")
