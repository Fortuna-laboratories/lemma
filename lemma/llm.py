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
Reduce repeated work across iterations. Return one JSON object with exactly three fields:
"body": a string containing the replacement function body in ordinary indented Python syntax (no def).
Use a single outer for over range(x.shape[1]) or range(1,x.shape[1]+1); create any carried
lists before the loop with []; append exactly one row to each per iteration. Return a tuple.
You may call named helper functions from the IR with their displayed signatures, use
ordinary local and tuple assignment, integer indexing and slicing, .shape, +, -, tuple(),
and tuple packing or starred expansion. Treat helpers as immutable. No imports or new helpers.
"align": [original loop variable name, candidate loop variable name], aligned after each iteration.
"invariant": object with one entry per candidate carried list. Use {{"history":"name"}} if it
contains the same rows as an original loop's list. Use {{"map":"expression"}} if its ith
entry is that expression on the input tensor row at position i. In this expression the
variable row denotes x[:, i]. You may call original named helpers and index their results.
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
