"""Ask an LLM, through the pi CLI, for a proposal on a specialization miss."""
import inspect
import os
import subprocess
import tempfile
import textwrap

from . import clang, cuda, kernels


def _retry(rejected):
    """The part of the prompt that hands back what the verifier refused. Each
    request is a fresh conversation, so the last candidate is sent in full."""
    if not rejected:
        return ""
    last, why = rejected[-1]
    earlier = "".join(f"- {r.splitlines()[0]}\n" for _, r in rejected[:-1])
    return f"""
This is attempt {len(rejected) + 1}. The verifier refused your previous CUDA, so it did not run.
{"Earlier attempts were refused for:" + chr(10) + earlier if earlier else ""}Your previous CUDA:

{last}

Why the verifier refused it:

{why}

Fix that and return the whole corrected translation unit.
"""


def _propose_kernels_per_tensor(fn, ir, baseline, rejected=()):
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
""" + _retry(rejected)
    return _request(prompt)


def propose(fn, ir, baseline, rejected=()):
    """CUDA for one specialization. `rejected` lists earlier (candidate, reason) pairs the verifier refused."""
    if not clang.available():
        # Without clang only the older format can be read back: one kernel per tensor.
        return _propose_kernels_per_tensor(fn, ir, baseline, rejected)
    try:
        source = textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        source = "(Python source unavailable)"
    prompt = f"""Write fast CUDA for the following Lemma function, for this traced specialization.
Return only the full CUDA translation unit, without Markdown or commentary.

spec.lm says what every tensor equals and is the correctness reference. spec.cu is its
naive lowering, one launch per tensor. Your CUDA replaces all of spec.cu. It is read back
into equations, proved equal to spec.lm, and then compiled and run on the GPU exactly as
you wrote it. If it is not understood or not proved, nothing runs: you get the reason back.

Per call the host uploads the inputs, runs your launches in order and downloads the
outputs. At these sizes a launch costs several microseconds whatever it computes, and a
thread that loops over hundreds of terms costs tens of microseconds. So:
- Use as few launches as you can. A small function fits in one launch of one block, with
  `__shared__` arrays for its intermediate tensors and `__syncthreads()` between phases.
- Use many blocks for a phase with thousands of elements. A block of such a launch may
  still keep its own `__shared__` memory and barriers.
- Spread a long sum over several threads: let c * b + r run over the terms, give each
  (element, c) pair a thread that sums over r < b, and add the a partial sums afterwards
  (a at most b). Write the position exactly as `c * b + r`. Under such a sum a tensor is
  read at that position, in a flat buffer or along one axis. The one other form the proof
  follows is a tensor that spec.lm reads at `[k / n, k % n]`, summed in blocks of exactly
  n terms; a tensor flattened from three or more axes is summed whole.

What the proof can follow, and what it cannot yet:
- Any tensor of spec.lm may be folded into the code that uses it, and intermediate
  tensors may be laid out as you like. An accumulator may start from a bias. Terms of a
  sum or product may be written in any order.
- Keep every other sum a loop over the same range as in spec.lm, with nested loops in
  the same order. Do not unroll, tile or interchange them.
- Keep constants as they are: write `x * 0.125f`, not `x / 8.0f`, and give float
  literals nine significant digits.
- When a private buffer holds exactly a tensor of spec.lm, give it that tensor's name
  and shape (`// lemma: shape t7 16 4 4`). Long proofs are split at such buffers.
- Give every other private buffer and `__shared__` array a shape as well, with one axis
  per index of the tensor it holds (partial sums: the element's axes, then the block), and
  compute its flat index row-major from those. Index arithmetic that mixes block and lane
  numbers into a position is correct but is not followed by the proof yet.
- Prefer the plainest structure that is fast. Spread only sums of several hundred terms.
- Parameters are named after the inputs and outputs of spec.lm, spelled as there.

The language your CUDA is read in:

{kernels.__doc__}

Python function:
{source}

spec.lm:
{ir}

spec.cu:
{baseline}
""" + _retry(rejected)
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


def command() -> list[str]:
    """The pi command a proposal is asked with: print mode, no tools, nothing saved.
    pi picks the provider and model it is set up with; LEMMA_LLM_MODEL overrides the model."""
    # No context files, extensions or skills either: the model sees only the prompt.
    argv = ["pi", "-p", "--no-tools", "--no-session", "--no-context-files", "--no-extensions", "--no-skills"]
    if os.environ.get("LEMMA_LLM_MODEL"):
        argv += ["--model", os.environ["LEMMA_LLM_MODEL"]]
    # pi puts piped input before its first prompt, so the long prompt goes on stdin.
    return argv + ["--", "Answer the request above exactly as it asks."]


def name() -> str:
    """Who wrote a proposal, for report.txt."""
    model = os.environ.get("LEMMA_LLM_MODEL")
    return f"pi ({model})" if model else "pi"


def _request(prompt):
    # Run in an empty directory, so the agent finds no project to read.
    with tempfile.TemporaryDirectory() as work:
        r = subprocess.run(
            command(), input=prompt, text=True, cwd=work, capture_output=True,
            timeout=float(os.environ.get("LEMMA_LLM_TIMEOUT", 300)),      # seconds a proposal may take
        )
    if r.returncode != 0:
        why = next((line for line in r.stderr.splitlines() if line.strip() and not line.startswith(" ")), "")
        why = why.removeprefix("Warning: ").removesuffix(" See:")
        if "No models available" in r.stderr or "No API key" in r.stderr:
            raise OSError("pi has no model to ask: run `pi` and /login, or set an API key such as ANTHROPIC_API_KEY")
        raise OSError(f"pi failed: {why or f'exit status {r.returncode}'}")
    reply = r.stdout.strip()
    # Models asked for bare code often wrap it in one Markdown fence anyway.
    lines = reply.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        reply = "\n".join(lines[1:-1]).strip()
    return reply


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
