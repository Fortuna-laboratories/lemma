"""Ask an LLM for a proposal on a specialization miss.

Lemma does not depend on which model writes the proposal: every reply is
lifted and proved before it runs, so a backend only has to turn a prompt into
text. LEMMA_LLM chooses it:

    codex            (default, also "1") the signed-in `codex exec` CLI
    cmd:<command>    any command that reads the prompt on stdin and prints the
                     reply, e.g. `cmd:pi -p`, `cmd:claude -p`, `cmd:ollama run qwen3`
    openai:<model>   an OpenAI-compatible chat endpoint at LEMMA_LLM_BASE_URL
                     (default https://api.openai.com/v1) with key LEMMA_LLM_KEY
                     (or OPENAI_API_KEY); OpenRouter, vLLM, llama.cpp, Ollama...
    0                no LLM: only cached candidates are checked

`use(fn)` installs a Python function `fn(prompt) -> str` instead, and wins
over LEMMA_LLM (except 0). LEMMA_LLM_TIMEOUT bounds one request in seconds.
"""
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import textwrap
import urllib.request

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
    if clang.binary() is None:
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
  (a at most b). Or give each (element, r) pair a thread that sums over c < a and add the
  b partial sums afterwards: neighbouring threads then read neighbouring memory, which is
  the faster of the two when the sum reads a large buffer, and a matrix product wants a
  hundred or more such threads per output. Write the position exactly as `c * b + r`. Under such a sum a tensor is
  read at that position, in a flat buffer or along one axis. The one other form the proof
  follows is a tensor that spec.lm reads at `[k / n, k % n]`, summed in blocks of exactly
  n terms; a tensor flattened from three or more axes is summed whole.

What the proof can follow, and what it cannot yet:
- Any tensor of spec.lm may be folded into the code that uses it, and intermediate
  tensors may be laid out as you like. An accumulator may start from a bias. Terms of a
  sum or product may be written in any order.
- A sum may also be taken tile by tile: a loop at the top level of the kernel that loads a
  tile of each operand into `__shared__` memory, `__syncthreads()`, accumulates the tile's
  terms from that memory into a float declared before the loop, and `__syncthreads()` again
  as the last statement of its body. Read the tile position exactly as `tile * b + q`. Give
  each such array a shape with an axis for each part of the block number the kernel uses,
  then the tile, then its own two.
- A thread may take its lane or block apart with `/` and `%` (`threadIdx.x / 4` as a row,
  `threadIdx.x % 4` as a column) and store at the index those parts give.
- A thread may keep several outputs in an array of its own. Write every element in a loop
  at its counter (`for (int b = 0; b < 4; b++) acc[b] = 0.0f;`), add to it the same way
  inside the loop over the terms or over the tiles (`acc[a * 4 + b] += x[a] * y[b];`), and
  store it in loops over the same counters, at an index that has them as digits
  (`out[(row * 2 + a) * n + col * 4 + b] = acc[a * 4 + b];`). A loop that writes such an
  array reads no array it writes and assigns nothing else declared outside it.
- A sum over many terms may be split in parts across blocks, each block storing its part
  in a private buffer with the part as the first axis, and a second launch adding the
  parts: `P * m + tile * b + q` for part P, with at most as many parts as terms in a part.
- Keep every other sum a loop over the same range as in spec.lm, with nested loops in
  the same order. Do not unroll or interchange them.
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


def _timeout():
    return float(os.environ.get("LEMMA_LLM_TIMEOUT", 300))      # seconds a proposal may take


def _codex(prompt):
    with tempfile.TemporaryDirectory() as work:
        result = Path(work, "candidate.txt")
        subprocess.run(
            ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox",
             "read-only", "--output-last-message", str(result), "-"],
            input=prompt, text=True, cwd=work, capture_output=True, check=True,
            timeout=_timeout(),
        )
        return result.read_text()


def _command(argv):
    def complete(prompt):
        # Run in an empty directory, so an agent CLI finds no project to wander into.
        with tempfile.TemporaryDirectory() as work:
            return subprocess.run(argv, input=prompt, text=True, cwd=work, capture_output=True,
                                  check=True, timeout=_timeout()).stdout
    return complete


def _openai(model):
    def complete(prompt):
        base = os.environ.get("LEMMA_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        key = os.environ.get("LEMMA_LLM_KEY") or os.environ.get("OPENAI_API_KEY")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]})
        request = urllib.request.Request(f"{base}/chat/completions", body.encode(), headers)
        with urllib.request.urlopen(request, timeout=_timeout()) as response:
            reply = json.load(response)
        try:
            return reply["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"unexpected reply from {base}: {str(reply)[:200]}")
    return complete


_custom = None


def use(fn, name=None):
    """Send every proposal request to `fn(prompt) -> str`. `use(None)` goes back to LEMMA_LLM."""
    global _custom
    _custom = None if fn is None else (fn, name or getattr(fn, "__name__", "custom"))


def backend():
    """(complete, name) for the backend in use; `name` goes in report.txt."""
    if _custom:
        return _custom
    choice = os.environ.get("LEMMA_LLM", "codex").strip()
    if choice in ("", "1", "codex"):
        return _codex, "codex"
    kind, _, arg = choice.partition(":")
    if kind == "cmd" and arg.strip():
        return _command(shlex.split(arg)), choice
    if kind == "openai" and arg.strip():
        return _openai(arg.strip()), choice
    raise ValueError(f"LEMMA_LLM={choice!r}: expected codex, cmd:<command>, openai:<model> or 0")


def _request(prompt):
    complete, _ = backend()
    return _strip_fence(complete(prompt).strip())


def _strip_fence(text):
    """Models asked for bare code often wrap it in one Markdown fence anyway."""
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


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
