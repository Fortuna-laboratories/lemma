"""Ask the configured Codex CLI for a proposal on a specialization miss."""
import inspect
import os
from pathlib import Path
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


def _request(prompt):
    with tempfile.TemporaryDirectory() as work:
        result = Path(work, "candidate.txt")
        subprocess.run(
            ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox",
             "read-only", "--output-last-message", str(result), "-"],
            input=prompt, text=True, cwd=work, capture_output=True, check=True,
            timeout=float(os.environ.get("LEMMA_LLM_TIMEOUT", 300)),      # seconds a proposal may take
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


def _strip_fences(text: str) -> str:
    """Remove optional outer ```...``` markdown fences if the model wrapped its reply."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return s


def _lemmas_signatures() -> str:
    """Extract the `law ...:` type declarations from the active `Lemmas.bend`."""
    from . import prover_overlay
    try:
        path = prover_overlay.bend_library_path("Lemmas.bend")
    except ValueError:
        path = Path(__file__).resolve().parent / "bend" / "Lemmas.bend"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    out: list[str] = []
    keep = False
    for line in lines:
        if line.startswith("law "):
            keep = True
        elif line.startswith("def ") or line.startswith("type "):
            keep = False
        if keep:
            out.append(line)
    return "\n".join(out).strip()


def _retry_proof(rejected) -> str:
    if not rejected:
        return ""
    last, why = rejected[-1]
    earlier = "".join(f"- {r.splitlines()[0]}\n" for _, r in rejected[:-1])
    return f"""
This is proof attempt {len(rejected) + 1}. Bend rejected your previous PROOF.bend.
{"Earlier attempts were rejected for:" + chr(10) + earlier if earlier else ""}Your previous PROOF.bend:

{last}

Why Bend rejected it:

{why}

Fix the proof and return the complete corrected PROOF.bend.
"""


def propose_proof(laws_text: str, skeleton: str, spec_text: str, cand_text: str,
                  reason: str, detail: str | None = None, rejected=()) -> str:
    """Ask the LLM to fill in PROOF.skeleton.bend when automatic proof search fails.

    The verifier regenerates LAWS.bend, CLAIM.bend, and GLUE.bend from (spec, cand)
    and checks the returned PROOF.bend with `prove.screen()` + `bend --check-only`.
    The model cannot modify the laws, axioms, or claim.
    """
    lemmas = _lemmas_signatures()
    prompt = f"""The candidate CUDA kernel lifted cleanly into tensor IR, but Lemma's automatic prover
could not close all Bend proof obligations. You may prove equivalence directly in Bend2 by
filling in PROOF.skeleton.bend.

Return ONLY the complete PROOF.bend file, without Markdown fences or commentary.

Strict rules enforced by the verifier (you cannot change LAWS.bend, CLAIM.bend, or the axioms):
- Allowed imports ONLY (exact spelling):
    import Base
    import ./Prelude.bend as P
    import ./Lemmas.bend as Lem
    import ./LAWS.bend as L
- You MUST include `import ./LAWS.bend as L` and implement every `def L.<name>(...)` from
  PROOF.skeleton.bend with its exact signature.
- You may define local helper `law` / `def` / `type` declarations inside PROOF.bend; Bend
  checks them all with `--check-only`.
- FORBIDDEN: open holes (`?`), `@unsafe`, string literals (`"` or `'`), `main`, `do`, or `IO`.

Why the automatic prover could not close it:
{reason}
{chr(10) + detail if detail else ""}

Available proved lemmas in ./Lemmas.bend (import as `Lem`):
{lemmas}

LAWS.bend (read-only; regenerated by the verifier):
{laws_text}

PROOF.skeleton.bend (fill this in):
{skeleton}

spec.lm:
{spec_text}

candidate.lm:
{cand_text}
""" + _retry_proof(rejected)
    return _strip_fences(_request(prompt))

