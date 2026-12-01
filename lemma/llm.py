"""Ask the configured Codex CLI for a CUDA proposal on a specialization miss."""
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
    with tempfile.TemporaryDirectory() as work:
        result = Path(work, "candidate.txt")
        subprocess.run(
            ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox",
             "read-only", "--output-last-message", str(result), "-"],
            input=prompt, text=True, cwd=work, capture_output=True, check=True, timeout=300,
        )
        return result.read_text().strip()
