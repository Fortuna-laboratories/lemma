"""CUDA text for tests of the reader and the proof gate, kept as files in tests/cuda/.

Lemma has no CUDA printer: an LLM is the only writer of the CUDA it runs. These files are
fixed text in the plainest style the reader accepts, one kernel per tensor with thread i
computing element i. They were printed once by the naive lowering Lemma used to have,
before it was deleted, and they stand in for an LLM's reply in tests that run on the CPU.
They are not what the compiler produces, and `for_program` refuses to hand them out
unless the test runs on the CPU, so they are never sent to a GPU.

A file is found by a hash of the program it computes. When a test's program changes, its
CUDA has to be written again, by hand or by an LLM, and saved under the name the error gives.
"""
import hashlib
import os
from pathlib import Path

DIRECTORY = Path(__file__).with_name("cuda")


def for_program(program, *, shaped=False) -> str:
    """The saved CUDA that computes `program`, tensor for tensor. `shaped` asks for the
    text that also states every buffer's shape in a `// lemma: shape` line."""
    if os.environ.get("LEMMA_DEVICE") != "cpu":
        raise RuntimeError("saved CUDA that no LLM wrote is for CPU tests only: it must not reach a GPU")
    kind = "shaped\n" if shaped else ""
    name = hashlib.sha256((kind + program.text()).encode()).hexdigest()[:16] + ".cu"
    path = DIRECTORY / name
    if not path.exists():
        raise FileNotFoundError(
            f"tests/cuda/{name}: no CUDA is saved for this program, and Lemma prints none. "
            f"Write it by hand or with an LLM and save it there.\n{program.text()}")
    return path.read_text()
