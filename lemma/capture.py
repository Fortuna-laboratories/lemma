"""Run a user's command unchanged and keep what JAX hands to XLA.

    lemma equiv python train.py model=naive  python train.py model=fast

Each command runs as the user would run it (Hydra overrides, flags, `uv run ...`), with
three JAX settings in its environment: dump every module JAX compiles (`JAX_DUMP_IR_TO`,
StableHLO only), and lower matrix products at precision HIGHEST, which is the only precision
the reader reads (`JAX_DEFAULT_MATMUL_PRECISION`; a precision the code sets itself wins). The
modules are the `*_compile.mlir` files: the text JAX passes to XLA's compiler.

With a function name, the run is stopped as soon as that function has been compiled, so a
training script does not have to train.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

_FILE = re.compile(r"jax_ir(\d+)_jit_(.+)_compile\.mlir\Z")

# Launchers whose next occurrence starts the second command when neither is quoted.
LAUNCHERS = re.compile(r"(.*/)?(python[0-9.]*|uv|uvx|poetry|pipenv|pdm|conda|mamba|pixi|hatch|"
                       r"accelerate|torchrun|bash|sh|env)\Z")


@dataclass
class Module:
    order: int
    name: str           # the jitted function's name (`jit_<name>`)
    text: str


@dataclass
class Run:
    command: list[str]
    modules: list[Module]
    returncode: int | None      # None when stopped once the function was compiled
    log: str


def split(tokens: list[str]) -> tuple[list[str], list[str]]:
    """Two commands, each quoted or not: `"python a.py x=1" "python b.py"`, or
    `python a.py x=1 python b.py`, where the second starts at the next occurrence of the
    first one's first word (python, uv, ...)."""
    if not tokens:
        raise ValueError("give two commands: the one you run, then the optimized one")
    if len(tokens) == 2 and (" " in tokens[0] or " " in tokens[1]):
        return shlex.split(tokens[0]), shlex.split(tokens[1])
    if " " in tokens[0]:
        first, rest = shlex.split(tokens[0]), tokens[1:]
    else:
        head = tokens[0]
        later = [j for j in range(1, len(tokens)) if tokens[j] == head or
                 (" " in tokens[j] and shlex.split(tokens[j])[:1] == [head])]
        if not later:
            raise ValueError(f"cannot tell where the second command starts: no second {head!r}. "
                             "Quote each command")
        first, rest = tokens[:later[0]], tokens[later[0]:]
    second = shlex.split(rest[0]) if len(rest) == 1 else rest
    if not first or not second:
        raise ValueError("give two commands: the one you run, then the optimized one")
    return first, second


def run(command: list[str], dump: Path, function: str | None = None, timeout: float | None = None,
        env: dict | None = None) -> Run:
    """Run `command` with JAX dumping what it compiles into `dump`; stop it once `function`
    (if given) has been compiled."""
    dump.mkdir(parents=True, exist_ok=True)
    environ = dict(os.environ if env is None else env)
    environ.update(JAX_DUMP_IR_TO=str(dump), JAX_DUMP_IR_MODES="stablehlo",
                   JAX_DEFAULT_MATMUL_PRECISION="highest")
    log_path = dump / "run.log"
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, env=environ, stdout=log, stderr=subprocess.STDOUT)
        start, stopped, seen = time.monotonic(), False, {}
        while process.poll() is None:
            if function is not None and _compiled(dump, function, seen):
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                stopped = True
                break
            if timeout is not None and time.monotonic() - start > timeout:
                process.kill()
                process.wait()
                raise TimeoutError(f"{shlex.join(command)} ran longer than {timeout:.0f} s")
            time.sleep(0.1)
        process.wait()
    return Run(command, modules(dump), None if stopped else process.returncode, log_path.read_text())


def _compiled(dump: Path, function: str, seen: dict) -> bool:
    """`function`'s module is in `dump` and has stopped growing (JAX writes it in one go, but
    the file may be read while it is written)."""
    for f in dump.iterdir():
        m = _FILE.match(f.name)
        if m and m.group(2) == function:
            size = f.stat().st_size
            if size and seen.get(f.name) == size:
                return True
            seen[f.name] = size
    return False


def modules(dump: Path) -> list[Module]:
    found = []
    for f in dump.iterdir():
        m = _FILE.match(f.name)
        if m:
            found.append(Module(int(m.group(1)), m.group(2), f.read_text()))
    return sorted(found, key=lambda x: x.order)


def helper(name: str) -> bool:
    """A module JAX compiles for one eager operation (`jnp.zeros` is `broadcast_in_dim`), not a
    function of the user's."""
    try:
        import jax
        return name.startswith("_") or hasattr(jax.lax, name) or name in _EAGER
    except ImportError:
        return name.startswith("_")


_EAGER = {"convert_element_type", "broadcast_in_dim", "iota", "concatenate", "reshape", "squeeze",
          "expand_dims", "full", "zeros", "ones", "arange", "fn", "<lambda>", "lambda"}


def pairs(reference: Run, candidate: Run, function: str | None):
    """(name, reference module, candidate module) to compare. With `function` (or `REF:CAND`),
    the first module of that name in each run; else every function compiled in both, matched
    by name and then by order; else, when each run compiled exactly one function of its own,
    those two."""
    if function is not None:
        ref_name, _, cand_name = function.partition(":")
        cand_name = cand_name or ref_name
        a = [m for m in reference.modules if m.name == ref_name]
        b = [m for m in candidate.modules if m.name == cand_name]
        missing = [f"{n} in {' '.join(r.command)}" for n, r, ms in ((ref_name, reference, a), (cand_name, candidate, b))
                   if not ms]
        if missing:
            raise LookupError("no jitted function " + ", nor ".join(missing))
        return [(function, a[0], b[0])]
    a = [m for m in reference.modules if not helper(m.name)]
    b = [m for m in candidate.modules if not helper(m.name)]
    common = [n for n in dict.fromkeys(m.name for m in a) if n in {m.name for m in b}]
    if common:
        out = []
        for n in common:
            for x, y in zip([m for m in a if m.name == n], [m for m in b if m.name == n]):
                out.append((n, x, y))
        return out
    if len(a) == 1 and len(b) == 1:
        return [(f"{a[0].name}:{b[0].name}", a[0], b[0])]
    raise LookupError("the two runs compiled no function of the same name; name the pair with "
                      "--fn REF:CAND. Compiled: " + ", ".join(m.name for m in a) + " / " +
                      ", ".join(m.name for m in b))
