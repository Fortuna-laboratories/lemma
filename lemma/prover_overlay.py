"""Subprocess-isolated local Tier 1 prover overlay (`.lemma/prover/`).

Calling `propose_proof()` copies Lemma's 9 untrusted Tier 1 files (7 proof-search
Python modules and 2 Bend lemma libraries) into `.lemma/prover/` (or `path` /
`$LEMMA_PROVER_DIR` / `$LEMMA_CACHE/prover`).

Explicit opt-in only:
- Lemma NEVER silently activates a `.lemma/prover/` directory just because one
  exists in the working directory or cache.
- An overlay is active only when explicitly enabled via `LEMMA_PROVER_DIR`, or
  in the current process after calling `propose_proof()`.

Process-isolated soundness boundary:
- The parent process NEVER imports or executes `.lemma/prover/*.py`.
- Instead, when an overlay is active, Lemma spawns a disposable child subprocess
  that loads ONLY those 7 Tier 1 Python modules and returns plain text
  (`LAWS.bend`, `PROOF.bend`, `GLUE.bend`) over JSON.
- The trusted parent process builds `CLAIM.bend` itself from the untouched
  `(spec, cand)`, screens every returned Bend file and overlaid lemma library,
  supplies stock `Prelude.bend` / `Kernel.bend` / `Loop.bend`, and invokes Bend
  itself. An edit in `.lemma/prover/` cannot patch `prove.py` in memory or cause
  a false positive.
"""
from __future__ import annotations

import contextlib
import difflib
import importlib.util
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

LEMMA_DIR = Path(__file__).resolve().parent

TIER1_PY_MODULES: tuple[str, ...] = (
    "algebra",
    "sumproof",
    "recur",
    "normal",
    "autoprove",
    "glue",
    "loop_glue",
)

TIER1_BEND_LIBRARIES: tuple[str, ...] = (
    "Lemmas.bend",
    "LoopLemmas.bend",
)

_FORBIDDEN_BEND = re.compile(r"\b(trust|admit|axiom|postulate)\b")

# Explicit in-process opt-in set only when `propose_proof()` is called.
_ACTIVE_OVERRIDE: Path | None = None


def default_prover_dir() -> Path:
    """Default target directory when initializing a new overlay via `propose_proof()`."""
    if _ACTIVE_OVERRIDE is not None:
        return _ACTIVE_OVERRIDE
    env_dir = os.environ.get("LEMMA_PROVER_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cache = os.environ.get("LEMMA_CACHE")
    if cache:
        return Path(cache).expanduser().resolve() / "prover"
    return Path.cwd().resolve() / ".lemma" / "prover"


def prover_dir() -> Path | None:
    """Return the active Tier 1 overlay directory if explicitly enabled, else None.

    An overlay is never picked up silently from the working directory or cache:
    it is active only after an explicit `propose_proof()` call in this process
    or when `LEMMA_PROVER_DIR` is set in the environment.
    """
    if _ACTIVE_OVERRIDE is not None:
        return _ACTIVE_OVERRIDE if _ACTIVE_OVERRIDE.is_dir() else None
    env_dir = os.environ.get("LEMMA_PROVER_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser().resolve()
        return candidate if candidate.is_dir() else None
    return None


def propose_proof_message(target: Path) -> str:
    """Guidance shown when `.lemma/prover/` is initialized."""
    files = [str(target / f"{m}.py") for m in TIER1_PY_MODULES] + [
        str(target / "bend" / b) for b in TIER1_BEND_LIBRARIES
    ]
    listing = "\n".join(f"  {p}" for p in files)
    return (
        f"Tier 1 prover overlay ready at: {target}\n"
        "Editable Tier 1 files (run in an isolated subprocess; parent TCB generates CLAIM.bend and runs Bend):\n"
        f"{listing}\n"
        "Active for this process; to enable it in future runs, set:\n"
        f"  LEMMA_PROVER_DIR={target}\n"
        "Tip: if you structure your proof/prover edit in a general way (covering a whole "
        "class of algorithms), it could also help the Lemma repo later — completely up to you."
    )


def propose_proof(path: str | os.PathLike | None = None, *, overwrite: bool = False,
                  _quiet: bool = False) -> Path:
    """Materialize the 9 Tier 1 prover files in `.lemma/prover/` (or `path`) and activate
    them for the current process.

    Existing files in the overlay are kept unless `overwrite=True`. Future
    processes will not load the overlay silently; opt in explicitly via
    `LEMMA_PROVER_DIR=<path>`.
    """
    global _ACTIVE_OVERRIDE
    if path is not None:
        target = Path(path).expanduser().resolve()
    else:
        target = default_prover_dir()
    _ACTIVE_OVERRIDE = target

    (target / "bend").mkdir(parents=True, exist_ok=True)
    for mod in TIER1_PY_MODULES:
        src = LEMMA_DIR / f"{mod}.py"
        dst = target / f"{mod}.py"
        if overwrite or not dst.exists():
            shutil.copy2(src, dst)
    for lib in TIER1_BEND_LIBRARIES:
        src = LEMMA_DIR / "bend" / lib
        dst = target / "bend" / lib
        if overwrite or not dst.exists():
            shutil.copy2(src, dst)

    if not _quiet and not os.environ.get("LEMMA_QUIET"):
        print(
            f"lemma: Tier 1 prover overlay ready at {target} "
            f"(isolated subprocess; set LEMMA_PROVER_DIR={target} for future runs).\n"
            "Tip: if you structure your proof/prover edit in a general way (covering a whole "
            "class of algorithms), it could also help the Lemma repo later — completely up to you.",
            file=sys.stderr,
        )
    return target


def reset_prover(*, delete: bool = False) -> None:
    """Deactivate any explicit in-process overlay.

    If `delete=True`, also removes the active overlay directory from disk.
    """
    global _ACTIVE_OVERRIDE
    current = prover_dir()
    if delete and current is not None and current.is_dir():
        shutil.rmtree(current)
    _ACTIVE_OVERRIDE = None


def state_key() -> tuple | None:
    """Hashable snapshot of the active overlay (for proof-cache invalidation)."""
    overlay = prover_dir()
    if overlay is None:
        return None
    py_items = []
    for mod in TIER1_PY_MODULES:
        p = overlay / f"{mod}.py"
        if p.is_file():
            st = p.stat()
            py_items.append((mod, st.st_mtime_ns, st.st_size))
    bend_items = []
    for lib in TIER1_BEND_LIBRARIES:
        p = overlay / "bend" / lib
        if p.is_file():
            st = p.stat()
            bend_items.append((lib, st.st_mtime_ns, st.st_size))
    return (str(overlay), tuple(py_items), tuple(bend_items))


def screen_bend_library(text: str, name: str) -> str | None:
    """Refuse an overlaid Bend lemma library that tries to sneak holes, axioms, or IO."""
    code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    if "?" in code:
        return f"overlay {name} contains an open Bend hole (`?`)"
    if "@unsafe" in code:
        return f"overlay {name} uses `@unsafe`"
    if '"' in code or "'" in code:
        return f"overlay {name} contains string or foreign-import syntax"
    if re.search(r"\bdef\s+[Mm]ain\b", code) or re.search(r"\bdo\s", code) or re.search(r"\bIO\b", code):
        return f"overlay {name} defines main or uses IO"
    m = _FORBIDDEN_BEND.search(code)
    if m:
        return f"overlay {name} contains forbidden keyword `{m.group(1)}`"
    return None


def bend_library_path(name: str) -> Path:
    """Return the path for a Bend library file.

    Only Tier 1 lemma libraries (`Lemmas.bend`, `LoopLemmas.bend`) may come
    from an active overlay. Tier 2 libraries (`Kernel.bend`, `Prelude.bend`,
    `Loop.bend`, ...) always come from the installed package.
    """
    stock = LEMMA_DIR / "bend" / name
    if name not in TIER1_BEND_LIBRARIES:
        return stock
    overlay = prover_dir()
    if overlay is None:
        return stock
    candidate = overlay / "bend" / name
    if not candidate.is_file():
        return stock
    bad = screen_bend_library(candidate.read_text(encoding="utf-8"), name)
    if bad:
        raise ValueError(bad)
    return candidate


def prover_diff(path: str | os.PathLike | None = None) -> str:
    """Return a unified diff between stock Tier 1 files and the overlay, ready for a Tier 1 PR."""
    overlay = Path(path).expanduser().resolve() if path is not None else prover_dir()
    if overlay is None or not overlay.is_dir():
        return ""
    chunks: list[str] = []
    rel_files = [f"{m}.py" for m in TIER1_PY_MODULES] + [f"bend/{b}" for b in TIER1_BEND_LIBRARIES]
    for rel in rel_files:
        stock_file = LEMMA_DIR / rel
        over_file = overlay / rel
        if not over_file.is_file():
            continue
        a = stock_file.read_text(encoding="utf-8").splitlines(keepends=True)
        b = over_file.read_text(encoding="utf-8").splitlines(keepends=True)
        diff = list(difflib.unified_diff(a, b, fromfile=f"a/lemma/{rel}", tofile=f"b/lemma/{rel}"))
        if diff:
            chunks.append("".join(diff))
    return "".join(chunks)


def has_local_edits(path: str | os.PathLike | None = None) -> bool:
    """Return True if an active Tier 1 overlay has edits relative to stock Lemma."""
    return bool(prover_diff(path))


# --------------------------------------------------------------------------
# Subprocess isolation: untrusted overlay Python NEVER loads in the parent
# --------------------------------------------------------------------------


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("LEMMA_PROVER_DIR", None)
    pkg_root = str(LEMMA_DIR.parent)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing}" if existing else pkg_root
    return env


def _invoke_worker(flag: str, overlay: Path, payload: bytes, timeout: float) -> dict:
    cmd = [sys.executable, "-m", "lemma.prover_overlay", flag, "--overlay", str(overlay)]
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            timeout=max(1.0, float(timeout)),
            env=_child_env(),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "overlay prover timed out"}
    except OSError as e:
        return {"ok": False, "reason": f"could not start overlay prover: {e}"}
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        return {"ok": False, "reason": f"overlay prover failed: {tail}"}
    try:
        data = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        return {"ok": False, "reason": f"overlay prover returned invalid JSON: {e}"}
    if not isinstance(data, dict):
        return {"ok": False, "reason": "overlay prover returned non-object payload"}
    return data


def run_flat_prover(overlay: Path, spec, cand, *, cuts: bool, timeout: float,
                    proof: str | None = None, bounded: bool = True, reference_blocks: bool = True,
                    aligned: dict[str, str] | None = None) -> dict:
    """Run Tier 1 flat proof synthesis (or glue for a replay proof) in an isolated child.

    The parent receives ONLY plain JSON strings (`laws_text`, `proof_text`, `glue_text`)
    and verifies them against its own `CLAIM.bend` using Bend. `aligned` is the
    candidate-to-spec tensor mapping the parent already found, so the child need not
    walk the programs again.
    """
    payload = pickle.dumps((spec, cand, bool(cuts), proof, bool(bounded), bool(reference_blocks),
                            dict(aligned or {})),
                           protocol=pickle.HIGHEST_PROTOCOL)
    return _invoke_worker("--worker-flat", overlay, payload, timeout)


def run_row_loop_prover(overlay: Path, stated, hints, *, timeout: float) -> dict:
    """Run Tier 1 `loop_glue.derive` in an isolated child process."""
    payload = pickle.dumps((stated, hints), protocol=pickle.HIGHEST_PROTOCOL)
    return _invoke_worker("--worker-row-loop", overlay, payload, timeout)


def _load_overlay_modules_in_worker(overlay: Path) -> None:
    """Load ONLY the 7 Tier 1 Python modules inside the disposable worker subprocess."""
    pkg = sys.modules.get("lemma")
    for mod_name in TIER1_PY_MODULES:
        src = overlay / f"{mod_name}.py"
        if not src.is_file():
            src = LEMMA_DIR / f"{mod_name}.py"
        full_name = f"lemma.{mod_name}"
        spec = importlib.util.spec_from_file_location(full_name, src)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {full_name} from {src}")
        module = importlib.util.module_from_spec(spec)
        module.__package__ = "lemma"
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
        if pkg is not None:
            setattr(pkg, mod_name, module)


def _worker_flat(overlay: Path) -> int:
    spec, cand, cuts, proof, bounded, reference_blocks, aligned = pickle.loads(sys.stdin.buffer.read())
    # Redirect any accidental prints from user edits in `.lemma/prover/` to stderr
    # so stdout remains strictly clean JSON.
    with contextlib.redirect_stdout(sys.stderr):
        from . import prove
        _load_overlay_modules_in_worker(overlay)
        from . import autoprove, glue

        try:
            l = prove._laws(spec, cand, cuts=cuts, bounded=bounded, reference_blocks=reference_blocks,
                            aligned=aligned or None)
        except Exception as e:
            out = {"ok": False, "reason": str(e)}
        else:
            meta = {
                "laws_text": l.text,
                "names": list(l.names),
                "identical": list(l.identical),
                "params": list(l.params),
                "vars": {k: list(v) for k, v in l.vars.items()},
                "bounds": {k: [[a, b] for a, b in v] for k, v in l.bounds.items()},
                "binders": {k: list(v) for k, v in l.binders.items()},
                "proof_header": l.proof_header,
                "reference_blocks_added": l.reference_blocks_added,
            }
            try:
                stated = prove._claim(spec, cand)
                if proof is not None:
                    proof_text = proof
                elif l.names:
                    proof_text = l.proof_header + autoprove.synthesize(spec, cand, l, cuts=cuts)
                else:
                    proof_text = ""
                glue_text = glue.flat(spec, cand, l, stated, cuts=cuts)
                out = {"ok": True, **meta, "proof_text": proof_text, "glue_text": glue_text}
            except Exception as e:
                out = {"ok": False, "reason": str(e), **meta}
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()
    return 0


def _worker_row_loop(overlay: Path) -> int:
    stated, hints = pickle.loads(sys.stdin.buffer.read())
    with contextlib.redirect_stdout(sys.stderr):
        from . import prove
        _load_overlay_modules_in_worker(overlay)
        from . import loop_glue

        try:
            glue_text = prove.ROW_MARK + loop_glue.derive(stated, hints)
            out = {"ok": True, "glue_text": glue_text}
        except Exception as e:
            out = {"ok": False, "reason": str(e)}
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()
    return 0


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m lemma.prover_overlay",
        description="Initialize or diff Lemma's local Tier 1 prover overlay (.lemma/prover/).",
    )
    parser.add_argument("--path", default=None, help="Target overlay directory (default: .lemma/prover)")
    parser.add_argument("--overwrite", action="store_true", help="Reset existing overlay files to stock copies")
    parser.add_argument("--diff", action="store_true", help="Print unified diff vs stock Tier 1 files")
    parser.add_argument("--worker-flat", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-row-loop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--overlay", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker_flat:
        return _worker_flat(Path(args.overlay).resolve())
    if args.worker_row_loop:
        return _worker_row_loop(Path(args.overlay).resolve())

    if args.diff:
        diff_target = args.path or prover_dir() or default_prover_dir()
        out = prover_diff(diff_target)
        if out:
            print(out, end="")
        return 0

    target = propose_proof(args.path, overwrite=args.overwrite, _quiet=True)
    print(propose_proof_message(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
