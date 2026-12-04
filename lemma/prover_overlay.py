"""Local Tier 1 prover overlay (`.lemma/prover/`).

Calling `propose_proof()` copies Lemma's untrusted Tier 1 proof-search files
and Bend lemma libraries into `.lemma/prover/` (or `$LEMMA_PROVER_DIR` /
`$LEMMA_CACHE/prover`). Once that directory exists, Lemma automatically loads
ONLY those 9 Tier 1 files from the overlay — hot-reloading whenever they are
edited — while keeping every Tier 2 (TCB) file (`prove.py`, `Kernel.bend`,
`Prelude.bend`, `Loop.bend`, `kernels.py`, `verify.py`, ...) strictly from the
installed `lemma` package.

Because Bend checks every emitted certificate against the untouched TCB claim,
a coding agent can freely edit `.lemma/prover/` to resolve false negatives
without touching `.venv` or risking soundness.
"""
from __future__ import annotations

import difflib
import importlib.util
import os
import re
import shutil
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

# In-process state so tests and interactive sessions can activate/reset an overlay
# cleanly and hot-reload when any file's mtime or size changes.
_ACTIVE_OVERRIDE: Path | None = None
_LOADED_STATE: tuple[Path, dict[str, tuple[int, int]]] | None = None
_STOCK_MODULES: dict[str, object] = {}


def default_prover_dir() -> Path:
    """Where `.lemma/prover/` lives by default for this process."""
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
    """Return the active Tier 1 overlay directory if it exists, else None."""
    candidate = default_prover_dir()
    return candidate if candidate.is_dir() else None


def propose_proof_message(target: Path) -> str:
    """Guidance shown when `.lemma/prover/` is initialized."""
    files = [str(target / f"{m}.py") for m in TIER1_PY_MODULES] + [
        str(target / "bend" / b) for b in TIER1_BEND_LIBRARIES
    ]
    listing = "\n".join(f"  {p}" for p in files)
    return (
        f"Tier 1 prover overlay ready at: {target}\n"
        "Editable Tier 1 files (TCB remains locked to installed lemma):\n"
        f"{listing}\n"
        "Edits to these files hot-reload automatically on the next check.\n"
        "Tip: if you structure your proof/prover edit in a general way (covering a whole "
        "class of algorithms), it could also help the Lemma repo later — completely up to you."
    )


def propose_proof(path: str | os.PathLike | None = None, *, overwrite: bool = False,
                  _quiet: bool = False) -> Path:
    """Materialize the Tier 1 prover files in `.lemma/prover/` (or `path`).

    Only the 9 untrusted Tier 1 files are copied; Tier 2 (TCB) files are never
    copied or loaded from the overlay. Existing files in the overlay are kept
    unless `overwrite=True`. From this point on, Lemma uses this directory as
    the reference Tier 1 prover and hot-reloads edits automatically.
    """
    global _ACTIVE_OVERRIDE
    if path is not None:
        target = Path(path).expanduser().resolve()
        _ACTIVE_OVERRIDE = target
    else:
        target = default_prover_dir()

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

    sync_prover()
    if not _quiet and not os.environ.get("LEMMA_QUIET"):
        print(
            f"lemma: Tier 1 prover overlay ready at {target} (TCB remains locked).\n"
            "Tip: if you structure your proof/prover edit in a general way (covering a whole "
            "class of algorithms), it could also help the Lemma repo later — completely up to you.",
            file=sys.stderr,
        )
    return target


def reset_prover(*, delete: bool = False) -> None:
    """Deactivate any explicit overlay override and restore stock Tier 1 modules.

    If `delete=True`, also removes the overlay directory from disk.
    """
    global _ACTIVE_OVERRIDE
    current = prover_dir()
    if delete and current is not None and current.is_dir():
        shutil.rmtree(current)
    _ACTIVE_OVERRIDE = None
    _restore_stock_modules()


def _snapshot(overlay: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for mod in TIER1_PY_MODULES:
        p = overlay / f"{mod}.py"
        if p.is_file():
            st = p.stat()
            snap[mod] = (st.st_mtime_ns, st.st_size)
    return snap


def state_key() -> tuple | None:
    """Hashable snapshot of the active overlay (for proof-cache invalidation)."""
    overlay = prover_dir()
    if overlay is None:
        return None
    py_items = tuple(sorted(_snapshot(overlay).items()))
    bend_items = []
    for lib in TIER1_BEND_LIBRARIES:
        p = overlay / "bend" / lib
        if p.is_file():
            st = p.stat()
            bend_items.append((lib, st.st_mtime_ns, st.st_size))
    return (str(overlay), py_items, tuple(bend_items))


def _load_module_from(mod_name: str, file_path: Path):
    full_name = f"lemma.{mod_name}"
    spec = importlib.util.spec_from_file_location(full_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {full_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "lemma"
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    pkg = sys.modules.get("lemma")
    if pkg is not None:
        setattr(pkg, mod_name, module)
    return module


def _restore_stock_modules() -> None:
    global _LOADED_STATE
    if _LOADED_STATE is None:
        return
    _LOADED_STATE = None
    pkg = sys.modules.get("lemma")
    for mod in TIER1_PY_MODULES:
        full_name = f"lemma.{mod}"
        if mod in _STOCK_MODULES:
            orig = _STOCK_MODULES[mod]
            sys.modules[full_name] = orig
            if pkg is not None:
                setattr(pkg, mod, orig)
        elif full_name in sys.modules:
            del sys.modules[full_name]
            if pkg is not None and hasattr(pkg, mod):
                delattr(pkg, mod)


def sync_prover() -> Path | None:
    """Ensure the active Tier 1 Python modules match `.lemma/prover/` (if present).

    No-op when no overlay directory exists and none was previously loaded.
    Only the 7 allowlisted Tier 1 Python modules are ever loaded from the
    overlay; any Tier 2 file placed in `.lemma/prover/` is ignored.
    """
    global _LOADED_STATE
    overlay = prover_dir()
    if overlay is None:
        _restore_stock_modules()
        return None

    snap = _snapshot(overlay)
    if not snap:
        _restore_stock_modules()
        return overlay

    if _LOADED_STATE is not None and _LOADED_STATE == (overlay, snap):
        return overlay

    # Remember the original stock module objects before the first overlay swap
    # so restoring preserves module object identity for existing imports.
    if _LOADED_STATE is None:
        for mod in TIER1_PY_MODULES:
            full_name = f"lemma.{mod}"
            if mod not in _STOCK_MODULES and full_name in sys.modules:
                _STOCK_MODULES[mod] = sys.modules[full_name]

    # Load all 7 Tier 1 modules in dependency order so cross-imports
    # (e.g. `from . import algebra, normal, recur, sumproof`) bind consistently.
    for mod in TIER1_PY_MODULES:
        src = overlay / f"{mod}.py"
        if not src.is_file():
            src = LEMMA_DIR / f"{mod}.py"
        _load_module_from(mod, src)

    _LOADED_STATE = (overlay, snap)
    return overlay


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
    from `.lemma/prover/bend/`. Trusted TCB libraries (`Kernel.bend`,
    `Prelude.bend`, `Loop.bend`, ...) ALWAYS come from the installed package.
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


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m lemma.prover_overlay",
        description="Initialize, inspect, or reset Lemma's local Tier 1 prover overlay (.lemma/prover/).",
    )
    parser.add_argument("--path", default=None, help="Target overlay directory (default: .lemma/prover)")
    parser.add_argument("--overwrite", action="store_true", help="Reset existing overlay files to stock copies")
    parser.add_argument("--diff", action="store_true", help="Print unified diff vs stock Tier 1 files")
    args = parser.parse_args(argv)

    if args.diff:
        out = prover_diff(args.path)
        if out:
            print(out, end="")
        return 0

    target = propose_proof(args.path, overwrite=args.overwrite, _quiet=True)
    print(propose_proof_message(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
