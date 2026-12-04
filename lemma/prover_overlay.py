"""Local Tier 1 prover overlay (`.lemma/prover/`).

Calling `propose_proof()` copies Lemma's 9 untrusted Tier 1 files (7 proof-search
Python modules and 2 Bend lemma libraries) into `.lemma/prover/` (or `path` /
`$LEMMA_PROVER_DIR` / `$LEMMA_CACHE/prover`).

Explicit opt-in only:
- Lemma NEVER silently activates a `.lemma/prover/` directory just because one
  exists in the working directory or cache.
- An overlay is active only when explicitly enabled via `LEMMA_PROVER_DIR`, or
  in the current process after calling `propose_proof()`.

Trust boundary:
- Only those 9 Tier 1 files are copied or loaded from the overlay; Tier 2 files
  (`prove.py`, `Kernel.bend`, `Prelude.bend`, `Loop.bend`, `kernels.py`,
  `verify.py`, ...) are never loaded from it.
- However, overlaid Python modules execute in the same Python process as
  `prove.py`, so they could patch trusted code in memory. Local results with
  overlay edits are therefore only as trustworthy as those edits. Results
  verified through a Tier 1 PR in CI are checked against the stock trusted code
  after static auditing by `scripts/check_tier1_pr.py` from `main`.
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
        "Editable Tier 1 files:\n"
        f"{listing}\n"
        "Active for this process; to enable it in future runs, set:\n"
        f"  LEMMA_PROVER_DIR={target}\n"
        "Note: overlaid Python modules run in the same process as prove.py, so local results "
        "with edits are only as trustworthy as those edits (Tier 1 PRs are checked against "
        "stock trusted code in CI).\n"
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

    sync_prover()
    if not _quiet and not os.environ.get("LEMMA_QUIET"):
        print(
            f"lemma: Tier 1 prover overlay ready at {target} "
            f"(active for this process; set LEMMA_PROVER_DIR={target} for future runs).\n"
            "Note: overlaid Python modules run in the same process as prove.py, so local results "
            "with edits are only as trustworthy as those edits.\n"
            "Tip: if you structure your proof/prover edit in a general way (covering a whole "
            "class of algorithms), it could also help the Lemma repo later — completely up to you.",
            file=sys.stderr,
        )
    return target


def reset_prover(*, delete: bool = False) -> None:
    """Deactivate any explicit in-process overlay and restore stock Tier 1 modules.

    If `delete=True`, also removes the active overlay directory from disk.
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
    """Ensure the active Tier 1 Python modules match the active overlay (if opted in).

    No-op when no overlay is active and none was previously loaded.
    Only the 7 allowlisted Tier 1 Python modules are loaded from the overlay;
    any Tier 2 file placed in the overlay directory is ignored.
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


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m lemma.prover_overlay",
        description="Initialize or diff Lemma's local Tier 1 prover overlay (.lemma/prover/).",
    )
    parser.add_argument("--path", default=None, help="Target overlay directory (default: .lemma/prover)")
    parser.add_argument("--overwrite", action="store_true", help="Reset existing overlay files to stock copies")
    parser.add_argument("--diff", action="store_true", help="Print unified diff vs stock Tier 1 files")
    args = parser.parse_args(argv)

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
