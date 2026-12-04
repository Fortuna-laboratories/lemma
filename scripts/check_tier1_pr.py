#!/usr/bin/env python3
"""Classify and audit Tier 1 (untrusted prover) pull requests.

Tier 1 files are strictly outside Lemma's Trusted Computing Base (TCB):
they only search for or emit Bend proof certificates, or define proved
Bend lemmas checked by `bend --check-only`, or add false-negative
regression tests. A bug in Tier 1 cannot introduce a false positive
(soundness bug) as long as Bend checks the unmodified claim from `main`
and Tier 1 code cannot monkey-patch the TCB.

Usage:
    python scripts/check_tier1_pr.py --base origin/main
    python scripts/check_tier1_pr.py --check-all-tier1
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TIER1_PY_FILES = frozenset({
    "lemma/autoprove.py",
    "lemma/normal.py",
    "lemma/algebra.py",
    "lemma/sumproof.py",
    "lemma/glue.py",
    "lemma/loop_glue.py",
})

TIER1_BEND_FILES = frozenset({
    "lemma/bend/Lemmas.bend",
    "lemma/bend/LoopLemmas.bend",
})

TIER1_TEST_PREFIX = "tests/false_negatives/"

ALLOWED_PROVER_STDLIB = frozenset({
    "__future__",
    "ast",
    "collections",
    "dataclasses",
    "fractions",
    "functools",
    "itertools",
    "math",
    "re",
    "typing",
})

ALLOWED_TEST_STDLIB = ALLOWED_PROVER_STDLIB | frozenset({
    "pytest",
    "conftest",
})

ALLOWED_LEMMA_MODULES = frozenset({
    "lemma",
    "algebra",
    "autoprove",
    "core",
    "cuda",
    "glue",
    "ipoly",
    "kernels",
    "loop_claim",
    "loop_glue",
    "normal",
    "prove",
    "source",
    "sumproof",
})

FORBIDDEN_CALLS = frozenset({
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "vars",
})

FORBIDDEN_DUNDERS = frozenset({
    "__builtins__",
    "__class__",
    "__code__",
    "__dict__",
    "__globals__",
    "__import__",
    "__loader__",
    "__spec__",
    "__subclasses__",
})

FORBIDDEN_BEND_TOKENS = re.compile(r"\b(trust|admit|axiom|postulate)\b")


def is_tier1_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if norm in TIER1_PY_FILES or norm in TIER1_BEND_FILES:
        return True
    if norm.startswith(TIER1_TEST_PREFIX) and norm.endswith(".py"):
        return True
    return False


def _git_changed_files(base: str) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def audit_python_file(path: Path, *, is_test: bool) -> list[str]:
    """Static AST audit preventing TCB monkey-patching, I/O, or dynamic code execution."""
    errors: list[str] = []
    rel = path.relative_to(ROOT).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno}: syntax error: {exc.msg}"]

    allowed_top = ALLOWED_TEST_STDLIB if is_test else ALLOWED_PROVER_STDLIB
    imported_modules: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                bound = alias.asname or top
                imported_modules.add(bound)
                if top not in allowed_top and top != "lemma":
                    errors.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if is_test:
                    errors.append(f"{rel}:{node.lineno}: relative import not allowed in false_negatives tests")
                else:
                    mod = (node.module or "").split(".", 1)[0]
                    if mod and mod not in ALLOWED_LEMMA_MODULES:
                        errors.append(f"{rel}:{node.lineno}: forbidden relative import '.{node.module}'")
                    for alias in node.names:
                        if not mod and alias.name not in ALLOWED_LEMMA_MODULES:
                            errors.append(f"{rel}:{node.lineno}: forbidden relative import '{alias.name}'")
                        if not mod:
                            imported_modules.add(alias.asname or alias.name)
            else:
                top = (node.module or "").split(".", 1)[0]
                if top == "lemma":
                    parts = (node.module or "").split(".")
                    if len(parts) > 1 and parts[1] not in ALLOWED_LEMMA_MODULES:
                        errors.append(f"{rel}:{node.lineno}: forbidden lemma submodule '{node.module}'")
                    for alias in node.names:
                        if len(parts) == 1 and alias.name not in ALLOWED_LEMMA_MODULES:
                            errors.append(f"{rel}:{node.lineno}: forbidden lemma import '{alias.name}'")
                        if len(parts) == 1:
                            imported_modules.add(alias.asname or alias.name)
                elif top not in allowed_top:
                    errors.append(f"{rel}:{node.lineno}: forbidden import from '{node.module}'")

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                errors.append(f"{rel}:{node.lineno}: forbidden call '{node.func.id}()'")

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDERS:
                errors.append(f"{rel}:{node.lineno}: forbidden dunder attribute '{node.attr}'")
            if isinstance(node.ctx, (ast.Store, ast.Del)) and isinstance(node.value, ast.Name):
                if node.value.id in imported_modules:
                    errors.append(
                        f"{rel}:{node.lineno}: mutating imported module '{node.value.id}.{node.attr}' is forbidden"
                    )

        elif isinstance(node, ast.FunctionDef) and is_test:
            arg_names = [a.arg for a in node.args.args + node.args.kwonlyargs]
            if "monkeypatch" in arg_names:
                errors.append(f"{rel}:{node.lineno}: fixture 'monkeypatch' is forbidden in Tier 1 tests")

    return errors


def _bend_binary() -> str | None:
    env = os.environ.get("LEMMA_BEND")
    if env and Path(env).is_file():
        return env
    for candidate in (
        Path.home() / ".bend" / "bin" / "bend",
        Path("/usr/local/bin/bend"),
    ):
        if candidate.is_file():
            return str(candidate)
    import shutil
    return shutil.which("bend")


def audit_bend_file(path: Path) -> list[str]:
    """Verify a Tier 1 Bend lemma file has no axioms/holes and passes `bend --check-only`."""
    errors: list[str] = []
    rel = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8")

    for lineno, raw in enumerate(text.splitlines(), 1):
        code = raw.split("#", 1)[0]
        if "?" in code:
            errors.append(f"{rel}:{lineno}: Bend hole '?' is forbidden in Tier 1 lemma files")
        match = FORBIDDEN_BEND_TOKENS.search(code)
        if match:
            errors.append(f"{rel}:{lineno}: forbidden Bend keyword '{match.group(1)}'")

    bend = _bend_binary()
    if bend is None:
        errors.append(f"{rel}: 'bend' binary not found; cannot check Tier 1 Bend file")
        return errors

    proc = subprocess.run(
        [bend, path.name, "--check-only"],
        cwd=path.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-10:]
        errors.append(f"{rel}: `bend --check-only` failed:\n" + "\n".join(detail))

    return errors


def _write_github_output(path: str, values: dict[str, str]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        for k, v in values.items():
            fh.write(f"{k}={v}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base", help="Git base ref to diff against (e.g. origin/main)")
    group.add_argument("--files", nargs="+", help="Explicit list of repo-relative file paths")
    group.add_argument("--check-all-tier1", action="store_true", help="Audit all existing Tier 1 files")
    parser.add_argument("--root", default="", help="Repository root directory (default: repo containing script or cwd)")
    parser.add_argument("--allow-no-test", action="store_true", help="Do not require a tests/false_negatives/ change")
    parser.add_argument("--github-output", default="", help="Path to $GITHUB_OUTPUT file")
    args = parser.parse_args(argv)

    global ROOT
    if args.root:
        ROOT = Path(args.root).resolve()
    elif not (ROOT / ".git").exists() and (Path.cwd() / ".git").exists():
        ROOT = Path.cwd().resolve()

    if args.check_all_tier1:
        files = sorted(TIER1_PY_FILES | TIER1_BEND_FILES)
        fn_dir = ROOT / TIER1_TEST_PREFIX
        if fn_dir.is_dir():
            files.extend(
                sorted(p.relative_to(ROOT).as_posix() for p in fn_dir.rglob("*.py"))
            )
    elif args.base:
        files = _git_changed_files(args.base)
    else:
        files = [f.replace("\\", "/") for f in args.files]

    if not files:
        print("No changed files detected.")
        if args.github_output:
            _write_github_output(args.github_output, {"tier": "2", "tier1_eligible": "false"})
        return 0

    tier2_files = [f for f in files if not is_tier1_path(f)]
    if tier2_files:
        print("Classification: TIER 2 (touches Trusted Computing Base or non-Tier-1 files)")
        for f in tier2_files:
            print(f"  [tier-2] {f}")
        if args.github_output:
            _write_github_output(args.github_output, {"tier": "2", "tier1_eligible": "false"})
        return 0

    print("Classification: TIER 1 (untrusted prover / Bend lemmas / false-negative tests only)")
    errors: list[str] = []

    touched_prover = [f for f in files if f in TIER1_PY_FILES or f in TIER1_BEND_FILES]
    touched_tests = [f for f in files if f.startswith(TIER1_TEST_PREFIX) and f.endswith(".py")]

    if touched_prover and not touched_tests and not args.allow_no_test and not args.check_all_tier1:
        errors.append(
            "Tier 1 prover/lemma changes must include at least one regression test under "
            f"{TIER1_TEST_PREFIX}"
        )

    for rel in files:
        full = ROOT / rel
        if not full.exists():
            # Deleted file in Tier 1
            if rel in TIER1_PY_FILES or rel in TIER1_BEND_FILES:
                errors.append(f"{rel}: deleting core Tier 1 module is not allowed in Tier 1 fast-track")
            continue
        if rel.endswith(".py"):
            errors.extend(audit_python_file(full, is_test=rel.startswith(TIER1_TEST_PREFIX)))
        elif rel.endswith(".bend"):
            errors.extend(audit_bend_file(full))

    if errors:
        print("Tier 1 audit FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        if args.github_output:
            _write_github_output(args.github_output, {"tier": "1", "tier1_eligible": "false"})
        return 1

    print(f"Tier 1 audit PASSED ({len(files)} file(s) checked).")
    if args.github_output:
        _write_github_output(args.github_output, {"tier": "1", "tier1_eligible": "true"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
