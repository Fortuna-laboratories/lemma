#!/usr/bin/env python3
"""Classify and audit Tier 1 (untrusted prover) pull requests.

Tier 1 files are strictly outside Lemma's Trusted Computing Base (TCB):
they only search for or emit Bend proof certificates, define proved Bend
lemmas checked by `bend --check-only`, or add false-negative regression
tests and `.cu` fixtures under `tests/false_negatives/`. A bug in Tier 1
cannot introduce a false positive (soundness bug) as long as Bend checks
the unmodified claim from `main` and Tier 1 code cannot monkey-patch the TCB.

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
    "lemma/algebra.py",
    "lemma/autoprove.py",
    "lemma/glue.py",
    "lemma/loop_glue.py",
    "lemma/lower_fusion.py",
    "lemma/lower_glue.py",
    "lemma/normal.py",
    "lemma/recur.py",
    "lemma/sumproof.py",
})

TIER1_BEND_FILES = frozenset({
    "lemma/bend/Lemmas.bend",
    "lemma/bend/LoopLemmas.bend",
    "lemma/bend/LowerLemmas.bend",
})

TIER1_TEST_PREFIX = "tests/false_negatives/"
TIER1_TEST_SUFFIXES = (".py", ".cu")

ALLOWED_PROVER_STDLIB = frozenset({
    "__future__",
    "ast",
    "collections",
    "dataclasses",
    "fractions",
    "functools",
    "itertools",
    "math",
    "os",
    "re",
    "typing",
})

ALLOWED_TEST_STDLIB = ALLOWED_PROVER_STDLIB | frozenset({
    "conftest",
    "examples",
    "numpy",
    "pathlib",
    "pytest",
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
    "lower_claim",
    "lower_fusion",
    "lower_glue",
    "lower_structured",
    "normal",
    "prove",
    "recur",
    "source",
    "sumproof",
})

FORBIDDEN_PROVER_CALLS = frozenset({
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

FORBIDDEN_TEST_CALLS = FORBIDDEN_PROVER_CALLS - {"open"}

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

FORBIDDEN_MONKEYPATCH_METHODS = frozenset({
    "chdir",
    "delattr",
    "delitem",
    "setattr",
    "setitem",
    "syspath_prepend",
})

PROTECTED_ENV_VARS = frozenset({
    "LEMMA_BEND",
    "LEMMA_PROVER_DIR",
})

FORBIDDEN_BEND_TOKENS = re.compile(r"\b(trust|admit|axiom|postulate)\b")


def is_tier1_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if norm in TIER1_PY_FILES or norm in TIER1_BEND_FILES:
        return True
    if norm.startswith(TIER1_TEST_PREFIX) and norm.endswith(TIER1_TEST_SUFFIXES):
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


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_os_environ(node: ast.AST, os_aliases: set[str]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id in os_aliases
    )


def _open_mode_is_writable(call: ast.Call) -> bool:
    mode_node: ast.AST | None = None
    if len(call.args) >= 2:
        mode_node = call.args[1]
    for kw in call.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
    if mode_node is None:
        return False
    mode = _const_str(mode_node)
    if mode is None:
        return True
    return any(ch in mode for ch in ("w", "a", "x", "+"))


def audit_python_file(path: Path, *, is_test: bool) -> list[str]:
    """Static AST audit preventing TCB monkey-patching, unsafe I/O, or dynamic execution."""
    errors: list[str] = []
    rel = path.relative_to(ROOT).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except SyntaxError as exc:
        return [f"{rel}:{exc.lineno}: syntax error: {exc.msg}"]

    allowed_top = ALLOWED_TEST_STDLIB if is_test else ALLOWED_PROVER_STDLIB
    forbidden_calls = FORBIDDEN_TEST_CALLS if is_test else FORBIDDEN_PROVER_CALLS
    imported_modules: set[str] = set()
    os_aliases: set[str] = set()
    monkeypatch_names: set[str] = {"monkeypatch"}

    # First pass: collect imports and monkeypatch variable bindings.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                bound = alias.asname or top
                imported_modules.add(bound)
                if alias.name == "os":
                    os_aliases.add(bound)
                elif top == "os" and not is_test:
                    errors.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
                elif top == "os" and alias.name != "os.path":
                    errors.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
                elif top not in allowed_top and top != "lemma":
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
                if top == "os":
                    if not is_test or node.module != "os.path":
                        errors.append(f"{rel}:{node.lineno}: forbidden import from '{node.module}'")
                elif top == "lemma":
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
        elif is_test and isinstance(node, ast.Assign):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "MonkeyPatch"
            ):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        monkeypatch_names.add(target.id)

    # Second pass: audit calls, attributes, os usage, and monkeypatch usage.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in forbidden_calls:
                    errors.append(f"{rel}:{node.lineno}: forbidden call '{node.func.id}()'")
                elif is_test and node.func.id == "open" and _open_mode_is_writable(node):
                    errors.append(f"{rel}:{node.lineno}: writable open() is forbidden in Tier 1 tests")
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if is_test and node.func.value.id in monkeypatch_names:
                    method = node.func.attr
                    if method in FORBIDDEN_MONKEYPATCH_METHODS:
                        errors.append(
                            f"{rel}:{node.lineno}: monkeypatch.{method}() is forbidden in Tier 1 tests"
                        )
                    elif method in ("setenv", "delenv") and node.args:
                        key = _const_str(node.args[0])
                        if key is None:
                            errors.append(
                                f"{rel}:{node.lineno}: monkeypatch.{method}() requires a literal env var name"
                            )
                        elif key in PROTECTED_ENV_VARS:
                            errors.append(
                                f"{rel}:{node.lineno}: modifying {key} is forbidden in Tier 1 tests"
                            )
                        elif key == "LEMMA_STRICT":
                            if method == "delenv":
                                errors.append(
                                    f"{rel}:{node.lineno}: deleting LEMMA_STRICT is forbidden in Tier 1 tests"
                                )
                            else:
                                val = _const_str(node.args[1]) if len(node.args) >= 2 else None
                                if val != "1":
                                    errors.append(
                                        f"{rel}:{node.lineno}: disabling LEMMA_STRICT is forbidden in Tier 1 tests"
                                    )

        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDERS:
                errors.append(f"{rel}:{node.lineno}: forbidden dunder attribute '{node.attr}'")
            if isinstance(node.ctx, (ast.Store, ast.Del)) and isinstance(node.value, ast.Name):
                if node.value.id in imported_modules:
                    errors.append(
                        f"{rel}:{node.lineno}: mutating imported module '{node.value.id}.{node.attr}' is forbidden"
                    )
            if isinstance(node.value, ast.Name) and node.value.id in os_aliases:
                allowed_os_attrs = {"environ", "path"} if is_test else {"environ"}
                if node.attr not in allowed_os_attrs:
                    errors.append(f"{rel}:{node.lineno}: forbidden os attribute 'os.{node.attr}'")
            if _is_os_environ(node.value, os_aliases) and node.attr != "get":
                errors.append(f"{rel}:{node.lineno}: only os.environ.get() is permitted, not os.environ.{node.attr}")

        elif isinstance(node, ast.Subscript):
            if _is_os_environ(node.value, os_aliases) and isinstance(node.ctx, (ast.Store, ast.Del)):
                errors.append(f"{rel}:{node.lineno}: mutating os.environ is forbidden")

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
        if "@unsafe" in code:
            errors.append(f"{rel}:{lineno}: '@unsafe' is forbidden in Tier 1 lemma files")
        if '"' in code or "'" in code:
            errors.append(f"{rel}:{lineno}: string/foreign-import syntax is forbidden in Tier 1 lemma files")
        if re.search(r"\bdef\s+[Mm]ain\b", code) or re.search(r"\bdo\s", code) or re.search(r"\bIO\b", code):
            errors.append(f"{rel}:{lineno}: main/IO is forbidden in Tier 1 lemma files")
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
                sorted(
                    p.relative_to(ROOT).as_posix()
                    for p in fn_dir.rglob("*")
                    if p.is_file() and p.suffix in TIER1_TEST_SUFFIXES
                )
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
            "Tier 1 prover/lemma changes must include at least one regression test (.py) under "
            f"{TIER1_TEST_PREFIX}"
        )

    for rel in files:
        full = ROOT / rel
        if not full.exists():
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
