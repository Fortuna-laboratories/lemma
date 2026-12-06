"""Per-test verification timings: `pytest --verify-times=FILE.json`.

Off by default.  When on, every test records its wall time and the time spent
in child processes started with `subprocess.run`, grouped by executable
(`bend`, `python`, other).  Every Bend check Lemma makes goes through
`subprocess.run`, so the `bend` column is the time spent in the proof checker;
the rest of the wall time is Lemma's own Python (reading, lowering, emitting
the laws).  Proof caches held in memory are cleared before each test, so a
test's numbers do not depend on which tests ran before it.

Compare two runs with `python scripts/verify_times.py BASE.json NEW.json`.
"""
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import pytest

_KEY = pytest.StashKey[dict]()
_REAL_RUN = subprocess.run
_current: dict | None = None


def _bucket(cmd) -> str:
    argv0 = cmd if isinstance(cmd, (str, bytes, os.PathLike)) else (cmd[0] if cmd else "")
    name = os.path.basename(os.fsdecode(argv0)).split()[0] if argv0 else ""
    if name == "bend":
        return "bend"
    if name.startswith("python"):
        return "python"
    return "other"


def _timed_run(*args, **kwargs):
    cmd = args[0] if args else kwargs.get("args", "")
    start = time.perf_counter()
    try:
        return _REAL_RUN(*args, **kwargs)
    finally:
        if _current is not None:
            kind = _bucket(cmd)
            _current[f"{kind}_s"] = _current.get(f"{kind}_s", 0.0) + time.perf_counter() - start
            _current[f"{kind}_calls"] = _current.get(f"{kind}_calls", 0) + 1


def _clear_proof_caches():
    from lemma import prove, relational_terms
    prove.check_generated.cache_clear()
    relational_terms._normalize_cached.cache_clear()


def _git(*args) -> str:
    try:
        return _REAL_RUN(["git", *args], capture_output=True, text=True, timeout=10,
                         cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        return ""


def _metadata() -> dict:
    from lemma import prove
    bend = prove.bend_binary()
    bend_id = ""
    if bend and os.path.exists(bend):
        st = os.stat(bend)
        bend_id = f"{os.path.realpath(bend)} size={st.st_size} mtime={int(st.st_mtime)}"
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "host": platform.node(),
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "bend": bend_id,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def pytest_addoption(parser):
    parser.addoption("--verify-times", metavar="FILE.json", default=None,
                     help="record per-test wall time and Bend time to FILE.json")


def pytest_configure(config):
    path = config.getoption("--verify-times")
    if path:
        config.stash[_KEY] = {"path": path, "meta": _metadata(), "tests": {}}
        subprocess.run = _timed_run


def pytest_unconfigure(config):
    if _KEY in config.stash:
        subprocess.run = _REAL_RUN


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    global _current
    state = item.config.stash.get(_KEY, None)
    if state is None:
        yield
        return
    _clear_proof_caches()
    record = {"bend_s": 0.0, "bend_calls": 0}
    _current = record
    start = time.perf_counter()
    try:
        yield
    finally:
        record["wall_s"] = time.perf_counter() - start
        _current = None
        state["tests"][item.nodeid] = record


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    state = item.config.stash.get(_KEY, None)
    if state is None:
        return
    report = outcome.get_result()
    entry = state["tests"].setdefault(item.nodeid, {})
    if report.skipped:
        entry["outcome"] = "skipped"
    elif report.failed:
        entry["outcome"] = "failed"
    elif report.when == "call" and "outcome" not in entry:
        entry["outcome"] = "passed"


def pytest_sessionfinish(session):
    state = session.config.stash.get(_KEY, None)
    if state is None:
        return
    tests = state["tests"]
    for entry in tests.values():
        for key, value in list(entry.items()):
            if isinstance(value, float):
                entry[key] = round(value, 4)
    data = {"meta": state["meta"], "tests": dict(sorted(tests.items()))}
    Path(state["path"]).write_text(json.dumps(data, indent=1) + "\n")
    passed = [e for e in tests.values() if e.get("outcome") == "passed"]
    wall = sum(e.get("wall_s", 0) for e in passed)
    bend = sum(e.get("bend_s", 0) for e in passed)
    calls = sum(e.get("bend_calls", 0) for e in passed)
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    if tr:
        tr.write_line(f"verify times -> {state['path']}: {len(passed)} passed tests, "
                      f"{wall:.1f} s wall, {bend:.1f} s in Bend ({calls} checks)")
