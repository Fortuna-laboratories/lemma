#!/usr/bin/env python
"""Compare two `pytest --verify-times=FILE.json` runs.

    python scripts/verify_times.py BASE.json NEW.json [--ratio 1.3] [--floor 0.5]
    python scripts/verify_times.py RUN.json            # one run: the slowest tests

Timing differences above both display thresholds and changes in Bend check count
are listed for review. Only tests that passed in both runs contribute to totals.
"""
import argparse
import json
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def passed(run):
    return {k: v for k, v in run["tests"].items() if v.get("outcome") == "passed"}


def show_one(run, top):
    tests = passed(run)
    rows = sorted(tests.items(), key=lambda kv: -kv[1].get("wall_s", 0))[:top]
    print(f"{'wall s':>8} {'bend s':>8} {'checks':>6}  test")
    for name, e in rows:
        print(f"{e.get('wall_s', 0):8.2f} {e.get('bend_s', 0):8.2f} {e.get('bend_calls', 0):6d}  {name}")
    print(f"{sum(e.get('wall_s', 0) for e in tests.values()):8.2f} "
          f"{sum(e.get('bend_s', 0) for e in tests.values()):8.2f} "
          f"{sum(e.get('bend_calls', 0) for e in tests.values()):6d}  total over {len(tests)} passed tests")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new", nargs="?")
    ap.add_argument("--ratio", type=float, default=1.3, help="timing ratio to display (default 1.3)")
    ap.add_argument("--floor", type=float, default=0.5, help="minimum absolute change in seconds (default 0.5)")
    ap.add_argument("--top", type=int, default=25, help="rows to show for a single run")
    a = ap.parse_args(argv)

    base = load(a.base)
    if a.new is None:
        show_one(base, a.top)
        return 0
    new = load(a.new)

    for key in ("host", "cpus", "bend"):
        if base["meta"].get(key) != new["meta"].get(key):
            print(f"warning: {key} differs: {base['meta'].get(key)!r} vs {new['meta'].get(key)!r}")
    print(f"base {base['meta'].get('commit', '')[:10]}  new {new['meta'].get('commit', '')[:10]}")

    b, n = passed(base), passed(new)
    shared = sorted(b.keys() & n.keys())
    if shared:
        print(f"{len(shared)} tests passed in both runs")
        for label, key in (("Wall time", "wall_s"), ("Time in Bend", "bend_s")):
            old = sum(b[k].get(key, 0) for k in shared)
            now = sum(n[k].get(key, 0) for k in shared)
            percent = f", {(now - old) / old:+.1%}" if old else ""
            print(f"{label}: {old:.1f} -> {now:.1f} s ({now - old:+.1f} s{percent})")
        old_calls = sum(b[k].get("bend_calls", 0) for k in shared)
        new_calls = sum(n[k].get("bend_calls", 0) for k in shared)
        print(f"Bend checks: {old_calls} -> {new_calls} ({new_calls - old_calls:+d})")
    else:
        print("No tests passed in both runs. There is no comparable timing.")

    for name in sorted(shared, key=lambda k: -abs(n[k]["wall_s"] - b[k]["wall_s"])):
        x, y = b[name], n[name]
        checks_changed = x.get("bend_calls", 0) != y.get("bend_calls", 0)
        details = []
        for label, key in (("wall", "wall_s"), ("Bend", "bend_s")):
            old, now = x.get(key, 0), y.get(key, 0)
            significant = max(old, now) > min(old, now) * a.ratio and abs(now - old) > a.floor
            if significant or (checks_changed and key == "wall_s"):
                details.append(f"{label} {old:.2f} -> {now:.2f} s")
        if checks_changed:
            details.append(f"Bend checks {x.get('bend_calls', 0)} -> {y.get('bend_calls', 0)}")
        if details:
            print(f"{name}: {', '.join(details)}")

    lost = sorted(b.keys() - n.keys())
    gained = sorted(n.keys() - b.keys())
    for name in lost:
        print(f"not comparable (passed only in base: {new['tests'].get(name, {}).get('outcome', 'missing')} now)  {name}")
    for name in gained:
        print(f"not comparable (passed only in new)  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
