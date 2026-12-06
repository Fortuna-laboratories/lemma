#!/usr/bin/env python
"""Compare two `pytest --verify-times=FILE.json` runs.

    python scripts/verify_times.py BASE.json NEW.json [--ratio 1.3] [--floor 0.5]
    python scripts/verify_times.py RUN.json            # one run: the slowest tests

A test regresses when its wall or Bend time grows by more than --ratio and by
more than --floor seconds, or when it makes a different number of Bend checks
(the count does not depend on the machine's load).  Tests that passed in only
one run are listed as not comparable, never as a speedup.  Exits 1 on a
regression.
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
    ap.add_argument("--ratio", type=float, default=1.3, help="slowdown factor that counts (default 1.3)")
    ap.add_argument("--floor", type=float, default=0.5, help="seconds a slowdown must also exceed (default 0.5)")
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
    regressions, faster = [], []
    for name in shared:
        x, y = b[name], n[name]
        why = []
        for key in ("wall_s", "bend_s"):
            old, now = x.get(key, 0.0), y.get(key, 0.0)
            if now > old * a.ratio and now - old > a.floor:
                why.append(f"{key[:-2]} {old:.2f}->{now:.2f} s")
            elif old > now * a.ratio and old - now > a.floor and key == "wall_s":
                faster.append((name, old, now))
        if x.get("bend_calls", 0) != y.get("bend_calls", 0):
            why.append(f"bend checks {x.get('bend_calls', 0)}->{y.get('bend_calls', 0)}")
        if why:
            regressions.append((name, why))

    lost = sorted(b.keys() - n.keys())
    gained = sorted(n.keys() - b.keys())
    tb = sum(b[k]["wall_s"] for k in shared)
    tn = sum(n[k]["wall_s"] for k in shared)
    bb = sum(b[k].get("bend_s", 0) for k in shared)
    bn = sum(n[k].get("bend_s", 0) for k in shared)
    print(f"{len(shared)} tests passed in both: wall {tb:.1f} -> {tn:.1f} s ({tn / max(tb, 1e-9):.2f}x), "
          f"Bend {bb:.1f} -> {bn:.1f} s ({bn / max(bb, 1e-9):.2f}x)")
    for name, why in regressions:
        print(f"SLOWER  {name}: {'; '.join(why)}")
    for name, old, now in faster:
        print(f"faster  {name}: wall {old:.2f}->{now:.2f} s")
    for name in lost:
        print(f"not comparable (passed only in base: {new['tests'].get(name, {}).get('outcome', 'missing')} now)  {name}")
    for name in gained:
        print(f"not comparable (passed only in new)  {name}")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
