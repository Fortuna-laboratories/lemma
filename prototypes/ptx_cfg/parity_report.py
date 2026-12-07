"""Render both compiler modes from measured outcomes; keep probe and corpus totals distinct."""
from collections import Counter
from hashlib import sha256
import re

import cupy
from cupy_backends.cuda.libs import nvrtc
from lemma import clang

GROUPS = ("Shipped candidate/spec pairs", "Other tracked CUDA files", "Saved CUDA tests", "Inline tests", "Runtime")


def pair(a, b):
    return str(a) if a == b else f"{a} / {b}"


def side_by_side(a, b):
    return a if a == b else f"Default {a}<br>Fast {b}"


def code(text):
    return "`" + " ".join(text.split()).replace("|", r"\|").replace("`", "'") + "`"


def reason(r):
    parts = [code(r.reason)] if r.reason else [f"{r.claims} Bend claim" + ("s" if r.claims != 1 else "")]
    if r.cpu_reason and r.cpu_reason != r.reason:
        parts.append("CPU " + code(r.cpu_reason))
    return "<br>".join(parts)


def stage(r, n):
    if r.passed >= n:
        return "pass"
    return "fail" if r.passed == n - 1 else "—"


def rank(counters):
    return sorted(set().union(*counters), key=lambda k: (-sum(c[k] for c in counters), k))


def render(runs, arch, timeout, all_entries):
    corpus = [(c, rs) for c, rs in runs if c.group != "Math probes"]
    probes = {c.name: rs for c, rs in runs if c.group == "Math probes"}
    groups = [(g, [(c, rs) for c, rs in corpus if c.group == g]) for g in GROUPS]
    out = []

    def table(headers, rows):
        out.extend(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"])
        out.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        out.append("")

    def heading(title):
        out.extend([title, ""])

    heading("## Measured coverage")
    version = ".".join(map(str, nvrtc.getVersion()))
    out.extend([f"CuPy {cupy.__version__}, NVRTC {version}, `{arch}`, C++14, "
                f"{timeout} seconds per Bend invocation. Paired values give default math / "
                "`--use_fast_math`. A single value applies to both builds.", ""])
    summary = []
    for group, rows in [*groups, ("All corpus sources", corpus)]:
        if not rows:
            continue
        totals = []
        for mode in range(2):
            outcomes = [rs[mode] for _, rs in rows]
            totals.append([sum(len(r.entries) for r in outcomes),
                           *(sum(r.passed >= n for r in outcomes) for n in (1, 2, 3)),
                           sum(r.cpu != "—" for r in outcomes),
                           sum(r.cpu == "pass" for r in outcomes),
                           sum(r.passed == 4 for r in outcomes)])
        summary.append([group, len(rows), *(pair(a, b) for a, b in zip(*totals))])
    table(("Corpus", "Sources", "Emitted entries", "Compile", "Parse", "Lower", "CPU trials", "CPU matches", "Bend proofs"), summary)

    entry_counts = []
    for i in range(2):
        bodies = [reason for _, rs in corpus for reason in rs[i].entries.values()]
        entry_counts.append(f"{bodies.count(''):,} of {len(bodies):,}")
    out.extend([f"The instruction census decoded and lowered every instruction form in "
                f"**{pair(*entry_counts)}** entry bodies. Module parsing and proof have their own columns above.", ""])
    for mode, i in (("Default", 0), ("Fast", 1)):
        digests = "".join(f"{c.name}\0{rs[i].digest}\n" for c, rs in corpus)
        out.extend([f"{mode} corpus PTX manifest SHA-256 {code(sha256(digests.encode()).hexdigest())}.", ""])

    heading("## Ranked blockers")
    out.extend(["Each unproved corpus source contributes once to the first-blocker table in each mode. "
                "Ranking uses the sum of those two counts. The scorecard retains the underlying diagnostic.", ""])
    counts = [Counter(rs[i].kind for _, rs in corpus if rs[i].passed < 4) for i in range(2)]
    table(("First blocker", "Default sources", "Fast sources"),
          [(k, counts[0][k], counts[1][k]) for k in rank(counts)])

    cpu = [Counter(" ".join(rs[i].cpu_reason.split()) for _, rs in corpus if rs[i].cpu_reason) for i in range(2)]
    if any(cpu):
        table(("Concrete replay refusal", "Default sources", "Fast sources"),
              [(code(k), cpu[0][k], cpu[1][k]) for k in rank(cpu)])

    heading("### Instruction forms")
    out.extend(["The census tries each emitted instruction independently, including instructions after the first "
                "refusal and instructions in multi-entry modules. Source counts count an affected translation unit "
                "once. Site counts count static instruction occurrences. The probe columns include forms seen only "
                "in the isolated math experiment.", ""])
    sites = [sum((rs[i].missing for _, rs in corpus), Counter()) for i in range(2)]
    freq = [Counter(k for _, rs in corpus for k in rs[i].missing) for i in range(2)]
    probed = [Counter(k for rs in probes.values() for k in rs[i].missing) for i in range(2)]
    keys = sorted(set().union(*freq, *probed), key=lambda k: (-sum(f[k] for f in freq), k))
    table(("Refused spelling", "Sources D", "Sources F", "Sites D", "Sites F", "Probes D", "Probes F"),
          [(code(k), freq[0][k], freq[1][k], sites[0][k], sites[1][k], probed[0][k], probed[1][k]) for k in keys])

    if probes:
        heading("### CUDA math intrinsics")
        out.extend(["Call sites count literal CUDA calls outside comments. Each probe compiles a separate "
                    "one-element kernel with independent pointer inputs. The PTX columns list distinct compute "
                    "instructions in emission order, omitting parameter, address-conversion and memory traffic. "
                    "Probes are outside the corpus totals.", ""])
        sources = Counter()
        calls = Counter()
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, probes)) + r")\s*\(")
        for c, _ in corpus:
            used = pattern.findall(clang.strip_comments(c.source))
            sources.update(set(used))
            calls.update(used)
        def compute(r):
            return " ".join(code(op) for op in r.ops if op != "ret" and not op.startswith(("ld.", "st.", "cvta."))) or "—"
        table(("Intrinsic", "Sources", "Call sites", "Default PTX", "Fast PTX", "First refusal or proof"),
              [(code(fn), sources[fn], calls[fn], compute(probes[fn][0]), compute(probes[fn][1]),
                side_by_side(*(reason(r) for r in probes[fn]))) for fn in sorted(probes, key=lambda n: (-sources[n], n))])

    heading("## Source scorecard")
    out.extend(["A dash marks a stage that did not run. The CPU column records one complete concrete launch "
                "and reference comparison for the selected replay cases. The Bend column requires every store "
                "verification condition to return a derived claim. First refusals are shown in execution order "
                "for the proof pipeline, with separate CPU diagnostics when they differ.", ""])
    for group, rows in groups:
        if not rows:
            continue
        heading("### " + group)
        body = []
        for c, (a, b) in rows:
            body.append([code(c.name), pair(len(a.entries), len(b.entries)),
                         *(pair(stage(a, n), stage(b, n)) for n in (1, 2, 3)),
                         pair(a.cpu, b.cpu), pair(stage(a, 4), stage(b, 4)), side_by_side(reason(a), reason(b))])
        table(("Source", "Entries", "Compile", "Parse", "Lower", "CPU", "Bend", "First refusal or proof"), body)

    listing = corpus if all_entries else [(c, rs) for c, rs in corpus
                                          if c.group == GROUPS[0] and any(len(r.entries) > 1 for r in rs)]
    if listing:
        heading("### Entry-level instruction diagnostics")
        out.extend(["All listed entries inherit their source's module verdict. Each cell below gives the first "
                    "instruction refusal observed inside that entry, or `decoded` if every local instruction "
                    "form lowered. Use `--entries` for the listing across the full corpus.", "",
                    "<details><summary>Entry names and first instruction refusals</summary>", ""])
        body = []
        for c, (a, b) in listing:
            for name in dict.fromkeys((*a.entries, *b.entries)):
                notes = [code(r.entries[name]) if r.entries.get(name) else
                         ("decoded" if name in r.entries else "absent") for r in (a, b)]
                body.append([code(c.name), code(name), *notes])
        table(("Source", "CUDA entry", "Default", "Fast"), body)
        out.extend(["</details>", ""])
    return "\n".join(out)
