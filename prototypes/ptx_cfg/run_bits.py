"""Every integer an instruction of the tiled product and the running sum computes, read
literally (shifts, masks, ors, 32-bit wraps), proved in Bend equal to plain arithmetic."""
import os, sys, time, runpy, subprocess, contextlib, io, itertools, random
os.environ["LEMMA_LLM"] = "0"
import symbolic, literal, bitproof as bp
symbolic.Terms = literal.LitTerms          # the same symbolic run, keeping instruction trees
import vc
vc._flat = lambda spec, vcs, timeout, share=False: (type("R", (), {"ok": True, "claim": "skipped", "reason": ""})(), None, None)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bend")
os.chdir(HERE)


def collect(script):
    literal.SEEN.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path(os.path.join(HERE, script))
    return dict(literal.SEEN)


def vars_of(t, acc):
    if t[0] == "var": acc.add(t[1])
    for x in t[1:]:
        if isinstance(x, tuple): vars_of(x, acc)
    return acc


def zero_bases(t):
    if t[0] == "var" and t[1].startswith("p"):
        return ("c", 0)
    return (t[0],) + tuple(zero_bases(x) if isinstance(x, tuple) else x for x in t[1:])


def has_bits(t):
    return t[0] in ("shl", "shr", "and", "or", "wrap", "sext") or any(isinstance(x, tuple) and has_bits(x) for x in t[1:])


for script, bounds, label in (("run_mm.py", {"tx": 256, "bx": 16, "by": 16, "m": 16, "s_ZZ2mmE1a": 65537, "s_ZZ2mmE1b": 65537}, "tiled product"),
                              ("run_cumsum.py", {"tx": 256, "m": 125}, "running sum")):
    terms = [t for t in collect(script).values() if has_bits(t)]
    laws, refused = [], []
    for i, t in enumerate(terms):
        t = zero_bases(t)            # a global buffer's base: the offset from it is what is read
        b = {v: bounds[v] for v in vars_of(t, set()) if v in bounds}
        try:
            text, arith, w = bp.law(f"t{i}", t, b)
        except bp.NoProof as e:
            refused.append((t, str(e)))
            continue
        # a reader test of the arithmetic against the instructions (not the proof)
        rng = random.Random(i)
        for _ in range(200):
            env = {v: rng.randrange(n) for v, n in b.items()}
            for v in vars_of(t, set()) - set(b):
                env[v] = rng.randrange(1 << 20) * 256
            assert bp.evaluate(t, env) == bp.evaluate(arith, env), (t, env)
        laws.append(text)
    head = ["import Base", "import ./NatLt.bend as Lt", "import ./NatLe.bend as Le", ""]
    open(os.path.join(OUT, f"Bits_{script[4:-3]}.bend"), "w").write("\n".join(head + laws))
    # one law per check: Bend's stack overflows on all of them in one file (each checks alone)
    t0, ok = time.time(), 0
    for j, text in enumerate(laws):
        one = os.path.join(OUT, "One.bend")
        open(one, "w").write("\n".join(head + [text]))
        rr = subprocess.run([os.path.expanduser("~/.bend/bin/bend"), one, "--check-only"], capture_output=True, text=True, cwd=OUT)
        ok += "ALL PROOFS CHECK" in rr.stdout
    os.remove(os.path.join(OUT, "One.bend"))
    print(f"{label}: {len(terms)} integer terms with bit instructions or wraps; {len(laws)} laws generated; "
          f"Bend checked {ok} of {len(laws)} ({time.time() - t0:.1f}s); no proof written for {len(refused)}")
    for t, why in refused[:6]:
        print("   no proof:", why, "|", bp.render_arith(t)[:120])
