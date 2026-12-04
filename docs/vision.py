"""Draw docs/vision-light.svg and docs/vision-dark.svg: Lemma code -> LLM -> many kinds of accelerator.
Same look as trust.py and ir_translation.py."""
from html import escape
from pathlib import Path

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
T = {
 "light": dict(text="#1f2328", muted="#59636e", line="#59636e", card=("#f6f8fa", "#d0d7de"), head="#eaeef2",
   kw="#cf222e", fn="#8250df", num="#0550ae", str="#0a3069",
   purple=("#eeedfe", "#6f5bd6"), green=("#dafbe1", "#1a7f37"), grey=("#f6f8fa", "#8c959f"),
   pill_you=("#eaeef2", "#59636e"), pill_now=("#dafbe1", "#1a7f37"), pill_next=("#eaeef2", "#59636e")),
 "dark": dict(text="#e6edf3", muted="#9198a1", line="#9198a1", card=("#161b22", "#30363d"), head="#21262d",
   kw="#ff7b72", fn="#d2a8ff", num="#79c0ff", str="#a5d6ff",
   purple=("#26214a", "#a79cf0"), green=("#12261e", "#3fb950"), grey=("#161b22", "#6e7681"),
   pill_you=("#30363d", "#c9d1d9"), pill_now=("#12261e", "#3fb950"), pill_next=("#30363d", "#9198a1")),
}
W = 890

def code(c):  # list of lines, each a list of (text, colour key or None)
    return [
        [("import", "kw"), (" lemma ", None), ("as", "kw"), (" lm", None)],
        [],
        [("@lm.compile", "fn"), ("(model=", None), ('"ai-lab/model"', "str"), (", effort=", None), ('"high"', "str"), (")", None)],
        [("def", "kw"), (" ", None), ("row_energy", "fn"), ("(x):", None)],
        [("    ", None), ("return", "kw"), (" (x * x).sum(", None), ("1", "num"), (")", None)],
    ]

def t(x, y, s, c, size=12, weight=None, fill=None, anchor="middle", font=SANS):
    w = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="{font}" '
            f'font-size="{size}"{w} fill="{fill or c["text"]}">{escape(s)}</text>')

def pill(cx, y, label, colours):
    fill, fg = colours
    w = 7 * len(label) + 14
    return (f'<rect x="{cx - w/2}" y="{y - 9}" width="{w}" height="18" rx="9" fill="{fill}"/>'
            f'<text x="{cx}" y="{y}" text-anchor="middle" dominant-baseline="central" font-family="{SANS}" '
            f'font-size="11" font-weight="600" fill="{fg}">{escape(label)}</text>')

def draw(c):
    H = 520
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" viewBox="0 0 {W} {H}" role="img">',
           "<title>One Lemma program, any accelerator</title>",
           "<desc>A box of Lemma code points down to an LLM. The LLM writes the kernels, the sharding and the schedule, "
           "and points down to several kinds of accelerator: NVIDIA GPUs, AMD GPUs, TPUs, Apple silicon and multi-GPU clusters. "
           "Each kernel is proved equal to the code before it runs. Only an NVIDIA RTX 5090 is tested today.</desc>",
           f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
           f'<path d="M2 1L8 5L2 9" fill="none" stroke="{c["line"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>']

    # code card
    cw, cx0, cy0 = 440, (W - 440) / 2, 20
    lines = code(c)
    ch = 32 + 24 + 20 * len(lines)
    fill, stroke = c["card"]
    out.append(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" rx="8" fill="{fill}" stroke="{stroke}"/>')
    out.append(f'<path d="M{cx0} {cy0+32}V{cy0+8}a8 8 0 0 1 8-8H{cx0+cw-8}a8 8 0 0 1 8 8V{cy0+32}Z" fill="{c["head"]}" stroke="{stroke}"/>')
    out.append(t(cx0 + 16, cy0 + 16, "Lemma code", c, 13, 600, anchor="start"))
    out.append(pill(cx0 + cw - 34, cy0 + 16, "you", c["pill_you"]))
    for k, ln in enumerate(lines):
        spans = "".join(f'<tspan fill="{c[col]}">{escape(s)}</tspan>' if col else escape(s) for s, col in ln)
        out.append(f'<text xml:space="preserve" x="{cx0 + 16}" y="{cy0 + 56 + 20*k}" dominant-baseline="central" '
                   f'font-family="{MONO}" font-size="12" fill="{c["text"]}">{spans}</text>')

    # arrow to the LLM
    ly0 = cy0 + ch + 56
    out.append(f'<line x1="{W/2}" y1="{cy0 + ch + 6}" x2="{W/2}" y2="{ly0 - 6}" stroke="{c["line"]}" stroke-width="1.5" marker-end="url(#a)"/>')
    out.append(t(W/2 + 12, cy0 + ch + 28, "the spec", c, fill=c["muted"], anchor="start"))

    # LLM box
    lw, lh = 300, 92
    lx0 = (W - lw) / 2
    fill, stroke = c["purple"]
    out.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
    out.append(t(W/2, ly0 + 24, "LLM", c, 12.5, 600, fill=stroke))
    out.append(t(W/2, ly0 + 48, "writes the kernels, the sharding", c))
    out.append(t(W/2, ly0 + 66, "and the schedule for each target", c))

    # accelerators
    accs = [("NVIDIA GPU", "CUDA", True), ("AMD GPU", "HIP", False), ("TPU", "XLA / Pallas", False),
            ("Apple silicon", "Metal", False), ("Many GPUs", "sharded", False)]
    n, aw, ah, gap = len(accs), 150, 84, 17
    ax0 = (W - (n * aw + (n - 1) * gap)) / 2
    ay0 = ly0 + lh + 96
    for k, (name, sub, now) in enumerate(accs):
        x = ax0 + k * (aw + gap)
        mid = x + aw / 2
        # arrow from the bottom of the LLM box, spread along its width
        sx = lx0 + 30 + k * (lw - 60) / (n - 1)
        out.append(f'<line x1="{sx}" y1="{ly0 + lh + 6}" x2="{mid}" y2="{ay0 - 6}" stroke="{c["line"]}" stroke-width="1.5" marker-end="url(#a)"/>')
        fill, stroke = c["green"] if now else c["grey"]
        dash = "" if now else ' stroke-dasharray="5 4"'
        out.append(f'<rect x="{x}" y="{ay0}" width="{aw}" height="{ah}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{dash}/>')
        out.append(t(mid, ay0 + 22, name, c, 12.5, 600, fill=stroke if now else c["text"]))
        out.append(t(mid, ay0 + 42, sub, c, fill=c["muted"]))
        out.append(pill(mid, ay0 + 64, "tested" if now else "planned", c["pill_now"] if now else c["pill_next"]))

    out.append(t(24, ay0 + ah + 34, "Every kernel is proved equal to your code before it runs, on whatever hardware it targets. "
                 "Tested today on one RTX 5090.", c, fill=c["muted"], anchor="start"))
    out.append("</svg>")
    out[0] = out[0].replace("0 0 890 520", f"0 0 {W} {ay0 + ah + 60}")
    return "\n".join(out) + "\n"

if __name__ == "__main__":
    here = Path(__file__).parent
    for name, colours in T.items():
        (here / f"vision-{name}.svg").write_text(draw(colours))
