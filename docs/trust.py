"""Draw docs/trust-light.svg and docs/trust-dark.svg, the "what is proved and what is trusted" README diagram.
Reuses the fonts of pipeline.py."""
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p
SANS = p.SANS
T = {
 "light": dict(text="#1f2328", muted="#59636e", line="#59636e",
   green=("#dafbe1", "#1a7f37"), amber=("#fff8c5", "#9a6700"), purple=("#eeedfe", "#6f5bd6"), grey=("#eaeef2", "#8c959f")),
 "dark": dict(text="#e6edf3", muted="#9198a1", line="#9198a1",
   green=("#12261e", "#3fb950"), amber=("#3d2f00", "#d29922"), purple=("#26214a", "#a79cf0"), grey=("#21262d", "#6e7681")),
}
BOXES = [  # (kind, title, lines, width)
 ("grey",   "Your Lemma code", ["assumed correct", "(generated gradients", "are spot-checked)"], 125),
 ("amber",  "Tracer + lowering", ["builds the IR", "trusted"], 125),
 ("green",  "Bend proof", ["spec IR = CUDA IR", "over real numbers,", "not float32"], 150),
 ("amber",  "clang + lifter", ["reads the CUDA", "trusted"], 125),
 ("purple", "CUDA kernel", ["written by the LLM,", "not trusted,", "only checked"], 125),
 ("amber",  "NVRTC + GPU", ["driver, hardware", "trusted"], 125),
]
ARROWS = ["r", "r", "l", "l", "r"]   # between consecutive boxes
def draw(c):
    gap, x0, y0, h = 17, 24, 56, 108
    W = 890
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" viewBox="0 0 {W} 250" role="img">',
      "<title>What is proved and what is trusted</title>",
      "<desc>Six boxes in a row. Your Lemma code is assumed correct. The tracer and lowering are trusted. The Bend proof is the only proved step. The clang and lifter reading of the CUDA is trusted. The CUDA kernel is written by the LLM and only checked. NVRTC, driver and GPU are trusted.</desc>",
      f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="{c["line"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>',
      f'<text x="{x0}" y="24" font-family="{SANS}" font-size="13" font-weight="600" fill="{c["text"]}">What is proved, and what is trusted</text>']
    x = x0; xs = []
    for kind, title, lines, w in BOXES:
        fill, stroke = c[kind]
        xs.append((x, w))
        sw = 2.5 if kind == "green" else 1.5
        parts.append(f'<rect x="{x}" y="{y0}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(f'<text x="{x + w/2}" y="{y0 + 24}" text-anchor="middle" font-family="{SANS}" font-size="12.5" font-weight="600" fill="{c['muted'] if kind == 'grey' else stroke}">{escape(title)}</text>')
        for k, ln in enumerate(lines):
            parts.append(f'<text x="{x + w/2}" y="{y0 + 48 + 18*k}" text-anchor="middle" font-family="{SANS}" font-size="12" fill="{c["text"]}">{escape(ln)}</text>')
        x += w + gap
    for k, d in enumerate(ARROWS):
        (xa, wa), (xb, wb) = xs[k], xs[k+1]
        a, b = xa + wa + 3, xb - 3
        y = y0 + h/2
        x1, x2 = (a, b) if d == "r" else (b, a)
        parts.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c["line"]}" stroke-width="1.5" marker-end="url(#a)"/>')
    # legend
    items = [("green", "Proved by Bend"), ("amber", "Trusted code and tools"), ("purple", "Written by the LLM, checked"), ("grey", "Assumed")]
    lx, ly = x0, 196
    for kind, label in items:
        fill, stroke = c[kind]
        parts.append(f'<rect x="{lx}" y="{ly - 7}" width="14" height="14" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        parts.append(f'<text x="{lx + 22}" y="{ly}" dominant-baseline="central" font-family="{SANS}" font-size="12" fill="{c["muted"]}">{escape(label)}</text>')
        lx += 22 + 7 * len(label) + 24
    parts.append(f'<text x="{x0}" y="226" font-family="{SANS}" font-size="12" fill="{c["muted"]}">An arrow points from what is read to what reads it. The proof is only as good as the amber boxes on both sides of it.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
if __name__ == "__main__":
    here = Path(__file__).parent
    for name, colours in T.items():
        (here / f"trust-{name}.svg").write_text(draw(colours))
