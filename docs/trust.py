"""Draw docs/trust-light.svg and docs/trust-dark.svg, the "what is proved and what is trusted" README diagram.
Reuses the fonts of pipeline.py."""
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p
SANS, HEAD = p.SANS, p.HEAD
STATUS = {"green": "proved", "amber": "trusted", "purple": "checked", "grey": "assumed"}
T = {
 "light": dict(text="#1f2328", muted="#59636e", line="#59636e",
   green=("#dafbe1", "#1a7f37"), amber=("#fff8c5", "#9a6700"), purple=("#eeedfe", "#6f5bd6"), grey=("#eaeef2", "#8c959f")),
 "dark": dict(text="#e6edf3", muted="#9198a1", line="#9198a1",
   green=("#12261e", "#3fb950"), amber=("#3d2f00", "#d29922"), purple=("#26214a", "#a79cf0"), grey=("#21262d", "#6e7681")),
}
BOXES = [  # (kind, title, lines, width)
 ("grey",   "Your Lemma code", ["assumed correct"], 125),
 ("amber",  "Tracer + lowering", ["builds the IR"], 125),
 ("green",  "Bend proof", ["spec IR = CUDA IR"], 150),
 ("amber",  "clang + lifter", ["reads the CUDA"], 125),
 ("purple", "CUDA kernel", ["written by the LLM,", "not trusted,", "only checked"], 125),
 ("amber",  "NVRTC + GPU", ["driver, hardware", "trusted"], 125),
]
ARROWS = ["r", "r", "l", "l", "r"]   # between consecutive boxes
def draw(c, NAME):
    gap, x0, y0, h = 17, 24, 8, 132
    W = 890
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" viewBox="0 0 {W} 224" role="img">',
      "<title>What is proved and what is trusted</title>",
      "<desc>Six boxes in a row. Your Lemma code is assumed correct. The tracer and lowering are trusted. The Bend proof is the only proved step. The clang and lifter reading of the CUDA is trusted. The CUDA kernel is written by the LLM and only checked. NVRTC, driver and GPU are trusted.</desc>",
      f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M2 1L8 5L2 9" fill="none" stroke="{c["line"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>']
    x = x0; xs = []
    base = p.THEMES[NAME]
    for kind, title, lines, w in BOXES:
        fill, stroke = c[kind]
        xs.append((x, w))
        parts.append(f'<rect x="{x}" y="{y0}" width="{w}" height="{h}" rx="8" fill="{base["card"]}" stroke="{base["border"]}"/>')
        parts.append(f'<path d="M{x} {y0 + HEAD}V{y0 + 8}a8 8 0 0 1 8-8H{x + w - 8}a8 8 0 0 1 8 8V{y0 + HEAD}Z" fill="{base["head"]}" stroke="{base["border"]}"/>')
        parts.append(f'<text x="{x + w/2}" y="{y0 + HEAD/2}" text-anchor="middle" dominant-baseline="central" font-family="{SANS}" font-size="12.5" font-weight="600" fill="{c["text"]}">{escape(title)}</text>')
        for k, ln in enumerate(lines):
            parts.append(f'<text x="{x + w/2}" y="{y0 + HEAD + 20 + 18*k}" text-anchor="middle" dominant-baseline="central" font-family="{SANS}" font-size="12" fill="{c["text"]}">{escape(ln)}</text>')
        pw = 14 + 7 * len(STATUS[kind])
        px, py = x + w/2 - pw/2, y0 + h - 30
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="18" rx="9" fill="{fill}" stroke="{stroke}"/>')
        parts.append(f'<text x="{x + w/2}" y="{py + 9}" text-anchor="middle" dominant-baseline="central" font-family="{SANS}" font-size="11" font-weight="600" fill="{c["muted"] if kind == "grey" else stroke}">{STATUS[kind]}</text>')
        x += w + gap
    for k, d in enumerate(ARROWS):
        (xa, wa), (xb, wb) = xs[k], xs[k+1]
        a, b = xa + wa + 3, xb - 3
        y = y0 + h/2
        x1, x2 = (a, b) if d == "r" else (b, a)
        parts.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{c["line"]}" stroke-width="1.5" marker-end="url(#a)"/>')
    # legend
    items = [("green", "by Bend"), ("amber", "code we rely on"), ("purple", "written by the LLM"), ("grey", "taken as given")]
    lx, ly = x0, 174
    for kind, label in items:
        fill, stroke = c[kind]
        pw = 14 + 7 * len(STATUS[kind])
        parts.append(f'<rect x="{lx}" y="{ly - 9}" width="{pw}" height="18" rx="9" fill="{fill}" stroke="{stroke}"/>')
        parts.append(f'<text x="{lx + pw/2}" y="{ly}" text-anchor="middle" dominant-baseline="central" font-family="{SANS}" font-size="11" font-weight="600" fill="{c["muted"] if kind == "grey" else stroke}">{STATUS[kind]}</text>')
        parts.append(f'<text x="{lx + pw + 8}" y="{ly}" dominant-baseline="central" font-family="{SANS}" font-size="12" fill="{c["muted"]}">{escape(label)}</text>')
        lx += pw + 8 + 6.5 * len(label) + 20
    parts.append(f'<text x="{x0}" y="204" font-family="{SANS}" font-size="12" fill="{c["muted"]}">An arrow points from what is read to what reads it. The proof is only as good as the trusted boxes on both sides of it.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
if __name__ == "__main__":
    here = Path(__file__).parent
    for name, colours in T.items():
        (here / f"trust-{name}.svg").write_text(draw(colours, name))
