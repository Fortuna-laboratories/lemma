"""Draw docs/ir-translation-light.svg and docs/ir-translation-dark.svg, the README diagram of the CUDA side:
CUDA, then clang's syntax tree, then the IR. Reuses the cards and colours of pipeline.py."""
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pipeline as p

HEAD, LINE, PAD, SANS = p.HEAD, p.LINE, p.PAD, p.SANS
THEMES = p.THEMES
THEMES["light"]["pill"]["clang"] = ("#fff8c5", "#7d4e00"); THEMES["light"]["warn"] = "#bf8700"
THEMES["dark"]["pill"]["clang"] = ("#4d2d00", "#f2cc60");  THEMES["dark"]["warn"] = "#d29922"
p.KEYWORDS["tree"] = set()


def draw(c):
    lx, lw, rx, rw = 20, 395, 500, 370
    top = 20
    th = HEAD + 14 + LINE * 8 + 10                    # the CUDA card
    h2 = HEAD + 14 + LINE * 3 + 10                    # the syntax tree
    ir = top + h2 + 78                                # the IR card
    ih = HEAD + 14 + LINE * 1 + 40
    H = max(top + th, ir + ih) + 20
    mid = top + h2 / 2
    line = f'stroke="{c["line"]}" stroke-width="1.5" fill="none"'
    warn = f'stroke="{c["warn"]}" stroke-width="2" stroke-dasharray="5 4" fill="none"'

    def txt(x, y, t, anchor="start", col=None, bold=False):
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="{SANS}" font-size="12" '
                f'{"font-weight=\"600\" " if bold else ""}fill="{col or c["muted"]}">{escape(t)}</text>')

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="890" viewBox="0 0 890 {H}" role="img">',
        "<title>How the LLM's CUDA is read into the IR</title>",
        "<desc>The LLM's CUDA kernel is parsed by clang into a syntax tree. A lifter written in Python, which is trusted, turns the tree into one IR equation per tensor.</desc>",
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M2 1L8 5L2 9" fill="none" stroke="{c["line"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
        f'<marker id="w" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M2 1L8 5L2 9" fill="none" stroke="{c["warn"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>',
        p.card(c, lx, top, lw, th, "CUDA kernel", "LLM", "cuda",
               ["__global__ void ret(float* out, const float* x) {", "    int i = blockIdx.x * blockDim.x + threadIdx.x;",
                "    if (i >= 2048) return;", "    float s = 0.0f;", "    for (int k = 0; k < 256; k++)",
                "        s += x[i*256 + k] * x[i*256 + k];", "    out[i] = s;", "}"]),
        p.card(c, rx, top, rw, h2, "Syntax tree", "clang", "tree",
               ["for k in 0 .. 256:", "    s += x[i*256 + k] * x[i*256 + k]", "store out[i] = s"]),
        f'<line x1="{lx + lw + 6}" y1="{mid}" x2="{rx - 6}" y2="{mid}" {line} marker-end="url(#a)"/>',
        txt((lx + lw + rx) / 2, mid - 14, "clang", "middle"),
        txt((lx + lw + rx) / 2, mid + 14, "parses it", "middle"),
        f'<line x1="{rx + rw / 2}" y1="{top + h2 + 6}" x2="{rx + rw / 2}" y2="{ir - 6}" {warn} marker-end="url(#w)"/>',
        txt(rx + rw / 2 - 12, top + h2 + 26, "lifter: Python code", "end", c["warn"], True),
        txt(rx + rw / 2 - 12, top + h2 + 46, "this is the part you have to trust", "end", c["warn"]),
        p.card(c, rx, ir, rw, ih, "IR", "lemma", "ir",
               ["def ret[i:2048] = sum[j:256](x[i,j] * x[i,j])"], note="one equation per tensor, same language as the spec"),
        txt(lx, top + th + 28, "Bend then proves this IR equal to the one made from your Lemma code.", col=c["muted"]),
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, colours in THEMES.items():
        (here / f"ir-translation-{name}.svg").write_text(draw(colours))
