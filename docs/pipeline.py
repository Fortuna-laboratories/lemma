"""Draw docs/pipeline-light.svg and docs/pipeline-dark.svg, the README diagram."""
import re
from html import escape
from pathlib import Path

THEMES = {
    "light": dict(text="#1f2328", muted="#59636e", card="#f6f8fa", head="#eaeef2", border="#d0d7de", line="#59636e",
                  kw="#cf222e", fn="#8250df", num="#0550ae", llm="#6f5bd6",
                  pill={"you": ("#eaeef2", "#59636e"), "LLM": ("#eeedfe", "#534ab7"), "lemma": ("#e1f5ee", "#0f6e56")}),
    "dark": dict(text="#e6edf3", muted="#9198a1", card="#161b22", head="#21262d", border="#30363d", line="#9198a1",
                 kw="#ff7b72", fn="#d2a8ff", num="#79c0ff", llm="#a79cf0",
                 pill={"you": ("#30363d", "#c9d1d9"), "LLM": ("#3c3489", "#eeedfe"), "lemma": ("#085041", "#e1f5ee")}),
}
KEYWORDS = {"py": {"import", "as", "def", "return"},
            "cuda": {"__global__", "void", "float", "const", "int", "if", "return", "for"},
            "ir": {"def", "sum"}}
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
TOKEN = re.compile(r"@[\w.]+|[A-Za-z_]\w*|\d+(?:\.\d+)?f?|\s+|.")
HEAD, LINE, PAD = 32, 20, 16


def highlight(line, lang, c):
    out, tokens = [], TOKEN.findall(line)
    for k, tok in enumerate(tokens):
        nxt = next((t for t in tokens[k + 1:] if not t.isspace()), "")
        prev = next((t for t in reversed(tokens[:k]) if not t.isspace()), "")
        if tok in KEYWORDS[lang]:
            colour = c["kw"]
        elif tok.startswith("@") or (tok[0].isalpha() or tok[0] == "_") and (prev == "def" or lang == "cuda" and nxt == "(" and prev == "void"):
            colour = c["fn"]
        elif tok[0].isdigit():
            colour = c["num"]
        else:
            colour = None
        text = escape(tok)
        out.append(f'<tspan fill="{colour}">{text}</tspan>' if colour else text)
    return "".join(out)


def card(c, x, y, w, h, title, who, lang=None, code=(), note=None):
    bg, fg = c["pill"][who]
    pw = 14 + 7 * len(who)
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{c["card"]}" stroke="{c["border"]}"/>',
         f'<path d="M{x} {y + HEAD}V{y + 8}a8 8 0 0 1 8-8H{x + w - 8}a8 8 0 0 1 8 8V{y + HEAD}Z" fill="{c["head"]}" stroke="{c["border"]}"/>',
         f'<text x="{x + PAD}" y="{y + HEAD / 2}" dominant-baseline="central" font-family="{SANS}" font-size="13" font-weight="600" fill="{c["text"]}">{escape(title)}</text>',
         f'<rect x="{x + w - PAD - pw}" y="{y + 7}" width="{pw}" height="18" rx="9" fill="{bg}"/>',
         f'<text x="{x + w - PAD - pw / 2}" y="{y + HEAD / 2}" text-anchor="middle" dominant-baseline="central" font-family="{SANS}" font-size="11" font-weight="600" fill="{fg}">{who}</text>']
    for k, line in enumerate(code):
        s.append(f'<text xml:space="preserve" x="{x + PAD}" y="{y + HEAD + 14 + LINE * k + LINE / 2}" dominant-baseline="central" '
                 f'font-family="{MONO}" font-size="12" fill="{c["text"]}">{highlight(line, lang, c)}</text>')
    if note:
        s.append(f'<text x="{x + PAD}" y="{y + h - 18}" dominant-baseline="central" font-family="{SANS}" font-size="12" fill="{c["muted"]}">{escape(note)}</text>')
    return "\n".join(s)


def label(c, x, y, text, anchor="start", mono=False, colour=None):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" dominant-baseline="central" font-family="{MONO if mono else SANS}" '
            f'font-size="12" fill="{colour or c["muted"]}">{escape(text)}</text>')


def draw(c):
    lx, lw, rx, rw = 20, 340, 470, 390
    top, th = 20, HEAD + 14 + LINE * 8 + 10
    ir, ih = top + th + 64, HEAD + 14 + LINE * 2 + 40
    gpu, gh = ir + ih + 56, HEAD + 46
    mid, bx = top + th / 2, rx + rw + 16
    line = f'stroke="{c["line"]}" stroke-width="1.5" fill="none"'
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="890" viewBox="0 0 890 {gpu + gh + 20}" role="img">',
        "<title>How lemma compiles a function</title>",
        "<desc>A Python function decorated with lm.compile is lowered naively to a two-kernel IR. An LLM writes a CUDA kernel, "
        "which is lifted to a one-kernel IR. The verifier proves the two IRs equal, and the LLM's CUDA then runs on the GPU as written.</desc>",
        f'<defs><marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M2 1L8 5L2 9" fill="none" stroke="{c["line"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
        f'<marker id="b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M2 1L8 5L2 9" fill="none" stroke="{c["llm"]}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>',
        card(c, lx, top, lw, th, "Lemma code", "you", "py",
             ["import lemma as lm", "", "@lm.compile(", '    model="ai-lab/model", effort="high"', ")", "def row_energy(x):", "    return (x * x).sum(1)"]),
        card(c, rx, top, rw, th, "CUDA kernel", "LLM", "cuda",
             ["__global__ void ret(float* out, const float* x) {", "    int i = blockIdx.x * blockDim.x + threadIdx.x;",
              "    if (i >= 2048) return;", "    float s = 0.0f;", "    for (int k = 0; k < 256; k++)",
              "        s += x[i*256 + k] * x[i*256 + k];", "    out[i] = s;", "}"]),
        f'<line x1="{lx + lw + 6}" y1="{mid}" x2="{rx - 6}" y2="{mid}" {line} marker-end="url(#a)"/>',
        label(c, (lx + lw + rx) / 2, mid - 14, "@lm.compile", "middle", mono=True),
        f'<line x1="{lx + lw / 2}" y1="{top + th + 6}" x2="{lx + lw / 2}" y2="{ir - 6}" {line} marker-end="url(#a)"/>',
        label(c, lx + lw / 2 + 12, top + th + 22, "naive lowering"),
        label(c, lx + lw / 2 + 12, top + th + 42, "850 lines of Python"),
        f'<line x1="{rx + rw / 2}" y1="{top + th + 6}" x2="{rx + rw / 2}" y2="{ir - 6}" {line} marker-end="url(#a)"/>',
        label(c, rx + rw / 2 + 12, top + th + 22, "lifted to IR"),
        label(c, rx + rw / 2 + 12, top + th + 42, "1,800 lines of Python"),
        card(c, lx, ir, lw, ih, "Inefficient IR", "lemma", "ir",
             ["def t0[i:2048, j:256] = x[i, j] * x[i, j]", "def ret[i:2048] = sum[j:256](t0[i, j])"],
             note="2 kernels · 2,621,440 scalar ops"),
        card(c, rx, ir, rw, ih, "Efficient IR", "lemma", "ir",
             ["def ret[i:2048] = sum[j:256](x[i, j] * x[i, j])"], note="1 kernel · 2,097,152 scalar ops"),
        f'<line x1="{lx + lw + 6}" y1="{ir + ih / 2}" x2="{rx - 6}" y2="{ir + ih / 2}" stroke="{c["llm"]}" stroke-width="1.5" fill="none" marker-start="url(#b)" marker-end="url(#b)"/>',
        label(c, (lx + lw + rx) / 2, ir + ih / 2 - 14, "verifier", "middle", colour=c["llm"]),
        label(c, (lx + lw + rx) / 2, ir + ih / 2 + 14, "proves equal", "middle", colour=c["llm"]),
        card(c, rx, gpu, rw, gh, "GPU", "LLM"),
        f'<text x="{rx + PAD}" y="{gpu + HEAD + 23}" dominant-baseline="central" font-family="{SANS}" font-size="12" fill="{c["text"]}">'
        "Runs the LLM's kernel exactly as written</text>",
        f'<path d="M{rx + rw} {mid}H{bx}V{gpu + gh / 2}H{rx + rw + 5}" {line} stroke-linejoin="round" marker-end="url(#a)"/>',
        "</svg>",
    ]
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, colours in THEMES.items():
        (here / f"pipeline-{name}.svg").write_text(draw(colours))
