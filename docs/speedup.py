"""Draw docs/speedup-{light,dark}.svg comparing Lemma, PyTorch and JAX.

It looks like terminal output in a GitHub code block: monospace text, solid bars
in the text colour, the time after each bar and how it compares with Lemma.
Each slide is one benchmark from the README: the title on top changes and the
bars slide to the new times. Pure SVG + CSS keyframes, so it animates inside a
GitHub README <img>. Run: python docs/speedup.py
"""
from pathlib import Path

# Median ms per call on the RTX 5090, FP32 (the README's tables).
# (title, Lemma, torch.compile, PyTorch eager, jax.jit)
SLIDES = [
    ("Training step, MLP on MNIST", 0.060, 0.188, 0.252, 0.130),
    ("Transformer inference loop, 16 tokens", 0.098, 0.813, 1.060, 0.201),
    ("Transformer decode step, cache of 16 rows", 0.107, 0.086, 0.099, 0.144),
    ("Cumulative sum, 16,384 x 256, kernel alone", 0.058, 0.088, 2.105, 0.067),
    ("LeNet-style CNN", 0.049, 0.112, 0.082, 0.090),
    ("Small ResNet", 0.039, 0.116, 0.086, 0.101),
    ("Transformer encoder", 0.055, 0.154, 0.116, 0.097),
    ("Qwen2.5-0.5B, generating a token", 1.93, 1.94, 5.03, 2.06),
    ("Qwen2.5-0.5B, 24-token prompt", 2.80, 3.10, 4.93, 2.74),
    ("Granite 3.1 1B-A400M, generating a token", 2.10, 2.31, 6.19, 2.07),
    ("Granite 3.1 1B-A400M, 24-token prompt", 5.86, 5.37, 6.93, 5.49),
]
ROWS = ["Lemma", "torch.compile", "PyTorch eager", "jax.jit"]

# GitHub's code-block colours
THEMES = {
    "light": dict(bg="#f6f8fa", border="#d1d9e0", ink="#1f2328", dim="#59636e"),
    "dark": dict(bg="#151b23", border="#3d444d", ink="#f0f6fc", dim="#9198a1"),
}
MONO = "ui-monospace,SFMono-Regular,&quot;SF Mono&quot;,Menlo,Consolas,&quot;Liberation Mono&quot;,monospace"

W, H = 640, 174
PAD = 24                        # text starts PAD from the card edge
X0, BAR_W, BAR_H = 176, 230, 17  # bars start at X0; the slowest bar of a slide is BAR_W
TITLE_Y, ROW_Y, LINE = 38, 72, 24
HOLD, MOVE, FADE = 3.0, 0.6, 0.2
T = HOLD * len(SLIDES)


def vals(i):
    return list(SLIDES[i][1:])


def scale(i, r):
    v = vals(i)
    return 0 if v[r] is None else v[r] / max(x for x in v if x is not None)


def kf(name, stops, prop):
    body = " ".join(f"{100 * t / T:.3f}% {{ {prop(v)} }}" for t, v in stops)
    return f"@keyframes {name} {{ {body} }}"


def moving_kf(name, f, prop):
    """Holds f(i) through slide i and moves from f(i - 1) at the slide's start."""
    stops = []
    for i in range(len(SLIDES)):
        stops += [(i * HOLD, f(i - 1)), (i * HOLD + MOVE, f(i))]
    stops.append((T, f(len(SLIDES) - 1)))
    return kf(name, stops, prop)


def show_kf(name, i, delay):
    a, b = i * HOLD, (i + 1) * HOLD
    if i == 0 and delay == 0:
        stops = [(0, 1), (b - FADE, 1), (b, 0), (T - FADE, 0), (T, 1)]
    else:
        stops = [(0, 0), (a + delay, 0), (a + delay + FADE, 1), (b - FADE, 1), (b, 0), (T, 0)]
    return kf(name, stops, lambda o: f"opacity: {o}")


def ms(v):
    return f"{v:.3f} ms" if v < 1 else f"{v:.2f} ms" if v < 10 else f"{v:.1f} ms"


def against(v, lemma):
    """How a baseline time compares with Lemma's, in words."""
    ratio = max(v, lemma) / min(v, lemma)
    digits = 2 if ratio < 1.1 else 1     # 1.04, not 1.0
    return f"{ratio:.{digits}f}× {'slower' if v >= lemma else 'faster'}"


def svg(c, freeze=None):
    css = [f"* {{ animation-duration: {T}s; animation-iteration-count: infinite; animation-timing-function: ease-in-out; }}",
           ".bar { transform-box: fill-box; transform-origin: 0 50%; }",
           ".s { opacity: 0; }",
           f"text {{ font-family: {MONO}; font-size: 14px; white-space: pre; }}"]
    if freeze is not None:  # a still frame at `freeze` seconds, for checking the animation
        css.append(f"* {{ animation-play-state: paused !important; animation-delay: -{freeze}s !important; }}")
    for r in range(len(ROWS)):
        css.append(moving_kf(f"b{r}", lambda i, r=r: scale(i, r), lambda s: f"transform: scaleX({s:.4f})"))
        css.append(f"#b{r} {{ animation-name: b{r}; }}")
    css += [moving_kf("e", lambda i: 1 if vals(i)[2] is not None else 0.4, lambda o: f"opacity: {o}"),
            "#e { animation-name: e; }"]

    body, descriptions = [], []
    for i, (title, *times) in enumerate(SLIDES):
        css += [show_kf(f"t{i}", i, 0), show_kf(f"v{i}", i, MOVE - 0.1),
                f".t{i} {{ animation-name: t{i}; }} .v{i} {{ animation-name: v{i}; }}"]
        body.append(f'<text class="s t{i}" x="{PAD}" y="{TITLE_Y}" fill="{c["dim"]}"># {title}</text>')
        values = ", ".join(f"{row} {ms(value)}" for row, value in zip(ROWS, times, strict=True) if value is not None)
        descriptions.append(f"{title} ({values}).")
        for r, value in enumerate(times):
            y = ROW_Y + r * LINE
            if value is None:
                body.append(f'<text class="s v{i}" x="{X0}" y="{y}" fill="{c["dim"]}">not measured</text>')
                continue
            x = X0 + scale(i, r) * BAR_W + 10
            slower = f'<tspan fill="{c["dim"]}">   ({against(value, times[0])})</tspan>' if r else ""
            body.append(f'<text class="s v{i}" x="{x:.1f}" y="{y}" fill="{c["ink"]}">{ms(value)}{slower}</text>')

    rows = []
    for r, name in enumerate(ROWS):
        y = ROW_Y + r * LINE
        eid = ' id="e"' if r == 2 else ""
        rows.append(f'<text{eid} x="{PAD}" y="{y}" fill="{c["ink"]}">{name}</text>')
        rows.append(f'<rect id="b{r}" class="bar" x="{X0}" y="{y - 13}" width="{BAR_W}" height="{BAR_H}" fill="{c["ink"]}"/>')

    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img">\n'
            f'<title>Lemma, PyTorch and JAX</title>\n'
            f'<desc>Median time per call on an RTX 5090 in FP32. {" ".join(descriptions)}</desc>\n'
            f'<style>\n' + "\n".join(css) + '\n</style>\n'
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="6" fill="{c["bg"]}" stroke="{c["border"]}"/>\n'
            + "\n".join(body) + "\n" + "\n".join(rows) + "\n</svg>\n")


if __name__ == "__main__":
    import sys
    here = Path(__file__).parent
    if len(sys.argv) > 1:  # python docs/speedup.py OUTDIR t1 t2 ...: still frames for checking
        for t in sys.argv[2:]:
            for name, c in THEMES.items():
                (Path(sys.argv[1]) / f"frame-{name}-{t}.svg").write_text(svg(c, freeze=float(t)))
    else:
        for name, c in THEMES.items():
            (here / f"speedup-{name}.svg").write_text(svg(c))
