"""Draw docs/speedup-{light,dark}.svg comparing Lemma, PyTorch and JAX.

It looks like terminal output in a GitHub code block: monospace text, solid bars
in the text colour, the time after each bar and how it compares with Lemma.
Each slide is one benchmark from the README: the title on top changes and the
bars slide to the new times. Pure SVG + CSS keyframes. The README shows GIFs drawn
from the same keyframes, frame by frame, because the GitHub mobile app does not
reliably draw SVG images. Run: uv run --with cairosvg --with pillow python docs/speedup.py
"""
from pathlib import Path

# Median ms per call on the RTX 5090, FP32 (the README's tables).
# (title, Lemma, torch.compile, PyTorch eager, jax.jit)
SLIDES = [
    ("Transformer inference loop, 16 tokens", 0.078, 0.789, 1.028, 0.154),
    ("Training step, MLP on MNIST", 0.060, 0.188, 0.252, 0.130),
    ("Spiking neurons, 1,024 steps x 65,536", 0.377, 11.77, 17.27, 4.87),
    ("LeNet-style CNN", 0.049, 0.112, 0.082, 0.090),
    ("Small ResNet", 0.039, 0.116, 0.086, 0.101),
    ("Transformer encoder", 0.055, 0.154, 0.116, 0.097),
    ("Qwen2.5-0.5B, generating a token", 1.93, 1.94, 5.03, 2.06),
    ("Granite 3.1 1B-A400M, generating a token", 2.10, 2.31, 6.19, 2.07),
]
# Each framework at its default settings on the code a user writes in it (README tables,
# which also give hand-tuned settings). One size per model.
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


def moving(f):
    """Holds f(i) through slide i and moves from f(i - 1) at the slide's start."""
    stops = []
    for i in range(len(SLIDES)):
        stops += [(i * HOLD, f(i - 1)), (i * HOLD + MOVE, f(i))]
    stops.append((T, f(len(SLIDES) - 1)))
    return stops


def showing(i, delay):
    a, b = i * HOLD, (i + 1) * HOLD
    if i == 0 and delay == 0:
        return [(0, 1), (b - FADE, 1), (b, 0), (T - FADE, 0), (T, 1)]
    return [(0, 0), (a + delay, 0), (a + delay + FADE, 1), (b - FADE, 1), (b, 0), (T, 0)]


def ease(p):
    """CSS ease-in-out, cubic-bezier(0.42, 0, 0.58, 1): progress in time -> progress in value."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        u = (lo + hi) / 2
        lo, hi = (u, hi) if 3 * (1 - u) ** 2 * u * 0.42 + 3 * (1 - u) * u * u * 0.58 + u ** 3 < p else (lo, u)
    u = (lo + hi) / 2
    return 3 * (1 - u) * u * u + u ** 3


def at(stops, t):
    """The value the CSS animation gives these keyframe stops at t seconds."""
    for (t0, v0), (t1, v1) in zip(stops, stops[1:]):
        if t0 <= t <= t1:
            return v0 if t1 == t0 else v0 + (v1 - v0) * ease((t - t0) / (t1 - t0))
    return stops[-1][1]


def ms(v):
    return f"{v:.4f} ms" if v < 0.01 else f"{v:.3f} ms" if v < 1 else f"{v:.2f} ms" if v < 10 else f"{v:.1f} ms"


def against(v, lemma):
    """How a baseline time compares with Lemma's, in words."""
    ratio = max(v, lemma) / min(v, lemma)
    digits = 2 if ratio < 1.1 else 1     # 1.04, not 1.0
    return f"{ratio:.{digits}f}× {'slower' if v >= lemma else 'faster'}"


def svg(c, freeze=None, t=None):
    """The animated chart, or with t (seconds) one still frame of it drawn without CSS, for the GIF."""
    live = t is None

    def op(stops):  # attribute for an animated opacity
        return "" if live else f' opacity="{at(stops, t):.3f}"'

    css = [f"* {{ animation-duration: {T}s; animation-iteration-count: infinite; animation-timing-function: ease-in-out; }}",
           ".bar { transform-box: fill-box; transform-origin: 0 50%; }",
           ".s { opacity: 0; }",
           f"text {{ font-family: {MONO}; font-size: 14px; white-space: pre; }}"]
    if freeze is not None:  # a still frame at `freeze` seconds, for checking the animation
        css.append(f"* {{ animation-play-state: paused !important; animation-delay: -{freeze}s !important; }}")
    for r in range(len(ROWS)):
        css.append(kf(f"b{r}", moving(lambda i, r=r: scale(i, r)), lambda s: f"transform: scaleX({s:.4f})"))
        css.append(f"#b{r} {{ animation-name: b{r}; }}")
    e_stops = moving(lambda i: 1 if vals(i)[2] is not None else 0.4)
    css += [kf("e", e_stops, lambda o: f"opacity: {o}"),
            "#e { animation-name: e; }"]

    body, descriptions = [], []
    for i, (title, *times) in enumerate(SLIDES):
        t_stops, v_stops = showing(i, 0), showing(i, MOVE - 0.1)
        css += [kf(f"t{i}", t_stops, lambda o: f"opacity: {o}"), kf(f"v{i}", v_stops, lambda o: f"opacity: {o}"),
                f".t{i} {{ animation-name: t{i}; }} .v{i} {{ animation-name: v{i}; }}"]
        tv, vv = op(t_stops), op(v_stops)
        body.append(f'<text class="s t{i}" x="{PAD}" y="{TITLE_Y}" fill="{c["dim"]}"{tv}># {title}</text>')
        values = ", ".join(f"{row} {ms(value)}" for row, value in zip(ROWS, times, strict=True) if value is not None)
        descriptions.append(f"{title} ({values}).")
        for r, value in enumerate(times):
            y = ROW_Y + r * LINE
            if value is None:
                body.append(f'<text class="s v{i}" x="{X0}" y="{y}" fill="{c["dim"]}"{vv}>not measured</text>')
                continue
            x = X0 + scale(i, r) * BAR_W + 10
            slower = f'<tspan fill="{c["dim"]}">   ({against(value, times[0])})</tspan>' if r else ""
            body.append(f'<text class="s v{i}" x="{x:.1f}" y="{y}" fill="{c["ink"]}"{vv}>{ms(value)}{slower}</text>')

    rows = []
    for r, name in enumerate(ROWS):
        y = ROW_Y + r * LINE
        eid = (' id="e"' + op(e_stops)) if r == 2 else ""
        width = BAR_W if live else f"{at(moving(lambda i, r=r: scale(i, r)), t) * BAR_W:.3f}"
        rows.append(f'<text{eid} x="{PAD}" y="{y}" fill="{c["ink"]}">{name}</text>')
        rows.append(f'<rect id="b{r}" class="bar" x="{X0}" y="{y - 13}" width="{width}" height="{BAR_H}" fill="{c["ink"]}"/>')

    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"{"" if live else ' xml:space="preserve"'}>\n'
            f'<title>Lemma, PyTorch and JAX</title>\n'
            f'<desc>Median time per call on an RTX 5090 in FP32. {" ".join(descriptions)}</desc>\n'
            + (f'<style>\n' + "\n".join(css) + '\n</style>\n' if live else
               '<style>text { font-family: "DejaVu Sans Mono"; font-size: 14px; white-space: pre; }</style>\n')
            + f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="6" fill="{c["bg"]}" stroke="{c["border"]}"/>\n'
            + "\n".join(body) + "\n" + "\n".join(rows) + "\n</svg>\n")


# The page behind the GIF's rounded corners: GitHub's light and dark backgrounds
PAGE = {"light": "#ffffff", "dark": "#0d1117"}
FPS = 25


def gif(name, c, path):
    """Write the animation as a GIF: frames at FPS while something moves, one long frame per still stretch."""
    import io

    import cairosvg
    from PIL import Image
    frames, durations, last = [], [], None
    for k in range(round(T * FPS)):
        page = svg(c, t=k / FPS)
        if page == last:
            durations[-1] += 1000 / FPS
            continue
        png = cairosvg.svg2png(bytestring=page.encode(), scale=2, background_color=PAGE[name])
        frames.append(Image.open(io.BytesIO(png)).convert("RGB"))
        durations.append(1000 / FPS)
        last = page
    # one palette for every frame (the chart has few colours), so the GIF stays small and does not flicker
    pal = frames[0].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[round(d) for d in durations],
                   loop=0, optimize=True, disposal=1)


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
            gif(name, c, here / f"speedup-{name}.gif")
