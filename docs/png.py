"""Write a PNG next to every docs/**/*-light.svg and docs/**/*-dark.svg.

The README uses the PNGs: the GitHub mobile app does not reliably draw SVG images. The SVGs stay the source, drawn
by the other scripts in this folder. Light PNGs get a white background, so they stay clean panels where a
viewer ignores the dark variant. cairosvg hands a whole font-family list to fontconfig, which then falls back to a
sans font, so the monospace stack is swapped for one installed mono font before rendering.
Needs cairosvg:  uv run --with cairosvg python docs/png.py
"""
from pathlib import Path

import cairosvg

here = Path(__file__).parent
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"   # as in pipeline.py and vision.py
for svg in sorted(here.rglob("*.svg")):
    if svg.stem.endswith(("-light", "-dark")) and not svg.stem.startswith("speedup"):   # speedup is animated: keep the SVG
        light = svg.stem.endswith("-light")
        cairosvg.svg2png(bytestring=svg.read_text().replace(MONO, "DejaVu Sans Mono").encode(), write_to=str(svg.with_suffix(".png")), scale=2 if "logo" not in svg.parts else None, output_width=720 if "logo" in svg.parts else None,
                         background_color="white" if light else None)
        print(svg.with_suffix(".png").relative_to(here))
