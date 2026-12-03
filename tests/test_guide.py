"""Every ```python block in docs/guide.md runs as written (CPU, no LLM).

A block preceded by `<!-- skip -->` is shown on purpose as something that does not work.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs" / "guide.md").read_text()
BLOCKS = [(m.start(), m.group(2)) for m in re.finditer(r"(<!-- skip -->\n)?```python\n(.*?)```", TEXT, re.S)
          if not m.group(1)]


@pytest.mark.parametrize("source", [b for _, b in BLOCKS], ids=[f"block{k}" for k in range(len(BLOCKS))])
def test_block_runs(source, tmp_path):
    script = tmp_path / "block.py"
    script.write_text(source)
    env = dict(os.environ, LEMMA_DEVICE="cpu", LEMMA_LLM="0", LEMMA_QUIET="1",
               LEMMA_CACHE=str(tmp_path / "cache"), PYTHONPATH=str(ROOT))
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=300)
    assert run.returncode == 0, run.stderr
