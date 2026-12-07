"""Report the integer certificates checked by the normal VC and tensor gates."""
import random
import runpy
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path

import bitproof

HERE = Path(__file__).resolve().parent

for script, label in (("run_mm.py", "tiled product"), ("run_cumsum.py", "running sum")):
    with chdir(HERE), redirect_stdout(StringIO()) as log:
        namespace = runpy.run_path(script)
    report = namespace.get("rep")
    if report is None or not report.bit_laws or not all(r.ok and r.claim for _, r, _, _ in report.result):
        raise SystemExit(f"{label} refused\n{log.getvalue()}")
    for i, law in enumerate(report.bit_laws):
        rng = random.Random(i)
        for _ in range(200):
            env = {v: rng.randrange(n) for v, n in law.bounds.items()}
            assert bitproof.evaluate(law.term, env) == bitproof.evaluate(law.plain, env)
    path = HERE / "bend" / f"Bits_{script[4:-3]}.bend"
    path.write_text(bitproof.BIT_IMPORTS + "\n" + "\n".join(law.source for law in report.bit_laws))
    count = len(report.bit_laws)
    print(f"{label}: Bend checked {count} of {count} bit laws and every float claim")
