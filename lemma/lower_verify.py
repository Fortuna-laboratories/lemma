"""Admission gate for a loop lowering. Bend checks a proof against the stock claim."""
import copy
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import lower_claim, lower_glue, prove, source

LOWER_MARK = "# lemma: loop-lowering derivation\n"
_LOWER_LIBRARIES = ("Prelude.bend", "Kernel.bend", "Loop.bend", "LoopLemmas.bend", "Lemmas.bend", "Lower.bend", "LowerLemmas.bend")
_LOWER_IMPORTS = {"import Base", "import ./Prelude.bend as P", "import ./Kernel.bend as K", "import ./Loop.bend as L",
                  "import ./LoopLemmas.bend as LL", "import ./Lemmas.bend as Lem", "import ./Lower.bend as Lw",
                  "import ./LowerLemmas.bend as S", "import ./CLAIM.bend as C"}


def check(program, bound, cells, candidate, *, proof=None, timeout=600) -> prove.Result:
    try:
        stated = lower_claim.claim(program, bound, cells, candidate)
    except (source.Unsupported, prove.Unsupported) as e:
        return prove.Result(False, f"unsupported: {e}")
    if proof is None:
        try:
            # The derivation is untrusted (Tier 1): it works on a copy, so nothing it does can
            # change the claim Bend checks or the candidate that is installed.
            proof = LOWER_MARK + lower_glue.derive(copy.deepcopy(stated), copy.deepcopy(candidate.hints))
        except Exception as e:  # a bug in the derivation is a missing proof, not a crash
            return prove.Result(False, f"no loop-lowering derivation: {e}")
    if not isinstance(proof, str):
        return prove.Result(False, "expected a Bend derivation")
    bad = prove.screen(proof, _LOWER_IMPORTS, needs="import ./CLAIM.bend as C")
    if bad:
        return prove.Result(False, bad)
    if not re.search(r"^import \./CLAIM\.bend as C$", proof, re.M) or not re.search(r"^def C\.preserves\(", proof, re.M):
        return prove.Result(False, "the derivation must implement C.preserves")
    if prove.bend_binary() is None:
        return prove.Result(False, "Bend is not installed. Install Bend or set LEMMA_BEND to its executable.")
    try:
        with tempfile.TemporaryDirectory(prefix="lemma-lowering-") as tmp:
            for name in _LOWER_LIBRARIES:
                shutil.copyfile(os.path.join(prove.HERE, "bend", name), os.path.join(tmp, name))
            Path(tmp, "CLAIM.bend").write_text(stated.text)
            Path(tmp, "GLUE.bend").write_text(proof)
            ok, text = prove._bend(tmp, "GLUE.bend", timeout)
    except subprocess.TimeoutExpired:
        return prove.Result(False, f"Bend timed out after {timeout} seconds checking C.preserves")
    except OSError as e:
        return prove.Result(False, f"could not check the lowering with Bend: {e}. Check the Bend installation and LEMMA_BEND.")
    if not ok:
        if "SOME PROOFS FAIL" not in text:
            reason = ("Bend returned no passing proof verdict for C.preserves. "
                      "Check that LEMMA_BEND points to a working Bend executable.")
            if text:
                reason += f" Bend output: {text.splitlines()[0]}"
        else:
            location = re.search(r"^Location: (.+)$", text, re.M)
            where = f" at {location[1]}" if location else ""
            reason = (f"Bend rejected the loop-lowering derivation of C.preserves{where}. "
                      "Please report this lowering with the function and input shapes.")
        return prove.Result(False, reason, [stated.law], output=text)
    return prove.Result(True, "loop-lowering validation", [stated.law], output=text, certificate=proof, claim=stated.text)
