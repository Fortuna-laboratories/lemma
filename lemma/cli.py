"""The `lemma` command line for any coding agent (Claude Code, Codex, ...).

    lemma spec   SCRIPT [--kernel NAME] [--all] [-- ARGS]        trace the script, print each kernel's spec
    lemma verify SCRIPT CUDA [--kernel NAME] [--prover DIR] [--save] [-- ARGS]
                                                         prove CUDA equal to one kernel's spec
    lemma [equiv] [--fn NAME] CMD CMD                    run your command and the optimized one unchanged,
                                                         prove what the second compiles equal to the first's
    lemma equiv  REF.py[:FN] CAND.py[:FN] [--input NAME=f32[..] ...]
                                                         prove two JAX (or two PyTorch) functions compute
                                                         the same reals
    lemma prover init [DIR] [--overwrite]                copy the editable Tier 1 prover files
    lemma prover diff [DIR]                              the overlay as a patch against Lemma
    lemma rules                                          the CUDA Lemma reads and proves
    lemma guide                                          how an agent uses these commands
    lemma doctor                                         which outside tools are found

A script is ordinary Python that calls `lm.compile`d functions, the same file a user runs.
`spec` and `verify` run it with every traced kernel handed to this module instead of to an
LLM: nothing is asked of pi, and nothing is compiled, run or timed on the GPU here. Timing
belongs to the agent's own harness.

`verify` traces the script again on every call, so the spec a CUDA text is proved against
is always the one the Python gives now, never a file an agent could have edited. Its exit
code is 0 when Bend derived the claim that the CUDA equals the spec, 1 when the CUDA is
refused, and 2 when the command could not decide (no Bend, no such kernel, a script error).
"""
from __future__ import annotations

import argparse
import os
import re
import runpy
import sys
import traceback
from pathlib import Path

PROVED, REFUSED, ERROR = 0, 1, 2


class _Done(BaseException):
    """Raised inside the script once the kernel asked for has been handled. A BaseException,
    so that the script's own `except Exception` does not swallow it."""


class _Session:
    """Receives every kernel the script traces (`verify.CLI_HOOK`)."""

    def __init__(self, select: str | None, cuda: str | None):
        self.select, self.cuda = select, cuda
        self.kernels: list[dict] = []
        self.verdict = None
        self.target = None

    def _matches(self, name: str, key: str) -> bool:
        return self.select is None or self.select in (name, key, f"{name}-{key}")

    def _record(self, entry: dict) -> dict:
        for seen in self.kernels:
            if seen["dir"] == entry["dir"]:
                return seen
        self.kernels.append(entry)
        return entry

    def attach(self, kernel, fn):
        from . import verify
        d = verify.kernel_dir(fn, kernel)
        kernel.first = None
        kernel.status, kernel.detail = "reference", "traced by the lemma command line"
        if kernel.ir is None:
            kernel.dir = None
            self._record({"name": fn.__name__, "key": kernel.key, "dir": d, "kind": "unsupported",
                          "note": kernel.unsupported, "spec": None})
            return
        os.makedirs(d, exist_ok=True)
        verify._write(os.path.join(d, "spec.lm"), kernel.ir.text())
        kernel.dir = d
        kind = "flat" if kernel.rows is None else f"loop read once for its {kernel.rows} rows"
        entry = self._record({"name": fn.__name__, "key": kernel.key, "dir": d, "kind": kind,
                              "spec": kernel.ir.text(), "cost": _cost(kernel.ir)})
        if not self._matches(fn.__name__, kernel.key):
            return
        self.target = entry
        if self.cuda is not None:
            lines: list[str] = []
            self.verdict = verify.prove_text(kernel.ir, d, self.cuda, lines)
            self.verdict.lines = lines
        if self.select is not None or self.cuda is not None:
            raise _Done

    def control(self, kernel, fn):
        from . import verify
        self._record({"name": fn.__name__, "key": kernel.key, "dir": verify.kernel_dir(fn, kernel),
                      "kind": "control flow", "spec": None,
                      "note": "keeps its loops and runs on the interpreter: no CUDA is read for it. "
                              "Compile it with loops=False to get a flat spec"})


def _cost(spec) -> str:
    from . import core
    return f"{len(spec.defs)} tensors, cost {core.cost(spec):,} scalar ops"


def _run_script(script: str, args: list[str], session: _Session) -> int | None:
    """Run the script with `session` receiving its kernels. None when it ran to the end or
    stopped at the kernel asked for; ERROR when the script itself failed."""
    from . import verify
    path = Path(script).resolve()
    if not path.is_file():
        print(f"lemma: no such script: {script}", file=sys.stderr)
        return ERROR
    saved = sys.argv[:], sys.path[:], verify.CLI_HOOK, os.environ.get("LEMMA_LLM")
    sys.argv = [str(path), *args]
    sys.path.insert(0, str(path.parent))
    os.environ["LEMMA_LLM"] = "0"            # never ask pi, whatever the script does
    verify.CLI_HOOK = session
    try:
        runpy.run_path(str(path), run_name="__main__")
    except _Done:
        pass
    except SystemExit as e:
        if e.code not in (None, 0) and session.target is None:
            print(f"lemma: {script} exited with {e.code} before tracing the kernel", file=sys.stderr)
            return ERROR
    except Exception:                                       # noqa: BLE001 (the script's or the gate's)
        # A verdict always leaves through _Done: anything else is an error, never a verdict.
        traceback.print_exc()
        where = "before the kernel asked for was traced" if session.target is None else "while it was checked"
        print(f"\nlemma: {script} raised {where}", file=sys.stderr)
        return ERROR
    finally:
        sys.argv, sys.path, verify.CLI_HOOK = saved[0], saved[1], saved[2]
        if saved[3] is None:
            os.environ.pop("LEMMA_LLM", None)
        else:
            os.environ["LEMMA_LLM"] = saved[3]
    return None


def _no_kernel(session: _Session) -> int:
    if not session.kernels:
        print("lemma: the script traced no compiled function. Call your lm.compile'd function in it "
              "(at module level or under `if __name__ == '__main__':`).", file=sys.stderr)
    else:
        print(f"lemma: no kernel matches --kernel {session.select!r}. The script traced:", file=sys.stderr)
        for k in session.kernels:
            print(f"  {k['name']}-{k['key']}  ({k['kind']})", file=sys.stderr)
    return ERROR


def _relative(p: str) -> str:
    """A path from the working directory when it lies below it, else the absolute one."""
    try:
        r = os.path.relpath(p)
    except ValueError:
        return p
    return p if r.startswith("..") else r


def cmd_spec(a) -> int:
    session = _Session(a.kernel, None)
    failed = _run_script(a.script, a.args, session)
    if failed is not None:
        return failed
    if a.kernel is not None and session.target is None:
        return _no_kernel(session)
    if not session.kernels:
        return _no_kernel(session)
    shown = [session.target] if session.target is not None and a.kernel else session.kernels
    full = a.kernel is not None or len(shown) == 1 or a.all
    for k in shown:
        print(f"== kernel {k['name']}-{k['key']}  [{k['kind']}]")
        print(f"   dir  {_relative(k['dir'])}")
        if k.get("cost"):
            print(f"   size {k['cost']}")
        if k.get("note"):
            print(f"   note {k['note']}")
        if k["spec"] is not None:
            if full:
                print(k["spec"].rstrip())
            else:
                print(f"   spec {_relative(os.path.join(k['dir'], 'spec.lm'))}")
        print()
    if not full:
        print("Pass --kernel NAME (or --all) to print a spec here.")
    return 0


def _prover_line() -> str:
    from . import prover_overlay
    overlay = prover_overlay.prover_dir()
    if overlay is None:
        return "stock Tier 1 prover"
    edits = "with local edits" if prover_overlay.has_local_edits(overlay) else "no edits yet"
    return f"local overlay {_relative(str(overlay))} ({edits}; `lemma prover diff` shows them)"


def cmd_verify(a) -> int:
    from . import prove, prover_overlay
    if prove.bend_binary() is None:
        print("lemma: Bend was not found, so nothing can be proved. Install it: "
              "curl -fsSL https://bend-lang.com/install.sh | sh (or set LEMMA_BEND)", file=sys.stderr)
        return ERROR
    try:
        cuda = Path(a.cuda).read_text()
    except OSError as e:
        print(f"lemma: cannot read {a.cuda}: {e}", file=sys.stderr)
        return ERROR
    saved_env = os.environ.get("LEMMA_PROVER_DIR")
    if a.prover is not None:
        overlay = Path(a.prover).expanduser().resolve()
        if not overlay.is_dir():
            print(f"lemma: no prover overlay at {a.prover}; create one with `lemma prover init {a.prover}`",
                  file=sys.stderr)
            return ERROR
        os.environ["LEMMA_PROVER_DIR"] = str(overlay)
    try:
        session = _Session(a.kernel, cuda)
        failed = _run_script(a.script, a.args, session)
        if failed is not None:
            return failed
        if session.target is None:
            return _no_kernel(session)
        k, v = session.target, session.verdict
        if v is None:
            print(f"lemma: {k['name']}-{k['key']} is a {k['kind']} kernel; {k.get('note', 'no CUDA is read for it')}",
                  file=sys.stderr)
            return ERROR
        prover = _prover_line()
        print(f"{'PROVED' if v.ok else 'REFUSED'}  {_relative(a.cuda)}  against  {k['name']}-{k['key']}")
        print(f"  spec   {_relative(os.path.join(k['dir'], 'spec.lm'))}  (sha256 {k['key']}, traced just now)")
        print(f"  prover {prover}")
        if v.ok:
            print(f"  {v.detail}")
            print(f"  claim  {_relative(os.path.join(k['dir'], 'CLAIM.bend'))}  "
                  f"({len(v.cand.defs)} tensors in {v.launches} launches)")
            if a.save:
                from . import verify
                verify._write(os.path.join(k["dir"], "candidate.cu"), cuda)
                print(f"  saved  {_relative(os.path.join(k['dir'], 'candidate.cu'))}: running the script now "
                      "proves it again and runs it on the GPU")
            if prover_overlay.has_local_edits():
                print("  This proof used your prover edits. If they are general, `lemma prover diff` is the "
                      "patch for a Tier 1 PR (CONTRIBUTING.md).")
            return PROVED
        print(f"  stage  {v.stage}")
        print(f"  {v.detail}")
        if v.rejection:
            print()
            print(v.rejection.rstrip())
        if v.stage != "front-end":
            for name in ("LAWS.bend", "PROOF.skeleton.bend"):
                p = os.path.join(k["dir"], name)
                if os.path.isfile(p):
                    print(f"  wrote  {_relative(p)}")
        print()
        print("If the CUDA is right and the prover cannot follow it (a false negative): rewrite it closer to the "
              "spec, or write the proof yourself in PROOF.bend in the kernel dir (it is replayed), or teach "
              "the prover: `lemma prover init`, edit .lemma/prover/, then rerun with --prover .lemma/prover.")
        return REFUSED
    finally:
        if a.prover is not None:
            if saved_env is None:
                os.environ.pop("LEMMA_PROVER_DIR", None)
            else:
                os.environ["LEMMA_PROVER_DIR"] = saved_env


_TYPE = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)=(?P<dtype>f32|i32|i64)\[(?P<shape>[0-9, ]*)\](?:<(?P<bound>[0-9]+))?\Z")


def _inputs(specs: list[str]) -> dict[str, tuple]:
    """`x=f32[8,128]` and `ids=i32[16]<50000` (or i64, for PyTorch) as xla.prove_pair's inputs."""
    out = {}
    for text in specs:
        m = _TYPE.match(text.replace(" ", ""))
        if m is None:
            raise ValueError(f"--input {text!r}: write NAME=f32[d0,d1,...], or NAME=i32[d0,...]<BOUND "
                             "(i64 for PyTorch)")
        shape = tuple(int(n) for n in m["shape"].split(",") if n)
        if m["name"] in out:
            raise ValueError(f"--input {m['name']} is given twice")
        if m["dtype"] == "f32":
            if m["bound"] is not None:
                raise ValueError(f"--input {text!r}: only an index (i32, i64) input takes a bound")
            out[m["name"]] = (shape, "real")
        else:
            if m["bound"] is None:
                raise ValueError(f"--input {text!r}: an index input needs <BOUND, every value below it")
            out[m["name"]] = (shape, "index", int(m["bound"]), m["dtype"])
    return out


def _function(ref: str):
    """`FILE.py:NAME`, or `FILE.py` defining one public function, as (function, module); the
    module is run as a library (not as __main__)."""
    import importlib.util
    import inspect
    path, name = ref, None
    if not Path(ref).is_file() and ":" in ref:
        path, _, name = ref.rpartition(":")
    file = Path(path).resolve()
    if not file.is_file():
        raise ValueError(f"no such file: {path}")
    sys.path.insert(0, str(file.parent))
    spec = importlib.util.spec_from_file_location(f"_lemma_equiv_{abs(hash(str(file)))}", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if name is None:
        own = [n for n, f in vars(module).items() if inspect.isfunction(f) and not n.startswith("_")
               and f.__module__ == module.__name__]
        if len(own) != 1:
            raise ValueError(f"{path} defines {len(own)} functions ({', '.join(own) or 'none'}): "
                             f"name one as {path}:FUNCTION")
        name = own[0]
    fn = getattr(module, name, None)
    if not callable(fn):
        raise ValueError(f"{path} defines no function {name}")
    torch = sys.modules.get("torch")
    if inspect.isclass(fn) and torch is not None and issubclass(fn, torch.nn.Module):
        fn = fn().eval()                    # a PyTorch module, made with no arguments
    return fn, module


def _framework(*modules) -> str | None:
    """"torch" when the files use PyTorch and not JAX, "jax" when they use JAX and not PyTorch
    (or neither), None when they use both: then --framework says which semantics to read."""
    import types
    roots = {v.__name__.partition(".")[0] for m in modules for v in vars(m).values() if isinstance(v, types.ModuleType)}
    roots |= {getattr(v, "__module__", "").partition(".")[0] for m in modules for v in vars(m).values()}
    if "torch" in roots and "jax" in roots:
        return None
    return "torch" if "torch" in roots else "jax"


def _module_inputs(module) -> list[str]:
    """A module's `INPUTS` as --input flags: {name: shape} for FP32, or {name: "i32[16]<1000"}."""
    given = getattr(module, "INPUTS", None)
    if given is None:
        return []
    if not isinstance(given, dict):
        raise ValueError(f"INPUTS in {module.__file__} is not a dict of name: shape")
    out = []
    for n, v in given.items():
        if isinstance(v, str):
            out.append(f"{n}={v}")
        else:
            out.append(f"{n}=f32[{','.join(str(int(d)) for d in v)}]")
    return out


def _refused(e, candidate: str, reference: str, shown: str) -> None:
    print(f"REFUSED  {candidate}  against  {reference}")
    if shown:
        print(f"  inputs {shown}")
    # The gate's explanation speaks of a spec and CUDA; here both sides are JAX.
    why = (str(e).replace("equal to the spec", "equal to the reference")
           .replace("Your CUDA, as read back:", "The candidate, as read:")
           .replace("The spec:", "The reference:").replace("the spec", "the reference"))
    lines = [ln for ln in why.rstrip().splitlines() if ln.strip(" ^")]     # no runs of carets
    print("  " + "\n".join(ln if len(ln) < 2000 else ln[:2000] + " ..." for ln in lines))


def _proved(pair, candidate: str, reference: str, shown: str, save: str | None) -> None:
    from . import core
    print(f"PROVED  {candidate}  equals  {reference}")
    print(f"  inputs    {shown}")
    print("  meaning   the same real numbers at every output index, at these shapes; FP32 results "
          "may still differ by rounding")
    print(f"  reference {len(pair.reference.defs)} tensors, cost {core.cost(pair.reference):,} scalar ops")
    print(f"  candidate {len(pair.candidate.defs)} tensors, cost {core.cost(pair.candidate):,} scalar ops")
    if save:
        out = Path(save)
        out.mkdir(parents=True, exist_ok=True)
        torch_pair = hasattr(pair, "reference_program")
        ext, what = (".aten", "both Core ATen graphs") if torch_pair else (".mlir", "both StableHLO texts")
        (out / f"reference{ext}").write_text(str(pair.reference_program) if torch_pair else pair.reference_text)
        (out / f"candidate{ext}").write_text(str(pair.candidate_program) if torch_pair else pair.candidate_text)
        (out / "reference.lm").write_text(pair.reference.text())
        (out / "candidate.lm").write_text(pair.candidate.text())
        (out / "CLAIM.bend").write_text(pair.result.claim)
        print(f"  saved     {_relative(str(out))}: {what}, both programs as read, CLAIM.bend")


_HINT = ("Not proved is not proved different: the prover may lack a rule for a rewrite that is right "
         "(a false negative). Swapping the two sides can help, as the proof search is not symmetric.")


def _is_file_form(rest: list[str]) -> bool:
    first = rest[0] if rest else ""
    return not re.search(r"\s", first) and (first.endswith(".py") or bool(re.search(r"\.py:[A-Za-z_]\w*$", first)))


def cmd_equiv(a) -> int:
    from . import prove
    if prove.bend_binary() is None:
        print("lemma: Bend was not found, so nothing can be proved. Install it: "
              "curl -fsSL https://bend-lang.com/install.sh | sh (or set LEMMA_BEND)", file=sys.stderr)
        return ERROR
    if _is_file_form(a.rest):
        f = argparse.ArgumentParser(prog="lemma equiv")
        f.add_argument("reference")
        f.add_argument("candidate")
        f.add_argument("--input", action="append", default=[])
        f.add_argument("--save")
        f.add_argument("--framework", choices=("torch", "jax"))
        b = f.parse_args(a.rest)
        b.input, b.save = a.input + b.input, b.save or a.save
        b.framework = b.framework or a.framework
        return _equiv_files(b)
    if not _have_jax():
        return ERROR
    return _equiv_commands(a)


def _have_jax() -> bool:
    try:
        import jax  # noqa: F401
    except ImportError:
        print('lemma: JAX is not installed: pip install "lemma-ml[xla]"', file=sys.stderr)
        return False
    return True


def _equiv_files(a) -> int:
    from . import verify, xla
    try:
        (reference, ref_module), (candidate, cand_module) = _function(a.reference), _function(a.candidate)
        # The shapes: --input flags, else INPUTS in the reference file, else in the candidate's.
        inputs = _inputs(a.input or _module_inputs(ref_module) or _module_inputs(cand_module))
        if not inputs:
            raise ValueError("give the input shapes: --input NAME=f32[...] per argument, or a dict "
                             "INPUTS = {name: shape} in the reference file")
    except Exception as e:                                  # noqa: BLE001 (the user's files)
        print(f"lemma: {e}", file=sys.stderr)
        return ERROR
    shown = ", ".join(f"{n} {'f32' if v[1] == 'real' else v[3]}{list(v[0])}" + (f"<{v[2]}" if len(v) > 2 else "")
                      for n, v in inputs.items())
    framework = a.framework or _framework(ref_module, cand_module)
    if framework is None:
        print("lemma: the files use both PyTorch and JAX, whose operations mean different things (transpose(0, 1) "
              "swaps two axes in PyTorch and is the identity permutation in JAX): say which with "
              "--framework torch or --framework jax", file=sys.stderr)
        return ERROR
    print(f"framework {'PyTorch: torch.export, read in Core ATen' if framework == 'torch' else 'JAX: jax.jit, read in StableHLO'}")
    if framework == "torch":
        return _equiv_torch(a, reference, candidate, inputs, shown)
    if not _have_jax():
        return ERROR
    if any(len(v) > 3 and v[3] == "i64" for v in inputs.values()):
        print("lemma: JAX index inputs are i32", file=sys.stderr)
        return ERROR
    inputs = {n: v[:3] for n, v in inputs.items()}
    try:
        pair = xla.prove_pair(reference, candidate, inputs)
    except xla.Unread as e:
        print(f"lemma: the reference {a.reference} is not read, so there is nothing to compare with:\n  {e}",
              file=sys.stderr)
        return ERROR
    except verify.Rejected as e:
        _refused(e, a.candidate, a.reference, shown)
        print()
        print(_HINT)
        return REFUSED
    except Exception:                                       # noqa: BLE001 (JAX tracing the user's code)
        traceback.print_exc()
        print("\nlemma: lowering a function with jax.jit failed", file=sys.stderr)
        return ERROR
    _proved(pair, a.candidate, a.reference, shown, a.save)
    return PROVED


def _equiv_torch(a, reference, candidate, inputs, shown) -> int:
    """`lemma equiv REF.py CAND.py` for two PyTorch functions (or modules): each exported at
    example tensors of the given shapes, read by the Core ATen reader, and proved equal."""
    from . import torch as lt, verify
    try:
        import torch
    except ImportError:
        print("lemma: PyTorch is not installed: pip install torch", file=sys.stderr)
        return ERROR
    import inspect
    # the example tensors in the order of the reference's arguments, by name
    fn = reference.forward if isinstance(reference, torch.nn.Module) else reference
    names = [n for n, p in inspect.signature(fn).parameters.items()
             if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    unknown, missing = sorted(set(inputs) - set(names)), [n for n in names if n not in inputs]
    if unknown or missing:
        print(f"lemma: the reference takes ({', '.join(names)})"
              + (f"; no argument {', '.join(unknown)}" if unknown else "")
              + (f"; no shape for {', '.join(missing)}" if missing else ""), file=sys.stderr)
        return ERROR
    if isinstance(reference, torch.nn.Module) and isinstance(candidate, torch.nn.Module):
        # two modules made with no arguments hold different random weights: the candidate
        # takes the reference's, and the claim is about the same weights
        try:
            candidate.load_state_dict(reference.state_dict())
        except Exception as e:                              # noqa: BLE001 (the user's modules)
            print(f"lemma: the candidate module cannot take the reference's weights: {e}", file=sys.stderr)
            return ERROR
    args = []
    for shape, kind, *rest in (inputs[n] for n in names):
        if kind == "real":
            args.append(torch.randn(shape, dtype=torch.float32))
        else:
            bound, dtype = rest
            args.append(torch.randint(0, bound, shape, dtype=torch.int64 if dtype == "i64" else torch.int32))
    bounds = {n: v[2] for n, v in inputs.items() if v[1] == "index"}
    try:
        pair = lt.prove_pair(reference, candidate, args, bounds=bounds)
    except lt.Unread as e:
        print(f"lemma: the reference {a.reference} is not read, so there is nothing to compare with:\n  {e}",
              file=sys.stderr)
        return ERROR
    except verify.Rejected as e:
        _refused(e, a.candidate, a.reference, shown)
        print()
        print(_HINT)
        return REFUSED
    except Exception:                                       # noqa: BLE001 (torch.export on the user's code)
        traceback.print_exc()
        print("\nlemma: exporting a function with torch.export failed", file=sys.stderr)
        return ERROR
    _proved(pair, a.candidate, a.reference, shown, a.save)
    return PROVED


def _equiv_commands(a) -> int:
    """`lemma equiv CMD CMD`: run both commands unchanged, and prove what the second compiles
    equal to what the first compiles, function by function."""
    import shlex
    import tempfile
    from . import capture, verify, xla
    try:
        first, second = capture.split(a.rest)
        bounds = {}
        for text in a.bound:
            name, _, value = text.partition("=")
            bounds[name] = int(value)
    except ValueError as e:
        print(f"lemma: {e}", file=sys.stderr)
        return ERROR
    work = Path(a.save) if a.save else Path(tempfile.mkdtemp(prefix="lemma-equiv-"))
    runs = []
    for label, command in (("reference", first), ("candidate", second)):
        print(f"running {label}: {shlex.join(command)}", flush=True)
        try:
            stop = None
            if a.fn:
                ref_name, _, cand_name = a.fn.partition(":")
                stop = ref_name if label == "reference" else (cand_name or ref_name)
            r = capture.run(command, work / label / "dump", stop, a.timeout)
        except (OSError, TimeoutError) as e:
            print(f"lemma: {e}", file=sys.stderr)
            return ERROR
        if r.returncode not in (None, 0) and not r.modules:
            tail = "\n".join(r.log.strip().splitlines()[-15:])
            print(f"lemma: {shlex.join(command)} exited with {r.returncode} before compiling anything:\n{tail}",
                  file=sys.stderr)
            return ERROR
        runs.append(r)
    try:
        todo = capture.pairs(runs[0], runs[1], a.fn)
    except LookupError as e:
        print(f"lemma: {e}", file=sys.stderr)
        return ERROR
    verdicts = []
    for name, ref, cand in todo:
        print()
        where = work / "pairs" / re.sub(r"\W", "_", name)
        try:
            pair = xla.prove_texts(ref.text, cand.text, bounds,
                                   (f"the reference's {ref.name}", f"the candidate's {cand.name}"))
        except xla.Unread as e:
            print(f"SKIPPED  {name}: {e}")
            verdicts.append(None)
            continue
        except verify.Rejected as e:
            _refused(e, f"candidate {cand.name}", f"reference {ref.name}", "")
            verdicts.append(False)
            continue
        shown = ", ".join(f"{i.name} {'f32' if i.kind == 'real' else 'i32'}{list(i.shape)}"
                          + (f"<{i.bound}" if i.kind == "index" else "") for i in pair.reference.inputs)
        _proved(pair, f"candidate {cand.name}", f"reference {ref.name}", shown, str(where) if a.save else None)
        verdicts.append(True)
    print()
    print(f"{verdicts.count(True)} proved, {verdicts.count(False)} refused, {verdicts.count(None)} not read "
          f"(dumps in {_relative(str(work))})")
    print("Both runs lowered matrix products at precision HIGHEST (JAX_DEFAULT_MATMUL_PRECISION), the only "
          "precision Lemma reads.")
    if False in verdicts:
        print(_HINT)
        return REFUSED
    return PROVED if True in verdicts else ERROR


def cmd_prover(a) -> int:
    from . import prover_overlay
    target = Path(a.dir).expanduser().resolve() if a.dir else prover_overlay.default_prover_dir()
    if a.action == "init":
        prover_overlay.propose_proof(target, overwrite=a.overwrite, _quiet=True)
        prover_overlay.reset_prover()        # this process only made the files; it proves nothing
        print(f"Tier 1 prover overlay at {_relative(str(target))}. Editable files:")
        for m in prover_overlay.TIER1_PY_MODULES:
            print(f"  {_relative(str(target / (m + '.py')))}")
        for b in prover_overlay.TIER1_BEND_LIBRARIES:
            print(f"  {_relative(str(target / 'bend' / b))}")
        print(f"It is used only when asked for: lemma verify ... --prover {_relative(str(target))}\n"
              "Its Python runs in a separate process that returns proof text; Lemma builds the claim "
              "itself and Bend checks it, so an edit can make a proof fail but cannot make a false one pass.")
        return 0
    if not target.is_dir():
        print(f"lemma: no prover overlay at {target}", file=sys.stderr)
        return ERROR
    out = prover_overlay.prover_diff(target)
    print(out, end="") if out else print("no edits", file=sys.stderr)
    return 0


def cmd_rules(_a) -> int:
    from . import llm
    print(llm._instructions().rstrip())
    print("\nFor a kernel spec'd as a loop read once for all its rows (`lemma spec` says so):")
    print(llm.LOOPS.rstrip())
    return 0


def cmd_guide(_a) -> int:
    print((Path(__file__).parent / "AGENT_GUIDE.md").read_text(), end="")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lemma", description="Lemma's verifier from the command line. "
                                "Run `lemma guide` for how an agent uses it.")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("spec", help="trace a script and print the spec of each compiled kernel")
    s.add_argument("script", help="a Python file that calls its lm.compile'd functions")
    s.add_argument("--kernel", help="function name, NAME-HASH or HASH: print this kernel's spec and stop")
    s.add_argument("--all", action="store_true", help="print every kernel's spec, not only their paths")
    s.set_defaults(run=cmd_spec)

    v = sub.add_parser("verify", help="prove a CUDA file equal to one kernel's spec (exit 0 proved, 1 refused)")
    v.add_argument("script", help="a Python file that calls its lm.compile'd functions")
    v.add_argument("cuda", help="the CUDA to prove")
    v.add_argument("--kernel", help="function name, NAME-HASH or HASH (default: the first kernel traced)")
    v.add_argument("--prover", metavar="DIR", help="use the Tier 1 prover overlay in DIR (see `lemma prover`)")
    v.add_argument("--save", action="store_true", help="when proved, save it as the kernel's candidate.cu, "
                   "so that running the script uses it")
    v.set_defaults(run=cmd_verify)

    e = sub.add_parser("equiv", help="prove two JAX (or PyTorch) programs compute the same reals (exit 0 proved, 1 refused)",
                       description="lemma equiv [OPTIONS] CMD CMD: run your command and the optimized one "
                                   "unchanged (quoted or not) and prove each function the second compiles "
                                   "equal to the first's. Or: lemma equiv REF.py[:FN] CAND.py[:FN] [--input ...]")
    e.add_argument("--fn", metavar="NAME[:NAME]", help="the jitted function to compare (the candidate's own "
                   "name after a colon); the runs stop once it is compiled")
    e.add_argument("--bound", action="append", default=[], metavar="ARG=N",
                   help="an int32 argument holds indices below N")
    e.add_argument("--timeout", type=float, help="seconds each command may run")
    e.add_argument("--input", action="append", default=[], metavar="NAME=f32[d0,...]",
                   help="file form: one per argument, by parameter name: NAME=f32[d0,d1,...], or "
                        "NAME=i32[d0,...]<BOUND for indices below BOUND (i64 too, for PyTorch)")
    e.add_argument("--framework", choices=("torch", "jax"), help="file form: read the files as PyTorch or as JAX "
                   "(needed when they import both)")
    e.add_argument("--save", metavar="DIR", help="keep the dumps, and for each proved pair both StableHLO "
                   "texts, both programs as read, and CLAIM.bend, in DIR")
    e.add_argument("rest", nargs=argparse.REMAINDER, help="the two commands (or the two files)")
    e.set_defaults(run=cmd_equiv)

    pr = sub.add_parser("prover", help="the local Tier 1 prover overlay, for verifier false negatives")
    pr.add_argument("action", choices=("init", "diff"))
    pr.add_argument("dir", nargs="?", help="overlay directory (default .lemma/prover)")
    pr.add_argument("--overwrite", action="store_true", help="init: reset the files to Lemma's own")
    pr.set_defaults(run=cmd_prover)

    sub.add_parser("rules", help="print the CUDA Lemma reads and the rewrites it proves").set_defaults(run=cmd_rules)
    sub.add_parser("guide", help="print the guide for coding agents").set_defaults(run=cmd_guide)
    sub.add_parser("doctor", help="say which outside tools are found").set_defaults(run=None)
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    from .capture import LAUNCHERS
    head = argv[0].split("=")[0] if argv else ""
    if argv and (LAUNCHERS.match(argv[0].split()[0] if argv[0].strip() else "")
                 or head in ("--fn", "--bound", "--timeout", "--save")):
        argv = ["equiv", *argv]             # `lemma [--fn f] python a.py ... python b.py ...`
    if argv and argv[0] == "equiv":
        script_args = []                    # every `--` belongs to the two commands
    else:
        # Everything after the first `--` belongs to the script.
        script_args = argv[argv.index("--") + 1:] if "--" in argv else []
        argv = argv[:argv.index("--")] if "--" in argv else argv
    a = parser().parse_args(argv)
    a.args = script_args
    if a.command in (None, "doctor"):
        from .__main__ import doctor
        return doctor()
    return a.run(a)
