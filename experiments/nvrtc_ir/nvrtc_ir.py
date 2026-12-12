"""PROTOTYPE: read the LLVM IR that NVIDIA's own front end makes of a CUDA kernel.

NVRTC has no supported way to hand out readable IR: `-dlto` + `nvrtcGetLTOIR` returns an opaque
container, and the `-dump-nvvmir` / `--emit-llvm-bc` switches inside the library are refused.
But NVRTC's front end does build an ordinary LLVM bitcode module (NVVM IR, LLVM 7.0.1 dialect)
and passes it to its optimizer in memory. This tool compiles a text with NVRTC in a child
process, then looks through that process's memory for bitcode, cuts each module to its length
and disassembles it with the stock `llvm-dis`. The module with the kernels is the front end's
output before any optimisation: every template, macro, lambda, `sizeof` and layout is already
decided by NVIDIA's compiler, and loops, types and `noalias` (restrict) are still there.

    python experiments/nvrtc_ir/nvrtc_ir.py kernel.cu            # cleaned IR (helpers inlined, SSA)
    python experiments/nvrtc_ir/nvrtc_ir.py kernel.cu --raw      # exactly what the front end made
    python experiments/nvrtc_ir/nvrtc_ir.py --survey             # all benchmark kernels + vocabulary

This is an experiment, not part of the verifier, and nothing in `lemma/` uses it. Know before
building on it:

- It reads another library's memory. That relies on NVRTC internals that may change with any
  release, and NVIDIA's licence (License.txt in the wheel) says "You may not reverse engineer,
  decompile or disassemble" the SDK. Whether this is acceptable is for the project to decide.
- That the module found is the one NVRTC goes on to compile is inferred, not verified. Feeding
  it to the standalone libnvvm gives PTX of the same shape, but not the same text, because
  NVRTC also links its builtin modules (`__ldg`, `expf`, the shuffles), which this does not.
- The text printed is not NVVM IR as NVIDIA wrote it: the bitcode is LLVM 7.0.1, and
  `llvm-dis` 18 upgrades it on reading (typed pointers become `ptr`). Without `--raw` it has
  also been through stock `opt`, which a verifier built on this would have to trust.
- A global's initialiser may not be the source's: `static constexpr int NUM_ELTS = 2` comes
  out as `constant i32 0` in vllm-silu-and-mul (its uses are folded to 2). Unexplained.
- A text NVRTC rejects gives no IR. The clang sibling of this, with no licence question, is
  `clang -x cuda --cuda-device-only -emit-llvm`, at the price of clang's layout, not NVIDIA's.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PRODUCTION = os.path.join(HERE, "..", "..", "benchmarks", "production")
sys.path.insert(0, PRODUCTION)
import nvrtc_check  # noqa: E402

MAGIC = b"BC\xc0\xde"
TOP_BLOCKS = {0, 8, 13, 23, 25}       # BLOCKINFO, MODULE, IDENTIFICATION, STRTAB, SYMTAB
CLEAN = "always-inline,function(sroa,instsimplify,simplifycfg)"


def tool(name: str) -> str:
    for cand in (name + "-18", name):
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError(f"{name} (LLVM) is not installed")


def bitcode_length(data: bytes) -> int:
    """Bytes of the bitcode stream starting at data[0], found by walking its top-level blocks."""
    pos = 32

    def bits(n: int) -> int:
        nonlocal pos
        v = 0
        for i in range(n):
            v |= ((data[(pos + i) >> 3] >> ((pos + i) & 7)) & 1) << i
        pos += n
        return v

    def vbr(n: int) -> int:
        v = shift = 0
        while True:
            x = bits(n)
            v |= (x & ((1 << (n - 1)) - 1)) << shift
            shift += n - 1
            if not x >> (n - 1):
                return v

    end = 4
    while (pos >> 3) + 12 <= len(data):
        if bits(2) != 1:                # ENTER_SUBBLOCK at abbreviation width 2
            break
        block = vbr(8)
        vbr(4)
        pos = (pos + 31) & ~31
        words = bits(32)
        if block not in TOP_BLOCKS or words == 0 or (pos >> 3) + 4 * words > len(data):
            break
        pos += 32 * words
        end = pos >> 3
    return end


# ---------------------------------------------------------------- the child: compile and look

def _modules_in_memory() -> list[bytes]:
    out = []
    with open("/proc/self/mem", "rb", 0) as mem:
        for line in open("/proc/self/maps").read().splitlines():
            m = re.match(r"([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \S+\s*(.*)", line)
            if not m or not m[3].startswith("rw") or m[4] not in ("", "[heap]"):
                continue
            lo, hi = int(m[1], 16), int(m[2], 16)
            try:
                mem.seek(lo)
                data = mem.read(hi - lo)
            except (OSError, ValueError, OverflowError):
                continue
            for hit in re.finditer(MAGIC, data):
                blob = data[hit.start():hit.start() + (1 << 24)]
                try:
                    n = bitcode_length(blob)
                except IndexError:
                    continue
                if n > 4:
                    out.append(blob[:n])
    return out


def _worker(path: str, outdir: str, std: str, arch: str) -> None:
    src = open(path).read()
    lib = ctypes.CDLL(nvrtc_check.library())
    before = {hashlib.sha1(b).hexdigest() for b in _modules_in_memory()}
    prog = ctypes.c_void_p()
    lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"kernel.cu", 0, None, None)
    opts = [f"--std={std}".encode(), f"--gpu-architecture={arch}".encode(),
            *(b"-I" + d.encode() for d in nvrtc_check.include_dirs())]
    rc = lib.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
    n = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
    buf = ctypes.create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, buf)
    files = []
    if rc == 0:
        seen = set(before)
        for blob in _modules_in_memory():
            h = hashlib.sha1(blob).hexdigest()
            if h not in seen:
                seen.add(h)
                files.append(os.path.join(outdir, h[:12] + ".bc"))
                open(files[-1], "wb").write(blob)
    print(json.dumps({"rc": rc, "log": buf.value.decode(errors="replace"), "files": files}))


# ---------------------------------------------------------------- the parent

class Refused(Exception):
    pass


def front_end_ir(path: str, std: str = "c++14", arch: str = "sm_90") -> str:
    """The LLVM IR (text) NVRTC's front end made of the CUDA text at `path`, unoptimised."""
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", path, tmp, std, arch],
                             capture_output=True, text=True)
        try:
            res = json.loads(run.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            raise Refused(f"the NVRTC child died: {run.stderr.strip()[-300:]}")
        if res["rc"] != 0:
            raise Refused("NVRTC rejects the text: " + res["log"].strip()[:300])
        found = []
        for bc in res["files"]:
            dis = subprocess.run([tool("llvm-dis"), bc, "-o", "-"], capture_output=True, text=True)
            text = dis.stdout
            # The user's module: the cuda triple, and kernels named in nvvm.annotations.
            if dis.returncode == 0 and 'target triple = "nvptx64-nvidia-cuda"' in text \
                    and kernels(text):
                found.append(text)
        if not found:
            raise Refused("no module with a kernel was left in NVRTC's memory")
        if len(found) > 1:
            raise Refused(f"{len(found)} different modules with kernels were found; not guessing which")
        return re.sub(r"^; ModuleID = .*\n", "", found[0])


def clean(ir: str, passes: str = CLEAN) -> str:
    """Stock LLVM: inline the always-inline helpers, promote locals to SSA values."""
    run = subprocess.run([tool("opt"), f"-passes={passes}", "-strip-debug", "-S", "-", "-o", "-"],
                         input=ir, capture_output=True, text=True)
    if run.returncode != 0:
        raise Refused("opt: " + run.stderr.strip()[:300])
    return re.sub(r"^; ModuleID = .*\n", "", run.stdout)


def kernels(ir: str) -> list[str]:
    """Names nvvm.annotations marks as kernels (alignments and launch bounds share the entry)."""
    return re.findall(r'^!\d+ = !\{ptr @("[^"]+"|[^\s,]+),[^\n]*!"kernel", i32 1[,}]', ir, re.M)


def reachable(ir: str) -> dict[str, list[str]]:
    """Bodies (instruction lines) of the functions the kernels reach, by name."""
    bodies = {}
    for m in re.finditer(r"^define [^@]*@([^\s(]+)\(.*?\{\n(.*?)^\}", ir, re.S | re.M):
        bodies[m[1].strip('"')] = [ln.strip() for ln in m[2].splitlines()
                                  if ln.strip() and not ln.strip().startswith(";") and not re.match(r"^\S+:\s*(;.*)?$", ln.strip())]
    seen, todo = {}, [k.strip('"') for k in kernels(ir)]
    while todo:
        f = todo.pop()
        if f in seen or f not in bodies:
            continue
        seen[f] = bodies[f]
        for ln in bodies[f]:
            todo += [c.strip('"') for c in re.findall(r"@([^\s(,)]+)", ln)]
    return seen


def vocabulary(ir: str) -> tuple[collections.Counter, collections.Counter]:
    """(opcodes, called names that have no body here) over what the kernels reach."""
    funcs = reachable(ir)
    ops, calls = collections.Counter(), collections.Counter()
    for body in funcs.values():
        for ln in body:
            ln = re.sub(r"^%\S+ = ", "", ln)
            op = ln.split()[0]
            if op in ("tail", "musttail", "notail"):
                op = "call"
            if op in ("icmp", "fcmp"):
                op += " " + next(t for t in ln.split()[1:] if t not in ("fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc"))
            ops[op] += 1
            if op in ("call", "invoke"):
                m = re.search(r"@([^\s(]+)\(", ln)
                asm = re.search(r'\basm (?:sideeffect |alignstack |inteldialect )*"([^"]*)"', ln)
                if asm:                 # inline PTX: name it by its instructions
                    words = re.findall(r"(?:^|[;{}]|@\w+)\s*([a-z][a-z0-9_.]*)\b", asm[1].replace("\\0A", ";").replace("\\09", " "))
                    name = "inline PTX: " + " ".join(dict.fromkeys(w for w in words if w))[:60]
                else:
                    name = m[1].strip('"') if m else "<indirect>"
                if name not in funcs:
                    calls[name] += 1
    return ops, calls


def survey(std: str) -> None:
    rows, ops_k, calls_k, ops_n = [], collections.Counter(), collections.Counter(), collections.Counter()
    names = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(PRODUCTION, "*", "kernel.cu")))
    for name in names:
        path = os.path.join(PRODUCTION, name, "kernel.cu")
        meta = os.path.join(PRODUCTION, name, "meta.json")
        dialect = json.load(open(meta)).get("std", std) if os.path.isfile(meta) else std   # as the NVRTC gate does
        try:
            ir = clean(front_end_ir(path, dialect))
            ops, calls = vocabulary(ir)
            n = sum(ops.values())
            rows.append((name, "ir", f"{len(kernels(ir))} kernel(s), {n} instructions, {len(ops)} opcodes"))
            for o, c in ops.items():
                ops_k[o] += 1
                ops_n[o] += c
            for c in calls:
                calls_k[c] += 1
        except Refused as e:
            rows.append((name, "none", str(e).splitlines()[0][:110]))
        print(f"  {rows[-1][1]:5s} {name:42s} {rows[-1][2]}", flush=True)
    got = sum(r[1] == "ir" for r in rows)
    print(f"\n{got}/{len(rows)} kernels give IR\n")
    print("opcodes (kernels using it, total uses):")
    for o, k in sorted(ops_k.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {o:22s} {k:3d} {ops_n[o]:7d}")
    print("\ncalled without a body (kernels using it):")
    for c, k in sorted(calls_k.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {c:60s} {k:3d}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(*sys.argv[2:6])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?")
    ap.add_argument("--raw", action="store_true", help="the front end's module, untouched")
    ap.add_argument("--survey", action="store_true", help="every benchmark kernel, and the IR vocabulary they use")
    ap.add_argument("--std", default="c++14")
    ap.add_argument("-o", "--output")
    args = ap.parse_args()
    if args.survey:
        survey(args.std)
        return
    if not args.path:
        ap.error("give a .cu file or --survey")
    try:
        ir = front_end_ir(args.path, args.std)
        ir = ir if args.raw else clean(ir)
    except Refused as e:
        sys.exit(f"nvrtc_ir: {e}")
    if args.output:
        open(args.output, "w").write(ir)
    else:
        sys.stdout.write(ir)


if __name__ == "__main__":
    main()
