import subprocess, sys, hashlib, re, pathlib
sys.path.insert(0, ".")
import importlib.util
spec = importlib.util.spec_from_file_location("refused", "refused.py")
src = open("refused.py").read()
CASES = eval(src[src.index("CASES = ")+8: src.index("\nfor name")])
NVCC = "/home/sacco/.venvs/lemma-xla/lib/python3.14/site-packages/nvidia/cu13/bin/nvcc"
out = pathlib.Path("variants"); out.mkdir(exist_ok=True)
for i, (name, body) in enumerate(CASES.items()):
    cu = f'extern "C" __global__ void cumsum(float* ret, const float* x) {{\n    int c = threadIdx.x;\n{body}}}\n'
    (out / f"v{i}.cu").write_text(cu)
    subprocess.run([NVCC, "-arch=sm_120", "-ptx", "-O3", str(out / f"v{i}.cu"), "-o", str(out / f"v{i}.ptx")], check=True)
    body_ptx = (out / f"v{i}.ptx").read_text().split("{", 1)[1]
    print(f"v{i} {hashlib.sha1(body_ptx.encode()).hexdigest()[:8]} {len(body_ptx.splitlines()):4d} lines  {name}")
