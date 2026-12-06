"""Kernels with loops: which does the current CUDA reader read, which does it refuse?"""
import os, sys
os.environ["LEMMA_LLM"] = "0"
from lemma import kernels, cuda
from lemma.core import Def, IBin, IConst, IVar, Input, Program, Read, Sum

N, K = 40, 4
T, C, J = IVar("t"), IVar("c"), IVar("j")
spec = Program([Input("x", (N, K))], [Def("ret", ("t", "c"), (N, K), Sum("j", IBin("+", T, IConst(1)), Read("x", (J, C))))], ["ret"])

def k(body, params=""):
    return (f"// lemma: launch cumsum grid 1 block {K}\n__global__ void cumsum(float* ret, const float* x{params}) {{\n"
            f"    int c = threadIdx.x;\n{body}}}\n")

CASES = {
 "carried float, constant bounds": "    float s = 0.0f;\n    for (int t = 0; t < 40; t++) { s += x[t*4+c]; ret[t*4+c] = s; }\n",
 "index bumped in the loop": "    float s = 0.0f; int i = c;\n    for (int t = 0; t < 40; t++) { s += x[i]; ret[i] = s; i += 4; }\n",
 "pointer bumped in the loop": "    float s = 0.0f; const float* p = x + c; float* q = ret + c;\n    for (int t = 0; t < 40; t++) { s += *p; *q = s; p += 4; q += 4; }\n",
 "while loop": "    float s = 0.0f; int t = 0;\n    while (t < 40) { s += x[t*4+c]; ret[t*4+c] = s; t++; }\n",
 "break out of the loop": "    float s = 0.0f;\n    for (int t = 0; ; t++) { if (t >= 40) break; s += x[t*4+c]; ret[t*4+c] = s; }\n",
 "two at a time": "    float s = 0.0f;\n    for (int t = 0; t < 40; t += 2) { s += x[t*4+c]; ret[t*4+c] = s; s += x[t*4+4+c]; ret[t*4+4+c] = s; }\n",
 "assignment under a condition": "    float s = 0.0f;\n    for (int t = 0; t < 40; t++) { float v = x[t*4+c]; if (t >= 0) s += v; ret[t*4+c] = s; }\n",
 "nested: blocks of 8 rows": "    float s = 0.0f;\n    for (int b = 0; b < 5; b++) for (int r = 0; r < 8; r++) { s += x[(b*8+r)*4+c]; ret[(b*8+r)*4+c] = s; }\n",
}
for name, body in CASES.items():
    try:
        kernels.lift(k(body), spec)
        print(f"read     {name}")
    except Exception as e:
        print(f"REFUSED  {name}: {str(e)[:150]}")
