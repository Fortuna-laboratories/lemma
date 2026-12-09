import numpy as np, ptx, machine
rng = np.random.default_rng(0)
def load(n): return ptx.read(open(f"k/{n}.ptx").read())

k = load("rowsum"); x = rng.normal(size=(8, 784)).astype(np.float32); ret = np.zeros(8, np.float32)
machine.launch(k, (2,), (4,), {"rowsum_param_0": ret, "rowsum_param_1": x})
print("rowsum", np.abs(ret - x.sum(1)).max())

k = load("cumsum_n"); x = rng.normal(size=(37, 256)).astype(np.float32); ret = np.zeros_like(x)
machine.launch(k, (1,), (256,), {"cumsum_param_0": ret, "cumsum_param_1": x, "cumsum_param_2": 37})
print("cumsum_n", np.abs(ret - x.cumsum(0)).max())

k = load("mm"); A = rng.normal(size=(256, 256)).astype(np.float32); B = rng.normal(size=(256, 256)).astype(np.float32); C = np.zeros_like(A)
machine.launch(k, (2, 2), (256,), {"mm_param_0": C, "mm_param_1": A, "mm_param_2": B})
print("mm (4 of 256 tiles)", np.abs(C[:32, :32] - (A @ B)[:32, :32]).max(), "blocks:", len(k.blocks))
for n in ["rowsum", "cumsum", "mm", "cumsum_n"]:
    k = load(n); print(n, {b.label: b.succ for b in k.blocks.values()})
