"""The README training step (examples/untyped.py) against PyTorch, same weights, data and optimizer.

Run from the repo root, Lemma first: it writes the initial weights and the batch that PyTorch loads.

    .venv/bin/python -m examples.benchmark_training --backend lemma
    .venv-torch/bin/python -m examples.benchmark_training --backend torch-eager
    .venv-torch/bin/python -m examples.benchmark_training --backend torch-compile

Each run trains for --steps steps on one fixed batch, reading the loss with .item() every step as
the example does, and prints the losses after 10 and after all steps, the median time of a step
after the first, and the first step on its own (trace, proof and kernel build, or torch.compile).
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np

INIT = Path(__file__).resolve().parent / ".lemma" / "training_init.npz"


def lemma_step():
    import lemma as lm
    from lemma import nn, optim
    import lemma.nn.functional as F

    class LinearNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(784, 128)
            self.l2 = nn.Linear(128, 10)

        def __call__(self, x):
            x = F.relu(self.l1(x.flatten(1)))
            return self.l2(x)

    model = LinearNet()
    opt = optim.Adam(model.parameters(), lr=0.001)

    # The same function as examples/untyped.py, so it finds the same cached, proven CUDA.
    @lm.compile(model="openai/gpt-5.4", effort="high")
    def step(x, y):
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        return loss

    x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])
    np.savez(INIT, w1=model.l1.weight.numpy(), b1=model.l1.bias.numpy(), w2=model.l2.weight.numpy(),
             b2=model.l2.bias.numpy(), x=x.numpy(), y=y.numpy())
    return lambda: step(x, y).item()


def torch_step(compiled):
    import torch
    import torch.nn.functional as F

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    d = np.load(INIT)
    l1, l2 = torch.nn.Linear(784, 128).cuda(), torch.nn.Linear(128, 10).cuda()
    with torch.no_grad():
        for p, key in [(l1.weight, "w1"), (l1.bias, "b1"), (l2.weight, "w2"), (l2.bias, "b2")]:
            p.copy_(torch.from_numpy(d[key]))
    params = [*l1.parameters(), *l2.parameters()]
    opt = torch.optim.Adam(params, lr=0.001, capturable=compiled)
    x = torch.from_numpy(d["x"]).float().cuda()
    y = torch.from_numpy(d["y"]).long().cuda()

    def step(x, y):
        opt.zero_grad()
        loss = F.cross_entropy(l2(F.relu(l1(x.flatten(1)))), y)
        loss.backward()
        opt.step()
        return loss

    if compiled:
        step = torch.compile(step)
    return lambda: step(x, y).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["lemma", "torch-eager", "torch-compile"], required=True)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    run = lemma_step() if args.backend == "lemma" else torch_step(args.backend == "torch-compile")
    losses, times = [], []
    for _ in range(args.steps):
        start = time.perf_counter()
        losses.append(run())
        times.append(time.perf_counter() - start)
    print(json.dumps({"backend": args.backend, "loss_after_10": losses[9], "final_loss": losses[-1],
                      "steps": args.steps, "first_step_s": times[0],
                      "ms_per_step": 1000 * statistics.median(times[1:]), "total_s": sum(times)}))


if __name__ == "__main__":
    main()
