"""The README training step in Lemma, PyTorch and jax.jit, with the same weights, batch and Adam update.

Run Lemma first to save the initial weights and batch for the other backends.

    .venv/bin/python -m examples.benchmark_training --backend lemma
    .venv-torch/bin/python -m examples.benchmark_training --backend torch-eager
    .venv-torch/bin/python -m examples.benchmark_training --backend torch-compile
    .venv-jax/bin/python -m examples.benchmark_training --backend jax

Each run trains for --steps steps on one fixed batch, reading the loss with .item() every step as
the example does, and prints the losses after 10 and after all steps, the median time of a step
after the first, and the first step on its own (including compilation).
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


def jax_step():
    import jax
    import jax.numpy as jnp
    from jax.example_libraries import optimizers
    from examples.jax_benchmark import configure

    configure()
    with np.load(INIT) as data:
        params = tuple(jnp.asarray(data[k], dtype=jnp.float32) for k in ("w1", "b1", "w2", "b2"))
        x = jnp.asarray(data["x"], dtype=jnp.float32)
        y = jnp.asarray(data["y"], dtype=jnp.int32)
    init, update, get_params = optimizers.adam(0.001)
    state = (jnp.int32(0), init(params))
    jax.block_until_ready((state, x, y))

    def loss(params, x, y):
        w1, b1, w2, b2 = params
        h = jax.nn.relu(x.reshape(x.shape[0], -1) @ w1.T + b1)
        log_probs = jax.nn.log_softmax(h @ w2.T + b2)
        return -log_probs[jnp.arange(y.size), y].mean()

    @jax.jit
    def step(state, x, y):
        i, opt_state = state
        value, grads = jax.value_and_grad(loss)(get_params(opt_state), x, y)
        return (i + 1, update(i, grads, opt_state)), value

    def run():
        nonlocal state
        state, value = jax.block_until_ready(step(state, x, y))
        return value.item()

    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["lemma", "torch-eager", "torch-compile", "jax"], required=True)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.backend == "lemma":
        run = lemma_step()
    elif args.backend == "jax":
        run = jax_step()
    else:
        run = torch_step(args.backend == "torch-compile")
    losses, times = [], []
    for _ in range(args.steps):
        start = time.perf_counter()
        losses.append(run())
        times.append(time.perf_counter() - start)
    print(json.dumps({"backend": args.backend, "loss_after_10": losses[9] if args.steps >= 10 else None,
                      "final_loss": losses[-1],
                      "steps": args.steps, "first_step_s": times[0],
                      "ms_per_step": 1000 * statistics.median(times[1:]) if args.steps > 1 else None,
                      "total_s": sum(times)}))


if __name__ == "__main__":
    main()
