from typing import Any
import lemma as lm
from lemma import nn, optim, Tensor, Index, Scalar
import lemma.nn.functional as F

class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    # Any = "one axis, don't care which". This pins only: 4 axes in, 2 out, same batch.
    def __call__[B](self, x: Tensor[B, Any, Any, Any]) -> Tensor[B, Any]:
        x = F.relu(self.l1(x.flatten(1)))
        return self.l2(x)

model = LinearNet()
opt = optim.Adam(model.parameters(), lr=0.001)

@lm.compile(model="openai/gpt-5.4", effort="high")
def step[B](x: Tensor[B, Any, Any, Any], y: Index[Any, B]) -> Scalar:   # labels share x's batch axis
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])
for i in range(10):
    print(i, step(x, y).item())
