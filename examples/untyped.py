import lemma as lm
from lemma import nn, optim
import lemma.nn.functional as F

class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def __call__(self, x):                # __call__, not forward: there are no hooks
        x = F.relu(self.l1(x.flatten(1)))
        return self.l2(x)

model = LinearNet()                      # no .to(device): there are no devices
opt = optim.Adam(model.parameters(), lr=0.001)

# The unit that gets compiled to GPU code and proven equal to what's written here.
# No Python branching on tensor values inside it (`if loss > 1:`).
@lm.compile(model="openai/gpt-5.4", effort="high")
def step(x, y):
    opt.zero_grad()
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    opt.step()
    return loss

# Out here is ordinary Python: it runs as usual and is not part of any proof.
x, y = lm.rand(4, 1, 28, 28), lm.tensor([2, 4, 3, 7])   # no dtype: the compiler picks
for i in range(10):
    print(i, step(x, y).item())
