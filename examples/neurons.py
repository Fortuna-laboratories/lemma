"""Leaky integrate-and-fire neurons: a nonlinear recurrence, one membrane potential per
neuron carried through time. Input rows are current[t], with neurons along axis 1."""


def lif(current, v):
    """Each step the potential leaks to 0.9 of itself, takes the input current, and drops by
    the threshold 1 if it was above the threshold (the neuron fired)."""
    outputs = []
    for row in current:
        v = 0.9 * v + row - (v - 1.0).step()
        outputs.append(v)
    return tuple(outputs)


def gated(a, x, h):
    """A gated linear recurrence (the scan inside Mamba-style state-space layers): each step
    keeps the fraction a[t] of the state and adds x[t]."""
    outputs = []
    for t in range(x.shape[0]):
        h = a[t] * h + x[t]
        outputs.append(h)
    return tuple(outputs)
