"""Running totals and a running filter. Input rows are x[t], with channels along axis 1."""


def cumsum(x):
    """Row t of the result is x[0] + ... + x[t], every total written out as its own sum."""
    rows = tuple(x[t] for t in range(x.shape[0]))
    totals = []
    for end in range(1, x.shape[0] + 1):
        totals.append(sum(rows[:end]))
    return tuple(totals)


def smooth(x, state):
    """A running filter: each output is half the one before plus the input row."""
    outputs = []
    for row in x:
        state = 0.5 * state + row
        outputs.append(state)
    return tuple(outputs)
