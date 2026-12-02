"""Sum the previous three rows for every token with a full history."""


def replay(x):
    rows = []
    for end in range(3, x.shape[1]):
        rows.append(x[:, end - 3:end].sum(1))
    return tuple(rows)
