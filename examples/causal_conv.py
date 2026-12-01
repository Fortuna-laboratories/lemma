"""Time-parallel and one-token evaluations of two causal convolutions.

Each token can itself be a batch of independent signals. The tuple returned
by the geometric convolution holds every output followed by its continuation
state. Pass zero for the state at the start of a new signal.
"""


def geometric_parallel(tokens, decay, gain, initial):
    """Direct convolution with taps gain * decay**lag and an incoming state.

    The taps are shared filter coefficients. Each output independently reads
    its entire input prefix, giving N*(N+1)/2 token reads for N outputs.
    """
    powers = [1.0]
    for _ in tokens:
        powers.append(decay * powers[-1])

    outputs = []
    last = initial
    for t in range(len(tokens)):
        # Each row reads only the inputs, the kernel coefficients and the seed.
        last = initial * powers[t + 1]
        for j in range(t + 1):
            last = last + tokens[j] * powers[t - j]
        outputs.append(gain * last)
    return (*outputs, last)


def geometric_step(token, decay, gain, state):
    """Consume one token, emit its output and hand the new state to the caller."""
    state = token + decay * state
    return gain * state, state


def geometric_stream(tokens, decay, gain, initial):
    """Use one state tensor and read each input token once."""
    state = initial
    outputs = []
    for token in tokens:
        output, state = geometric_step(token, decay, gain, state)
        outputs.append(output)
    return (*outputs, state)


def fir_parallel(tokens, taps, older, previous):
    """Fixed-width convolution, with older and previous as the left padding."""
    w0, w1, w2 = taps
    padded = (older, previous, *tokens)
    return tuple(w0 * cur + w1 * prev + w2 * old
                 for old, prev, cur in zip(padded, padded[1:], padded[2:]))


def fir_cache(older, previous, taps):
    """Contributions already known for the next two output positions."""
    _, w1, w2 = taps
    return w1 * previous + w2 * older, w2 * previous


def fir_step(token, taps, pending, following):
    """Transposed FIR form. Only the current token and two cache entries are read."""
    w0, w1, w2 = taps
    return w0 * token + pending, w1 * token + following, w2 * token
