"""FlashInfer chain_speculative_sampling (Leviathan et al. 2023 / Chen et al. 2023 speculative sampling), fp32.

Written from the operation's definition (the paper, and flashinfer/sampling.py::chain_speculative_sampling's
docstring), not from the kernel. For each request b and draft position i < n, draft token x = draft_token_ids[b, i]
is accepted with probability

    accept[b, i] = min(1, target_probs[b, i, x] / draft_probs[b, i, x]);

at the first rejected position i (or at the bonus position i = n when every draft is accepted) one token is
drawn from the residual distribution

    residual[b, i, j] = relu(target_probs[b, i, j] - draft_probs[b, i, j]) / sum_k relu(... k ...)

(with draft_probs[b, n, :] := 0 for the bonus position, so residual[b, n] = target_probs[b, n] / sum), and the
positions after it are -1. accepted / emitted counts are added to two int counters.

Lemma cannot state "the output is a sample" (no random sampling with integer outputs, no curand Philox stream,
no data-dependent first-rejection position, no integer outputs or in-place integer +=). This spec therefore states
the two real-valued quantities the random outputs are drawn from: the acceptance probability of every draft token
and the residual distribution at every position (see NOTES.md, spec gaps).
"""
import lemma as lm
import numpy as np

B, N, D = 2, 2, 4100


@lm.compile
def chain_speculative_sampling(draft_probs, draft_token_ids, target_probs):
    # acceptance probability min(1, q / p) at the draft token, written 1 - relu(1 - q / p)
    q = target_probs.narrow(1, 0, N).pick(draft_token_ids)   # [B, N]
    p = draft_probs.pick(draft_token_ids)                      # [B, N]
    accept = 1.0 - (1.0 - q / p).relu()
    # residual distribution relu(q - p) normalised; the bonus position has no draft distribution
    resid_draft = (target_probs.narrow(1, 0, N) - draft_probs).relu()        # [B, N, D]
    resid_bonus = target_probs.narrow(1, N, 1)                               # [B, 1, D]
    return accept, resid_draft / resid_draft.sum(-1, keepdim=True), resid_bonus / resid_bonus.sum(-1, keepdim=True)


lm.manual_seed(0)
_dp = lm.rand(B, N, D)
_tp = lm.rand(B, N + 1, D)
chain_speculative_sampling(_dp / _dp.sum(-1, keepdim=True),
                           lm.tensor(np.array([[3, 4097], [10, 2048]])),
                           _tp / _tp.sum(-1, keepdim=True))
