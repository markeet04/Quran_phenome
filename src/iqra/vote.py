"""Hypothesis-level fusion of two CTC systems (Phase 2 pilot, declared 2026-12-08, before any score).

Models with different frame rates (w2v-BERT 25 Hz, XLS-R 50 Hz) cannot be averaged frame by frame,
and averaging already dropped phonemes within one family. So each system is decoded on its own and
the two phoneme sequences are combined (ROVER-style):

1. Decode: greedy, blank bias b added to the blank log-posterior. Each emitted token carries a
   confidence: the mean posterior probability of that token over the frames of its run (the
   unbiased posteriors).
2. Align: minimum-edit-distance alignment of the two token sequences (unit costs; ties broken
   match/substitution, then deletion, then insertion, so the alignment is deterministic).
3. Vote, per aligned slot:
   - both systems emit the same token -> keep it;
   - they emit different tokens -> the token with the higher confidence (tie: system 0, W1);
   - only one system emits a token -> keep it if its confidence > theta.
4. Length matching after the vote: theta (default 0.5: keep a token one system alone heard if it is
   more likely there than not) is moved per clip on the grid 0.00 ... 1.00 (step 0.01) so the
   voted length equals the target; ties go to the theta closest to 0.5. Target: the midpoint of the
   two systems' greedy lengths at b, rounded down (the median of two values; the lower median's
   rounding). Uses only the clip's own model outputs.
"""
import numpy as np

from .config import DROP_TOKENS
from .decode import greedy_decode, log_softmax

THETA0 = 0.5
THETA_GRID = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 2)


def tokens_with_confidence(log_post, b, blank_id, id2tok):
    """Greedy tokens at blank bias b, each with its confidence (mean posterior over its run)."""
    lp = np.asarray(log_post, dtype=np.float64)
    x = lp.copy()
    x[:, blank_id] += b
    toks, spans = greedy_decode(x, id2tok, blank_id, DROP_TOKENS)
    tok2id = {t: i for i, t in enumerate(id2tok)}
    p = np.exp(log_softmax(lp))
    conf = [float(p[s:e + 1, tok2id[t]].mean()) for t, (s, e) in zip(toks, spans)]
    return toks, conf


def align(a, b):
    """Minimum-edit-distance alignment; list of (i, j) with i or j None for a gap."""
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), dtype=np.int64)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (a[i - 1] != b[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            out.append((i - 1, None)); i -= 1
        else:
            out.append((None, j - 1)); j -= 1
    return out[::-1]


def vote(h0, h1, slots, theta=THETA0):
    """h = (tokens, confidences) per system; slots from align(h0 tokens, h1 tokens)."""
    (t0, c0), (t1, c1) = h0, h1
    out = []
    for i, j in slots:
        if i is not None and j is not None:
            out.append(t0[i] if t0[i] == t1[j] or c0[i] >= c1[j] else t1[j])
        elif i is not None:
            if c0[i] > theta:
                out.append(t0[i])
        elif c1[j] > theta:
            out.append(t1[j])
    return out


def target_length(len0, len1) -> int:
    return (int(len0) + int(len1)) // 2


def vote_matched(h0, h1, target=None):
    """Vote with per-clip length matching. Returns (tokens, theta used, target)."""
    if target is None:
        target = target_length(len(h0[0]), len(h1[0]))
    slots = align(h0[0], h1[0])
    best = None
    for th in THETA_GRID:
        toks = vote(h0, h1, slots, float(th))
        key = (abs(len(toks) - target), abs(float(th) - THETA0))
        if best is None or key < best[0]:
            best = (key, toks, float(th))
    return best[1], best[2], target
