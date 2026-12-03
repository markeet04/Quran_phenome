"""CTC prefix beam search with phoneme-LM shallow fusion (Beat-0.7201 P1.4 / P1.5).

  global LM   : interpolated modified Kneser-Ney n-gram (Chen & Goodman), orders 3-5, on phoneme
                transcripts (what the training labels are: Iqra_train canonical, Iqra_TTS and Extra
                as spoken), never dev or test text; one LM per OOF fold, without that fold's text.
  reference LM: per clip, an interpolated Witten-Bell trigram on the clip's own canonical sequence
                (an input of the task), mixed in probability space: P = a*P_ref + (1-a)*P_global.
  decoding    : CTC prefix beam search (beam 16), score = log P_ctc + lam * ln P_LM, with </s> at
                the end. No insertion bonus (length matching sets the output length; skipped).
                The blank bias b is added to the blank log-posterior first; the non-emitting drop
                tokens (<sil>, <unk>, ...) separate repeats exactly like blank in the greedy decode,
                so their mass is merged into blank.
  length match: applied last (iqra.lengthmatch rule): the decode's blank bias is moved per clip so
                its length equals the target (median of the members' greedy lengths at b; for a
                single member, its own greedy length).
"""
import math
from collections import defaultdict

import numpy as np

from .config import DROP_TOKENS
from .decode import log_softmax

BOS, EOS = "<s>", "</s>"
NEG = -1e30


def _lae(a, b):
    """log(exp(a) + exp(b)) for floats (much faster than np.logaddexp on scalars)."""
    if a < b:
        a, b = b, a
    if b <= NEG:
        return a
    return a + math.log1p(math.exp(b - a))


# --------------------------------------------------------------------------- global LM
class KneserNey:
    """Interpolated modified Kneser-Ney, order N, over phoneme tokens (+ </s>); natural-log probs."""

    def __init__(self, order=3):
        self.order = order

    def train(self, lines):
        N = self.order
        counts = [defaultdict(int) for _ in range(N + 1)]        # counts[n][(h..., w)] for n-grams
        vocab = set()
        for ln in lines:
            toks = [BOS] * (N - 1) + ln.split() + [EOS]
            vocab.update(ln.split())
            for i in range(N - 1, len(toks)):
                counts[N][tuple(toks[i - N + 1:i + 1])] += 1
        vocab.add(EOS)
        self.vocab = sorted(vocab)
        # lower orders: continuation counts (number of distinct left extensions)
        for n in range(N - 1, 0, -1):
            for gram in counts[n + 1]:
                counts[n][gram[1:]] += 1
        self.disc, self.ctx_tot, self.ctx_types, self.prob_cache = {}, {}, {}, {}
        self.counts = counts
        for n in range(1, N + 1):
            coc = defaultdict(int)
            for c in counts[n].values():
                if c <= 4:
                    coc[c] += 1
            n1, n2, n3, n4 = (coc.get(i, 0) for i in (1, 2, 3, 4))
            if min(n1, n2, n3, n4) == 0:
                d = (0.5, 0.75, 0.9)
            else:
                y = n1 / (n1 + 2 * n2)
                d = (max(1 - 2 * y * n2 / n1, 0.05), max(2 - 3 * y * n3 / n2, 0.05), max(3 - 4 * y * n4 / n3, 0.05))
            self.disc[n] = d
            tot, types = defaultdict(int), defaultdict(lambda: [0, 0, 0])
            for gram, c in counts[n].items():
                h = gram[:-1]
                tot[h] += c
                types[h][min(c, 3) - 1] += 1
            self.ctx_tot[n], self.ctx_types[n] = dict(tot), dict(types)
        self.V = len(self.vocab)
        return self

    def _p(self, n, h, w):
        if n == 0:
            return 1.0 / self.V
        tot = self.ctx_tot[n].get(h, 0)
        lower = self._p(n - 1, h[1:], w)
        if not tot:
            return lower
        c = self.counts[n].get(h + (w,), 0)
        d1, d2, d3 = self.disc[n]
        d = 0.0 if c == 0 else (d1 if c == 1 else d2 if c == 2 else d3)
        t1, t2, t3 = self.ctx_types[n][h]
        gamma = (d1 * t1 + d2 * t2 + d3 * t3) / tot
        return max(c - d, 0.0) / tot + gamma * lower

    def prob(self, history, w):
        h = tuple(([BOS] * (self.order - 1) + list(history))[-(self.order - 1):]) if self.order > 1 else tuple()
        key = (h, w)
        p = self.prob_cache.get(key)
        if p is None:
            p = self._p(self.order, h, w)
            self.prob_cache[key] = p
        return p


class WittenBellRef:
    """Interpolated Witten-Bell n-gram (order 3) on ONE canonical sequence; uniform base over V."""

    def __init__(self, canonical: str, V: int, order=3):
        self.order, self.V = order, V
        toks = [BOS] * (order - 1) + canonical.split() + [EOS]
        self.c = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            for i in range(order - 1, len(toks)):
                self.c[n][tuple(toks[i - n + 1:i + 1])] += 1
        self.tot = [defaultdict(int) for _ in range(order + 1)]
        self.typ = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            for g, k in self.c[n].items():
                self.tot[n][g[:-1]] += k
                self.typ[n][g[:-1]] += 1

    def _p(self, n, h, w):
        if n == 0:
            return 1.0 / self.V
        lower = self._p(n - 1, h[1:], w)
        tot = self.tot[n].get(h, 0)
        if not tot:
            return lower
        t = self.typ[n][h]
        return (self.c[n].get(h + (w,), 0) + t * lower) / (tot + t)

    def prob(self, history, w):
        h = tuple(([BOS] * (self.order - 1) + list(history))[-(self.order - 1):])
        return self._p(self.order, h, w)


class UniformLM:
    """Uniform background over V symbols: the global-LM slot when no corpus LM is used
    (reference LM alone: P = a*P_ref + (1-a)/V)."""

    def __init__(self, V: int):
        self.V = V

    def prob(self, history, w):
        return 1.0 / self.V


class MixedLM:
    """a * P_ref + (1 - a) * P_global (a = 0: the global LM alone); natural log."""

    def __init__(self, glob, ref=None, alpha=0.0):
        self.glob, self.ref, self.alpha = glob, ref, alpha
        self.cache = {}

    def logp(self, history: tuple, w):
        key = (history[-6:], w)
        v = self.cache.get(key)
        if v is None:
            p = self.glob.prob(history, w)
            if self.ref is not None and self.alpha > 0:
                p = self.alpha * self.ref.prob(history, w) + (1 - self.alpha) * p
            v = math.log(max(p, 1e-12))
            self.cache[key] = v
        return v


# --------------------------------------------------------------------------- beam search
def _merged(log_post, b, blank_id, id2tok):
    """Frame log-posteriors with blank bias b; drop tokens merged into blank; returns (lp, token ids)."""
    lp = np.array(log_post, dtype=np.float64, copy=True)
    drop = [i for i, t in enumerate(id2tok) if t in DROP_TOKENS and i != blank_id]
    blank = np.logaddexp.reduce(np.stack([lp[:, blank_id] + b] + [lp[:, i] for i in drop]), axis=0)
    lp[:, blank_id] = blank
    keep = [i for i in range(lp.shape[1]) if i != blank_id and i not in drop]
    return lp, keep


def beam_decode(log_post, id2tok, blank_id, lm=None, lam=0.0, b=0.0, beam=16, token_prune=8):
    """CTC prefix beam search; returns the best token list. lm: MixedLM or None (lam ignored)."""
    lp, keep = _merged(log_post, b, blank_id, id2tok)
    sym = {i: id2tok[i] for i in keep}
    use_lm = lm is not None and lam != 0.0
    lp = lp.tolist()
    # prefix -> [log p ending in blank, log p ending in non-blank, lm score]
    beams = {(): [0.0, NEG, 0.0]}
    for t in range(len(lp)):
        row = lp[t]
        cand = sorted(keep, key=lambda i: -row[i])[:token_prune]
        nxt = defaultdict(lambda: [NEG, NEG, 0.0])
        for prefix, (pb, pnb, lms) in beams.items():
            ptot = _lae(pb, pnb)
            e = nxt[prefix]                                     # blank: prefix unchanged
            e[0] = _lae(e[0], ptot + row[blank_id])
            e[2] = lms
            last = prefix[-1] if prefix else None
            for i in cand:
                s = sym[i]
                p = row[i]
                if s == last:
                    e[1] = _lae(e[1], pnb + p)          # repeat collapses onto the same prefix
                    new = prefix + (s,)
                    en = nxt[new]
                    en[1] = _lae(en[1], pb + p)         # blank-separated repeat: a new token
                else:
                    new = prefix + (s,)
                    en = nxt[new]
                    en[1] = _lae(en[1], ptot + p)
                if en[2] == 0.0 and new:
                    en[2] = lms + (lam * lm.logp(prefix, s) if use_lm else 0.0)
        scored = sorted(nxt.items(), key=lambda kv: -(_lae(kv[1][0], kv[1][1]) + kv[1][2]))
        beams = dict(scored[:beam])
    best, best_s = (), NEG
    for prefix, (pb, pnb, lms) in beams.items():
        s = _lae(pb, pnb) + lms + (lam * lm.logp(prefix, EOS) if use_lm else 0.0)
        if s > best_s:
            best, best_s = prefix, s
    return list(best)


def decode_matched(log_post, id2tok, blank_id, target, b, lm=None, lam=0.0, beam=16, max_evals=9):
    """beam_decode with its blank bias moved so the output length equals `target` (closest on
    ties, then the bias closest to b). Bisection on [b-6, b+6]; returns (tokens, bias used)."""
    seen = {}

    def run(g):
        g = round(float(g), 4)
        if g not in seen:
            seen[g] = beam_decode(log_post, id2tok, blank_id, lm, lam, g, beam)
        return seen[g]

    toks = run(b)
    if len(toks) != target:
        lo, hi = b - 6.0, b + 6.0                               # length falls as the blank bias rises
        for _ in range(max_evals - 1):
            mid = (lo + hi) / 2
            n = len(run(mid))
            if n == target:
                break
            if n > target:
                lo = mid
            else:
                hi = mid
    g = min(seen, key=lambda x: (abs(len(seen[x]) - target), abs(x - b)))
    return seen[g], g
