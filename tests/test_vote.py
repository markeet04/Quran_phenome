import numpy as np

from iqra import vote as V
from iqra.decode import greedy_decode

ID2TOK = ["<pad>", "a", "b", "c", "<sil>"]


def lp_from_ids(ids, peak=0.9):
    T, Vn = len(ids), len(ID2TOK)
    p = np.full((T, Vn), (1 - peak) / (Vn - 1))
    p[np.arange(T), ids] = peak
    return np.log(p)


def test_tokens_match_greedy_and_confidence():
    lp = lp_from_ids([0, 1, 1, 0, 2, 4, 2, 0, 3])
    toks, conf = V.tokens_with_confidence(lp, 0.0, 0, ID2TOK)
    assert toks == greedy_decode(lp, ID2TOK, 0)[0] == ["a", "b", "b", "c"]
    assert np.allclose(conf, 0.9)


def test_align_and_vote():
    h0 = (["a", "b", "c"], [0.9, 0.4, 0.8])
    h1 = (["a", "c", "c"], [0.9, 0.7, 0.3])
    slots = V.align(h0[0], h1[0])
    assert slots == [(0, 0), (1, 1), (2, 2)]
    assert V.vote(h0, h1, slots) == ["a", "c", "c"]      # b (0.4) loses to c (0.7); c == c


def test_single_system_tokens_use_theta():
    h0 = (["a", "b", "c"], [0.9, 0.6, 0.9])
    h1 = (["a", "c"], [0.9, 0.9])
    slots = V.align(h0[0], h1[0])
    assert (1, None) in slots
    assert V.vote(h0, h1, slots, 0.5) == ["a", "b", "c"]
    assert V.vote(h0, h1, slots, 0.7) == ["a", "c"]


def test_length_matching_hits_target():
    h0 = (["a", "b", "c", "a"], [0.9, 0.6, 0.9, 0.55])
    h1 = (["a", "c"], [0.9, 0.9])
    toks, th, target = V.vote_matched(h0, h1)
    assert target == 3 and len(toks) == 3 and 0.55 <= th < 0.6
