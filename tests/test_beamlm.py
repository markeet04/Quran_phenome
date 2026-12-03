import math

import numpy as np

from iqra import beamlm as B
from iqra.decode import greedy_decode, log_softmax

ID2TOK = ["<pad>", "<unk>", "a", "b", "c", "<sil>"]


def peaky(frames, V=len(ID2TOK)):
    x = np.full((len(frames), V), -8.0)
    for t, i in enumerate(frames):
        x[t, i] = 0.0
    return log_softmax(x)


def test_kn_and_wb_normalise():
    lines = ["a b c a b", "b c c a", "a a b c", "c b a"]
    for order in (2, 3, 4):
        lm = B.KneserNey(order).train(lines)
        for hist in [(), ("a",), ("a", "b"), ("c", "c", "a"), ("b", "b")]:
            total = sum(lm.prob(hist, w) for w in lm.vocab)
            assert abs(total - 1) < 1e-9, (order, hist, total)
    ref = B.WittenBellRef("a b c", V=4)
    for hist in [(), ("a",), ("b", "c"), ("c", "c")]:
        assert abs(sum(ref.prob(hist, w) for w in ["a", "b", "c", B.EOS]) - 1) < 1e-9


def test_beam_matches_greedy_on_clear_input():
    for frames in ([2, 2, 0, 3, 0, 3, 4, 4], [0, 2, 5, 2, 0, 0, 4], [3, 0, 0, 2, 2, 2, 0]):
        lp = peaky(frames)
        assert B.beam_decode(lp, ID2TOK, 0) == greedy_decode(lp, ID2TOK, 0)[0]


def test_lm_breaks_an_acoustic_tie():
    lp = np.log(np.array([[0.02, 0.0, 0.49, 0.49, 0.0, 0.0], [0.98, 0.0, 0.01, 0.01, 0.0, 0.0]]) + 1e-12)
    lm = B.MixedLM(B.KneserNey(2).train(["b"] * 50 + ["a"]))
    assert B.beam_decode(lp, ID2TOK, 0, lm, lam=1.0) == ["b"]


def test_length_matching_hits_target():
    rng = np.random.default_rng(1)
    lp = log_softmax(rng.normal(size=(40, len(ID2TOK))) * 2)
    for target in (5, 10):
        toks, g = B.decode_matched(lp, ID2TOK, 0, target, 0.0, max_evals=14)
        assert abs(len(toks) - target) <= 1
