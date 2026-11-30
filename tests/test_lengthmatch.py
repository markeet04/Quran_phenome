import numpy as np

from iqra import lengthmatch as LM
from iqra.decode import greedy_decode, log_softmax

ID2TOK = ["<pad>", "<unk>", "a", "b"]


def lp(frames):
    """frames: list of token ids, one per frame -> peaked log-posteriors."""
    x = np.full((len(frames), len(ID2TOK)), -5.0)
    for t, i in enumerate(frames):
        x[t, i] = 0.0
    return log_softmax(x)


def test_target_is_median():
    assert LM.target_length([5, 3, 9]) == 5
    assert LM.target_length([4, 2, 6, 8]) == 4


def test_greedy_length_matches_greedy_decode():
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = log_softmax(rng.normal(size=(30, 4)))
        for b in (-2.0, 0.0, 1.5):
            y = x.copy(); y[:, 0] += b
            assert LM.greedy_length(x, b, 0, ID2TOK) == len(greedy_decode(y, ID2TOK, 0)[0])


def test_choose_bias_ties_go_to_b():
    assert LM.choose_bias(lambda g: 7, 7, -2.0) == -2.0


def test_fusion_that_drops_a_token_is_restored():
    m1 = lp([2, 0, 3, 0, 2, 0])            # a b a
    m2 = lp([0, 2, 0, 3, 0, 2])            # same, one frame later
    m3 = lp([2, 0, 3, 0, 2, 0])
    fused = np.log(np.mean([np.exp(m) for m in (m1, m2, m3)], axis=0))
    toks, used, target, lengths = LM.greedy_matched(fused, [m1, m2, m3], 0.0, 0, ID2TOK)
    assert lengths == [3, 3, 3] and target == 3
    assert len(toks) == 3
