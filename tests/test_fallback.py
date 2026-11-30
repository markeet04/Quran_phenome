import pandas as pd
import pytest

from iqra import fallback


def test_empty_decode_falls_back_to_canonical():
    hyp = pd.DataFrame({"ID": ["a", "b", "c"], "Prediction": ["x y", "", "  "]})
    out, ids = fallback.apply(hyp, {"a": "q", "b": "b1 b2", "c": "c1"})
    assert ids == ["b", "c"]
    assert out["Prediction"].tolist() == ["x y", "b1 b2", "c1"]
    assert hyp["Prediction"].tolist() == ["x y", "", "  "]          # input untouched
    assert fallback.note(ids) == "fallback_clips=2"


def test_no_empty_is_a_no_op():
    hyp = pd.DataFrame({"ID": ["a"], "Prediction": ["x"]})
    out, ids = fallback.apply(hyp, {})
    assert ids == [] and out.equals(hyp)


def test_missing_canonical_is_refused():
    with pytest.raises(AssertionError):
        fallback.apply(pd.DataFrame({"ID": ["a"], "Prediction": [""]}), {"a": " "})
