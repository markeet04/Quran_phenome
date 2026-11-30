"""Empty-decode fallback (Beat-0.7201 protocol, fixed 2026-11-30).

A clip whose decode is empty gets its canonical phoneme sequence as the prediction, so nothing
is flagged for it. The rule depends on no decoding setting and uses only the canonical text,
which the task allows at inference. It applies everywhere: out of fold, P0.4 and the gates.
The official scorer cannot read an empty prediction, so without a rule such clips cannot be
scored at all. Fixed before the three logged blank-bias test scores (b = -1, 0, +1) were read.
The number of fallback clips is logged per run (ledger notes: "fallback_clips=N").
"""
import pandas as pd

NOTE = "fallback_clips={n}"


def apply(hyp: pd.DataFrame, canonical: dict):
    """hyp: ID, Prediction. canonical: clip ID -> canonical phoneme string.
    Returns (new frame, sorted IDs that fell back)."""
    empty = hyp["Prediction"].fillna("").astype(str).str.strip() == ""
    ids = sorted(hyp.loc[empty, "ID"])
    missing = [i for i in ids if not str(canonical.get(i, "")).strip()]
    if missing:
        raise AssertionError(f"{len(missing)} empty decodes without a canonical sequence (e.g. {missing[:3]})")
    out = hyp.copy()
    out.loc[empty, "Prediction"] = out.loc[empty, "ID"].map(lambda i: str(canonical[i]).strip())
    return out, ids


def note(ids) -> str:
    return NOTE.format(n=len(ids))
