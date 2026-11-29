"""Error breakdowns for eval/score.py: per phoneme class and per error type.

Everything here is computed from scorer.clip_events, so each class's counts are a subset
of the official counts and the 'all' row equals the official TR/FR/FA exactly.

Phoneme classes (our definitions over the 68-symbol inventory, Buckwalter-style; a token
can be in more than one class). A count belongs to a class when the canonical phoneme at
that position is in it (for a reciter insertion: the inserted phoneme).
  gemination  doubled consonants (shadda): bb, tt, ll, SS, ...
  vowel_long  aa ii uu AA II UU          vowel_short  a i u A I U
  emphatic    S D T Z, their plain partners s d t * (ص/س ض/د ط/ت ظ/ذ), and doubles
  close       commonly confused letters: H/h, x/H, E/<, q/k, ^/s, */z, g/x, and doubles
  hamza       < and <<
"""
from collections import Counter

import pandas as pd

from .scorer import COUNT_KEYS, _derive, _validate, clip_events, metrics_from_counts

VOWEL_LETTERS = set("aiuAIU")
VOWELS_SHORT = {"a", "i", "u", "A", "I", "U"}
VOWELS_LONG = {"aa", "ii", "uu", "AA", "II", "UU"}
EMPHATIC_PAIRS = [("S", "s"), ("D", "d"), ("T", "t"), ("Z", "*")]
CLOSE_PAIRS = [("H", "h"), ("x", "H"), ("E", "<"), ("q", "k"), ("^", "s"), ("*", "z"), ("g", "x")]
HAMZA = {"<"}
CLASSES = ("gemination", "vowel_long", "vowel_short", "emphatic", "close", "hamza")


def base_letter(tok: str) -> str:
    """The consonant under a doubled (geminated) token: 'll' -> 'l'; others unchanged."""
    if len(tok) == 2 and tok[0] == tok[1] and tok[0] not in VOWEL_LETTERS:
        return tok[0]
    return tok


def classes_of(tok: str) -> set:
    out = set()
    if tok in VOWELS_SHORT:
        out.add("vowel_short")
    if tok in VOWELS_LONG:
        out.add("vowel_long")
    base = base_letter(tok)
    if base != tok:
        out.add("gemination")
    if any(base in pair for pair in EMPHATIC_PAIRS):
        out.add("emphatic")
    if any(base in pair for pair in CLOSE_PAIRS):
        out.add("close")
    if base in HAMZA:
        out.add("hamza")
    return out


def events_frame(truth_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """One row per official count: ID, key, token, model_op (same validation as the scorer)."""
    _validate(truth_df, pred_df)
    df = truth_df[["ID", "Reference_phn", "Annotation_phn"]].merge(pred_df[["ID", "Prediction"]], on="ID")
    rows = []
    for r in df.itertuples(index=False):
        for key, tok, mop in clip_events(str(r.Reference_phn).split(), str(r.Annotation_phn).split(),
                                         str(r.Prediction).split()):
            rows.append((r.ID, key, tok, mop))
    return pd.DataFrame(rows, columns=["ID", "key", "token", "model_op"])


def _metrics(keys) -> dict:
    c = dict.fromkeys(COUNT_KEYS, 0)
    c.update(Counter(keys))
    c = _derive(c)
    m = metrics_from_counts(c["TR"], c["FR"], c["FA"])
    return {"TR": c["TR"], "FR": c["FR"], "FA": c["FA"], "CD": c["CD"], "ED": c["ED"], "TA": c["TA"],
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}


def class_table(events: pd.DataFrame) -> pd.DataFrame:
    """P/R/F1 and counts per phoneme class, plus 'all' (= the official totals)."""
    cls = events["token"].map(classes_of)
    rows = {"all": _metrics(events["key"])}
    for name in CLASSES:
        rows[name] = _metrics(events.loc[cls.map(lambda s, n=name: n in s), "key"])
    return pd.DataFrame(rows).T[["TR", "FR", "FA", "CD", "ED", "TA", "precision", "recall", "f1"]]


def error_type_table(events: pd.DataFrame) -> pd.DataFrame:
    """Per reference error type (substitution, deletion, insertion): how many real errors,
    how many the model flagged (detected = correct + wrong diagnosis), how many it missed;
    plus false alarms on correctly read phonemes, split by what the model did there."""
    k = events["key"].value_counts()
    g = lambda *names: int(sum(k.get(n, 0) for n in names))
    rows = []
    for name, det, cd, miss in (("substitution", ("sub_sub", "sub_sub1"), "sub_sub", "sub_nosub"),
                                ("deletion", ("del_del", "del_del1"), "del_del", "del_nodel"),
                                ("insertion", ("ins_ins", "ins_ins1"), "ins_ins", "ins_noins")):
        n = g(*det, miss)
        rows.append({"type": name, "reference_errors": n, "detected": g(*det), "correct_diagnosis": g(cd),
                     "missed": g(miss), "detection_rate": g(*det) / n if n else float("nan")})
    fa = events[events["key"] == "cor_nocor"]["model_op"].value_counts()
    for op, label in (("S", "false alarm: model substituted"), ("D", "false alarm: model deleted")):
        rows.append({"type": label, "reference_errors": 0, "detected": int(fa.get(op, 0)),
                     "correct_diagnosis": 0, "missed": 0, "detection_rate": float("nan")})
    return pd.DataFrame(rows).set_index("type")
