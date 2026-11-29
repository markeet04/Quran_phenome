"""Beat-0.7201 Phase 0: split v1, class/error breakdowns, ledger gates, scoring harness."""
import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

from iqra import analysis, ledger, scorer, splits_v1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import proxy_check  # noqa: E402
import score as score_cli  # noqa: E402

PHON = ["a", "aa", "i", "u", "b", "bb", "S", "s", "q", "k", "<", "H", "h", "l", "ll", "m", "T", "t"]


def _clip(rng, n=12):
    canon = [rng.choice(PHON) for _ in range(n)]
    said, pred = [], []
    for t in canon:
        r = rng.random()
        if r < 0.10:
            said.append(rng.choice(PHON))            # substitution
        elif r < 0.15:
            pass                                     # deletion
        elif r < 0.20:
            said += [t, rng.choice(PHON)]            # insertion
        else:
            said.append(t)
    for t in said:
        r = rng.random()
        if r < 0.12:
            pred.append(rng.choice(PHON))
        elif r < 0.16:
            pass
        else:
            pred.append(t)
    return " ".join(canon), " ".join(said), " ".join(pred or ["a"])


def _frames(n=40, seed=0):
    rng = random.Random(seed)
    rows = [_clip(rng) for _ in range(n)]
    truth = pd.DataFrame({"ID": [f"c{i:03d}" for i in range(n)], "Reference_phn": [r[0] for r in rows],
                          "Annotation_phn": [r[1] for r in rows]})
    pred = pd.DataFrame({"ID": truth["ID"], "Prediction": [r[2] for r in rows]})
    return truth, pred


# --------------------------------------------------------------------------- classes
def test_phoneme_classes():
    assert analysis.classes_of("ll") == {"gemination"}
    assert analysis.classes_of("aa") == {"vowel_long"}
    assert analysis.classes_of("a") == {"vowel_short"}
    assert analysis.classes_of("SS") == {"gemination", "emphatic"}
    assert analysis.classes_of("s") >= {"emphatic", "close"}          # plain partner of S; close to ^
    assert analysis.classes_of("<") == {"close", "hamza"}
    assert analysis.classes_of("q") == {"close"}
    assert analysis.classes_of("m") == set()


def test_event_counts_equal_clip_counts():
    truth, pred = _frames()
    ev = analysis.events_frame(truth, pred)
    per_clip = scorer.per_clip_counts(truth, pred)
    for key in scorer.COUNT_KEYS:
        assert int((ev["key"] == key).sum()) == int(per_clip[key].sum()), key
    tab = analysis.class_table(ev)
    s = per_clip[["TR", "FR", "FA"]].sum()
    assert (tab.loc["all", "TR"], tab.loc["all", "FR"], tab.loc["all", "FA"]) == (s["TR"], s["FR"], s["FA"])
    for name in analysis.CLASSES:                         # each class is a subset
        assert tab.loc[name, "TR"] <= tab.loc["all", "TR"] and tab.loc[name, "FR"] <= tab.loc["all", "FR"]


def test_error_type_table_adds_up():
    truth, pred = _frames()
    ev = analysis.events_frame(truth, pred)
    types = analysis.error_type_table(ev)
    s = scorer.per_clip_counts(truth, pred)[["TR", "FA", "FR"]].sum()
    real = types.loc[["substitution", "deletion", "insertion"]]
    assert real["detected"].sum() == s["TR"] and real["missed"].sum() == s["FA"]
    assert types.loc[["false alarm: model substituted", "false alarm: model deleted"], "detected"].sum() == s["FR"]


# --------------------------------------------------------------------------- split v1
def _old_splits(n=300, n_sent=60, seed=1):
    rng = random.Random(seed)
    sents = [" ".join(rng.choice(PHON) for _ in range(10)) for _ in range(n_sent)]
    ids = [f"x{i:04d}" for i in range(n)]
    canon = [sents[i % n_sent] for i in range(n)]
    rows = {}
    for i, c in zip(ids, canon):
        toks = c.split()
        said = toks[:]
        if rng.random() < 0.5:
            said[rng.randrange(len(said))] = rng.choice(PHON)
        rows[i] = (c, " ".join(said))
    from iqra import data
    sp = data.group_split(canon, 0.2, 13)
    old = {"extra": {"dataset": "IqraEval/Iqra_Extra_IS26", "ids_by_row": ids,
                     **{k: [ids[j] for j in v] for k, v in sp.items()}}}
    return old, rows


def test_kfold_groups_disjoint_balanced_deterministic():
    groups = [f"g{i % 37}" for i in range(500)]
    folds = splits_v1.kfold_groups(groups, 5, 13)
    assert sorted(i for f in folds for i in f) == list(range(500))
    owner = {}
    for k, f in enumerate(folds):
        for i in f:
            assert owner.setdefault(groups[i], k) == k
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 14                   # at most one group apart
    assert folds == splits_v1.kfold_groups(groups, 5, 13)


def test_build_keeps_old_dev_exactly():
    old, rows = _old_splits()
    v1 = splits_v1.build(old, rows, max_ratio_gap=1.0)
    assert v1["dev"] == sorted(old["extra"]["extra_dev"])
    assert sorted(v1["extra_train"]) == sorted(old["extra"]["fold_a"] + old["extra"]["fold_b"])
    assert len(v1["folds"]) == 5
    splits_v1.check(v1)
    dev_sent = {rows[i][0] for i in v1["dev"]}
    for f in v1["folds"].values():
        assert not dev_sent & {rows[i][0] for i in f}


def test_build_refuses_bad_inputs():
    old, rows = _old_splits()
    with pytest.raises(AssertionError, match="ratio"):
        bad = dict(rows)
        for i in old["extra"]["extra_dev"]:                # make DEV far more erroneous
            c = bad[i][0]
            bad[i] = (c, " ".join("q" for _ in c.split()))
        splits_v1.build(old, bad)
    leak = json.loads(json.dumps(old))
    leak["extra"]["fold_a"].append(leak["extra"]["extra_dev"][0])
    with pytest.raises(AssertionError):
        splits_v1.build(leak, rows, max_ratio_gap=1.0)
    empty = dict(rows)
    empty[old["extra"]["fold_a"][0]] = (rows[old["extra"]["fold_a"][0]][0], "")
    with pytest.raises(AssertionError, match="canonical and the spoken"):
        splits_v1.build(old, empty, max_ratio_gap=1.0)


def test_check_detects_edits():
    old, rows = _old_splits()
    v1 = splits_v1.build(old, rows, max_ratio_gap=1.0)
    v1["folds"]["F1"] = v1["folds"]["F1"][1:]
    with pytest.raises(AssertionError, match="hash"):
        splits_v1.check(v1)


# --------------------------------------------------------------------------- ledger
def test_ledger_gates(tmp_path):
    lp = tmp_path / "ledger.csv"
    with pytest.raises(ledger.GateError):
        ledger.check_gate(lp, "test", None, "abc")
    with pytest.raises(ledger.GateError):
        ledger.check_gate(lp, "dev", "A", "abc")
    ledger.check_gate(lp, "test", "A", "abc")
    ledger.append(lp, {"run_id": "r", "split": "test", "gate": "A", "decoding_config_hash": "abc"})
    with pytest.raises(ledger.GateError, match="already scored"):
        ledger.check_gate(lp, "test", "A", "def")
    ledger.check_gate(lp, "test", "B", "abc")
    ledger.append(lp, {"run_id": "d", "split": "test", "gate": "P0.4"})
    ledger.check_gate(lp, "test", "P0.4", "")                  # diagnostic rows may repeat
    with pytest.raises(ValueError):
        ledger.append(lp, {"run_id": "x", "bogus": 1})
    assert [r["run_id"] for r in ledger.read(lp)] == ["r", "d"]


def test_config_hash_stable(tmp_path):
    a, b = tmp_path / "a.yaml", tmp_path / "b.json"
    a.write_text("lm: {order: 4, lambda: 0.2}\nbeam: 16\n", encoding="utf-8")
    b.write_text(json.dumps({"beam": 16, "lm": {"lambda": 0.2, "order": 4}}), encoding="utf-8")
    assert ledger.config_hash(a) == ledger.config_hash(b) == ledger.config_hash({"beam": 16, "lm": {"order": 4, "lambda": 0.2}})


# --------------------------------------------------------------------------- harness
def test_score_cli_dev_and_test_gates(tmp_path):
    truth, pred = _frames()
    tp, hp, lp = tmp_path / "truth.csv", tmp_path / "hyp.csv", tmp_path / "ledger.csv"
    truth.to_csv(tp, index=False)
    pred.to_csv(hp, index=False)
    r = score_cli.score(hp, "dev", tp, run_id="W0", ledger_path=lp, report_dir=tmp_path / "rep")
    off = scorer.official_score(truth, pred)
    assert r["official"]["f1"] == off["f1"]
    row = ledger.read(lp)[0]
    assert row["split"] == "dev" and float(row["F1"]) == off["f1"] and row["hyp_sha256"]
    with pytest.raises(ledger.GateError):                       # test needs a gate
        score_cli.score(hp, "test", tp, ledger_path=lp, report_dir=tmp_path / "rep")
    with pytest.raises(ledger.GateError, match="pinned answer key"):   # not the pinned key
        score_cli.score(hp, "test", tp, gate="A", ledger_path=lp, report_dir=tmp_path / "rep")
    score_cli.score(hp, "test", tp, gate="A", ledger_path=lp, report_dir=tmp_path / "rep", check_test_key=False)
    with pytest.raises(ledger.GateError, match="already scored"):
        score_cli.score(hp, "test", tp, gate="A", ledger_path=lp, report_dir=tmp_path / "rep", check_test_key=False)
    assert len(ledger.read(lp)) == 2


def test_proxy_spearman():
    rows = []
    for run, d, t in (("a", 0.60, 0.62), ("b", 0.63, 0.64), ("c", 0.65, 0.66), ("d", 0.64, 0.61)):
        rows += [{"run_id": run, "split": "dev", "gate": "", "F1": d},
                 {"run_id": run, "split": "test", "gate": "P0.4", "F1": t}]
    both = proxy_check.pairs(rows)
    assert len(both) == 4
    assert proxy_check.spearman(both["dev_F1"], both["test_F1"]) == pytest.approx(0.4)


# --------------------------------------------------------------------------- cache -> hyps
def test_greedy_from_cache(tmp_path):
    import numpy as np
    sys.path.insert(0, str(ROOT / "infer"))
    import greedy_from_cache as G
    from iqra import posteriors
    from iqra.vocab import Vocab
    tok2id = {"<pad>": 0, "<unk>": 1, "a": 2, "b": 3}
    (tmp_path / "v.json").write_text(json.dumps(tok2id), encoding="utf-8")
    vocab = Vocab(tok2id)
    def lg(path):                       # frames -> one-hot-ish logits
        x = np.full((len(path), 4), -5.0, dtype=np.float32)
        x[np.arange(len(path)), path] = 5.0
        return x
    entries = {"c1": posteriors.make_entry(lg([2, 2, 0, 3]), vocab.id2tok, 0),
               "c2": posteriors.make_entry(lg([3, 0, 3, 2]), vocab.id2tok, 0)}
    posteriors.write_cache(tmp_path / "post_x_test.pt", entries, checkpoint="x", split="test",
                           vocab_hash=vocab.hash, frame_rate=50.0)
    df = G.hyps(tmp_path / "post_x_test.pt", tmp_path / "v.json")
    assert dict(zip(df["ID"], df["Prediction"])) == {"c1": "a b", "c2": "b b a"}
    assert list(G.hyps(tmp_path / "post_x_test.pt", tmp_path / "v.json", ["c2"])["ID"]) == ["c2"]
    with pytest.raises(AssertionError):
        G.hyps(tmp_path / "post_x_test.pt", tmp_path / "v.json", ["zz"])


def test_oof5_partitions_all_clips_sentence_disjoint():
    old, rows = _old_splits(n=400, n_sent=80)
    s = splits_v1.build_oof5(rows, max_ratio_gap=1.0)
    splits_v1.check_oof5(s)
    assert sorted(s["all"]) == sorted(rows) and len(s["folds"]) == 5
    owner = {}
    for name, f in s["folds"].items():
        for i in f:
            assert owner.setdefault(rows[i][0], name) == name          # each sentence in one fold
    for k in range(1, 6):
        tr = set(splits_v1.train_ids(s, k))
        assert not tr & set(s["folds"][f"F{k}"]) and len(tr) + len(s["folds"][f"F{k}"]) == len(rows)
    s["folds"]["F2"] = s["folds"]["F2"][1:]
    with pytest.raises(AssertionError, match="hash"):
        splits_v1.check_oof5(s)
