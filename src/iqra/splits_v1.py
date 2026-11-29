"""splits/extra_is26_v1.json (Beat-0.7201 spec P0.1).

DEV is the NB11 Extra-dev exactly (seed 13, sentence-disjoint, 20%): the first-attempt
BASE and runs A/B never trained on it, so they stay valid DEV-clean members and BASE is W0.
EXTRA-TRAIN = NB11 folds A + B, re-split into 5 folds F1..F5 grouped by canonical sentence
(Iqra_Extra_IS26 has no speaker field), so no sentence is in two folds or in DEV.
"""
import hashlib
import json

import numpy as np

from .align import align_ops

N_FOLDS = 5


def kfold_groups(groups, k=N_FOLDS, seed=13) -> list:
    """Row indices per fold, no group in two folds. Groups are shuffled with `seed`, then
    each goes to the fold with the fewest rows so far (ties to the lowest fold)."""
    groups = [str(g) for g in groups]
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    order = sorted(members)
    np.random.default_rng(seed).shuffle(order)
    folds = [[] for _ in range(k)]
    for g in order:
        j = min(range(k), key=lambda f: (len(folds[f]), f))
        folds[j] += members[g]
    return [sorted(f) for f in folds]


def mispronounced_ratio(canon_seqs, said_seqs) -> float:
    """Share of canonical phonemes the reciter did not say as written (official alignment):
    substitutions + deletions + insertions over canonical length."""
    err = total = 0
    for c, s in zip(canon_seqs, said_seqs):
        c, s = c.split(), s.split()
        _, _, ops = align_ops(c, s)
        err += sum(op != "C" for op in ops)
        total += len(c)
    return err / total if total else float("nan")


def split_hash(dev, folds) -> str:
    blob = json.dumps({"dev": sorted(dev), "folds": [sorted(f) for f in folds]}, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build(old_splits: dict, rows: dict, *, seed=13, k=N_FOLDS, max_ratio_gap=0.02) -> dict:
    """old_splits: NB11 splits.json. rows: clip ID -> (phoneme_ref, phoneme_mis) for every
    Extra clip. Returns the v1 split dict (IDs only); raises if anything does not check."""
    ex = old_splits["extra"]
    dev, train = list(ex["extra_dev"]), list(ex["fold_a"]) + list(ex["fold_b"])
    missing = [i for i in dev + train if i not in rows]
    if missing:
        raise AssertionError(f"{len(missing)} split IDs not in the dataset (e.g. {missing[:3]})")
    if set(dev) & set(train):
        raise AssertionError("old Extra-dev and folds overlap")
    for i in dev + train:
        c, s = rows[i]
        if not str(c).strip() or not str(s).strip():
            raise AssertionError(f"{i}: needs both the canonical and the spoken phoneme sequence")
    groups = [rows[i][0] for i in train]
    dev_sentences = {rows[i][0] for i in dev}
    shared = dev_sentences & set(groups)
    if shared:
        raise AssertionError(f"{len(shared)} canonical sentences in both DEV and EXTRA-TRAIN")
    folds = [[train[j] for j in f] for f in kfold_groups(groups, k, seed)]
    r_dev = mispronounced_ratio([rows[i][0] for i in dev], [rows[i][1] for i in dev])
    r_tr = mispronounced_ratio([rows[i][0] for i in train], [rows[i][1] for i in train])
    out = {
        "version": "extra_is26_v1", "dataset": ex.get("dataset", "IqraEval/Iqra_Extra_IS26"),
        "seed": seed, "group_key": "phoneme_ref (canonical sentence)",
        "dev_source": "NB11 splits.json extra_dev, unchanged",
        "dev": sorted(dev), "extra_train": sorted(train),
        "folds": {f"F{j + 1}": sorted(f) for j, f in enumerate(folds)},
        "sizes": {"dev": len(dev), "extra_train": len(train), **{f"F{j + 1}": len(f) for j, f in enumerate(folds)}},
        "mispronounced_ratio": {"dev": round(r_dev, 4), "extra_train": round(r_tr, 4),
                                "gap_points": round(100 * abs(r_dev - r_tr), 2)},
        "hash": split_hash(dev, folds),
    }
    if abs(r_dev - r_tr) > max_ratio_gap:
        raise AssertionError(f"mispronounced-phoneme ratio differs by {100 * abs(r_dev - r_tr):.2f} points "
                             f"(DEV {r_dev:.4f}, EXTRA-TRAIN {r_tr:.4f}); limit {100 * max_ratio_gap:.0f}")
    return out


def check(v1: dict):
    """Re-verify a saved v1 split: hash, partition, disjointness."""
    folds = list(v1["folds"].values())
    if split_hash(v1["dev"], folds) != v1["hash"]:
        raise AssertionError("split hash mismatch: the file was edited")
    flat = [i for f in folds for i in f]
    if sorted(flat) != sorted(v1["extra_train"]) or len(set(flat)) != len(flat):
        raise AssertionError("folds do not partition EXTRA-TRAIN")
    if set(v1["dev"]) & set(flat):
        raise AssertionError("DEV overlaps EXTRA-TRAIN")
