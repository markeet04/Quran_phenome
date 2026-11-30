"""Out-of-fold scoring of the fold models W1-W5 and the proxy re-check (Beat-0.7201 OOF protocol).

    python eval/oof_score.py CACHE_DIR [--variants last,avg3,avg5] [--proxy] [--no-ledger]

CACHE_DIR holds post_W{k}_{variant}_{oof,test}.pt from train/train_fold.py.

OOF: every labelled Extra clip (splits/extra_is26_oof5_v1.json) is decoded greedily by the one
fold model that never saw it; the 1,330 hypotheses are scored together with the official scorer
(split "oof" in the ledger). Raw and projected (pi = 0.067) P/R/F1 are reported, overall and per
fold, with a sentence-clustered paired bootstrap of each variant against "last" (the baseline:
the single-fold models as trained).

--proxy: the re-check before any tuning. Each Wk's "last" is scored once on test under the
diagnostic tag P0.4 (nothing is chosen from it), and the fold-to-fold differences in OOF
projected F1 are compared in direction with the fold models' test F1 differences.
"""
import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import fallback, posteriors, scorer, splits_v1  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402

PI = 0.067
SPLIT = ROOT / "splits" / "extra_is26_oof5_v1.json"
EXCLUDED = ROOT / "splits" / "extra_is26_oof5_v1_excluded.json"
TRUTH_OOF = ROOT / "data" / "truth_extra_all_v1.csv"
K = 5


def excluded_clips(split_hash) -> list:
    ex = json.loads(EXCLUDED.read_text(encoding="utf-8"))
    if ex["split_hash"] != split_hash:
        raise AssertionError(f"{EXCLUDED.name} belongs to another split")
    return sorted(ex["excluded"])


def load_hyps(path, vocab, want_split, want_ids, fold, split_hash) -> pd.DataFrame:
    meta, clips = posteriors.read_cache(path)
    if meta["vocab_hash"] != vocab.hash:
        raise AssertionError(f"{path.name}: vocab {meta['vocab_hash']} != {vocab.hash}")
    if meta["split"] != want_split or str(meta["fold"]) != str(fold) or meta["split_hash"] != split_hash:
        raise AssertionError(f"{path.name}: meta {meta['split']}/fold {meta['fold']}/{meta['split_hash'][:8]} "
                             f"!= {want_split}/fold {fold}/{split_hash[:8]}")
    if want_ids is not None and set(clips) != set(want_ids):
        raise AssertionError(f"{path.name}: clips differ from {want_split}")
    rows = []
    for cid, e in clips.items():
        toks, _ = posteriors.decode_entry(e, vocab.id2tok, vocab.blank_id)
        if toks != list(e["tokens"]):
            raise AssertionError(f"{path.name} {cid}: greedy decode differs from the cached tokens")
        rows.append({"ID": cid, "Prediction": " ".join(toks)})
    return pd.DataFrame(rows)


def test_canonical() -> dict:
    """Test clip -> canonical phoneme sequence (the input the task gives at inference). Only the
    Reference_phn column of the pinned key is read here; the annotation column is not touched."""
    t = pd.read_csv(S.DEFAULT_TRUTH["test"], keep_default_na=False, dtype=str, usecols=["ID", "Reference_phn"])
    return dict(zip(t["ID"], t["Reference_phn"]))


def metrics(c) -> dict:
    TR, FR, FA, TA = (int(c[k]) for k in ("TR", "FR", "FA", "TA"))
    raw = scorer.metrics_from_counts(TR, FR, FA)
    pj = scorer.projected_metrics(TR, FR, FA, TA, PI)
    return {"P": raw["precision"], "R": raw["recall"], "F1": raw["f1"], "FAR": pj["far"],
            "P_proj": pj["precision_proj"], "F1_proj": pj["f1_proj"], "TR": TR, "FR": FR, "FA": FA, "TA": TA}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir")
    ap.add_argument("--variants", default="last,avg3,avg5")
    ap.add_argument("--proxy", action="store_true")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "gate_reports" / "oof_w1w5.json"))
    a = ap.parse_args(argv)
    cdir, variants = Path(a.cache_dir), a.variants.split(",")
    vocab = Vocab.load(rebuild_vocab.ensure())
    oof = json.loads(SPLIT.read_text(encoding="utf-8"))
    splits_v1.check_oof5(oof)
    truth = S.read_csv(TRUTH_OOF)
    assert set(truth["ID"]) == set(oof["all"]), "truth_extra_all_v1.csv does not match the OOF split"
    clusters = dict(zip(truth["ID"], truth["Reference_phn"]))
    fold_of = {c: k for k in range(1, K + 1) for c in oof["folds"][f"F{k}"]}
    ledger_path = Path(tempfile.mkdtemp()) / "scratch_ledger.csv" if a.no_ledger else S.DEFAULT_LEDGER
    out = {"split_hash": oof["hash"], "pi": PI, "variants": {}, "per_fold": {}, "vs_last": {}}
    counts = {}
    hyp_dir = Path(tempfile.mkdtemp(prefix="oof_hyps_"))

    def oof_hyps(v):
        hyp = pd.concat([load_hyps(cdir / f"post_W{k}_{v}_oof.pt", vocab, f"F{k}", oof["folds"][f"F{k}"], k,
                                   oof["hash"]) for k in range(1, K + 1)], ignore_index=True)
        assert len(hyp) == len(oof["all"]) and set(hyp["ID"]) == set(oof["all"])
        return hyp

    # Clips the baseline ("last") decodes to nothing: broken audio. The official scorer cannot read
    # an empty prediction, so this fixed, versioned list (splits/..._excluded.json) is left out of
    # every variant and every later OOF comparison; the baseline must still reproduce it.
    base = oof_hyps("last")
    excluded = excluded_clips(oof["hash"])
    found = sorted(base.loc[base["Prediction"].str.strip() == "", "ID"])
    assert found == excluded, f"baseline empty clips {found} != {EXCLUDED.name} {excluded}"
    out["excluded_empty_baseline"] = excluded
    truth = truth[~truth["ID"].isin(excluded)].reset_index(drop=True)
    excluded_truth = hyp_dir / "truth_oof_scored.csv"
    truth.to_csv(excluded_truth, index=False)

    for v in variants:
        hyp = base if v == "last" else oof_hyps(v)
        hyp = hyp[~hyp["ID"].isin(excluded)].reset_index(drop=True)
        hyp, fb = fallback.apply(hyp, clusters)          # clusters = clip -> canonical sequence
        hp = hyp_dir / f"OOF_W_{v}.csv"
        hyp.to_csv(hp, index=False)
        rep = S.score(hp, "oof", truth_path=excluded_truth, run_id=f"OOF_W_{v}", members="W1-W5",
                      notes=f"OOF over all Extra (each clip by the fold model that never saw it); greedy; "
                            f"variant {v}; {len(excluded)} broken-audio clips excluded ({' '.join(excluded)}); "
                            f"{fallback.note(fb)}",
                      ledger_path=ledger_path)
        o = rep["official"]
        pc = scorer.per_clip_counts(truth, hyp)
        s = pc[["TR", "FR", "FA", "TA"]].sum()
        assert (int(s["TR"]), int(s["FR"]), int(s["FA"])) == (o["TR"], o["FR"], o["FA"]), "counts != official"
        counts[v] = pc
        out["variants"][v] = {**metrics(s), "PER": o["per"], "fallback_clips": fb,
                              "F1_proj_ci95": scorer.bootstrap_f1_interval(pc, clusters, 2000, 0.95, 13,
                                                                           "f1_proj", PI)}
        out["per_fold"][v] = {f"F{k}": metrics(pc[pc.index.map(fold_of) == k][["TR", "FR", "FA", "TA"]].sum())
                              for k in range(1, K + 1)}
    if "last" in counts:
        for v in variants:
            if v == "last":
                continue
            out["vs_last"][v] = {m: scorer.paired_bootstrap_gain(counts["last"], counts[v], clusters, 2000, 0.95,
                                                                 13, m, PI)
                                 for m in ("f1_proj", "precision_proj", "f1")}

    print(f"OOF over all Extra: {len(truth)} clips scored ({len(excluded)} excluded: {excluded}), "
          f"{truth['Reference_phn'].nunique()} sentences, pi = {PI}\n")
    tab = pd.DataFrame({v: {k: x for k, x in d.items() if k != "F1_proj_ci95"} for v, d in out["variants"].items()}).T
    print(tab.to_string(float_format=lambda x: f"{x:.4f}"))
    for v, d in out["variants"].items():
        ci = d["F1_proj_ci95"]
        print(f"  {v}: F1_proj {ci['f1']:.4f}  95% CI {ci['lo']:.4f}-{ci['hi']:.4f}")
    for v, g in out["vs_last"].items():
        print(f"\n{v} - last: " + "  ".join(f"{m} {x['gain']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
                                            f"{' *' if x['excludes_zero'] else ''}" for m, x in g.items()))
    for v in variants:
        pf = pd.DataFrame(out["per_fold"][v]).T[["P", "R", "F1", "FAR", "P_proj", "F1_proj"]]
        print(f"\nper fold ({v}):\n" + pf.to_string(float_format=lambda x: f"{x:.4f}"))

    if a.proxy:
        test_canon = test_canonical()
        test_f1 = {}
        for k in range(1, K + 1):
            hyp = load_hyps(cdir / f"post_W{k}_last_test.pt", vocab, "test", None, k, oof["hash"])
            assert len(hyp) == 1642, len(hyp)
            hyp, fb = fallback.apply(hyp, test_canon)
            hp = hyp_dir / f"W{k}_last_test.csv"
            hyp.to_csv(hp, index=False)
            rep = S.score(hp, "test", gate="P0.4", run_id=f"W{k}_last", members=f"W{k}",
                          notes="P0.4 diagnostic test score for the OOF proxy re-check (greedy, untuned "
                                f"fold model); nothing is chosen from it; {fallback.note(fb)}",
                          ledger_path=ledger_path)
            test_f1[k] = rep["official"]["f1"]
        oof_f1 = {k: out["per_fold"]["last"][f"F{k}"]["F1_proj"] for k in range(1, K + 1)}
        pairs = list(itertools.combinations(range(1, K + 1), 2))
        agree = [(i, j) for i, j in pairs if (oof_f1[i] - oof_f1[j]) * (test_f1[i] - test_f1[j]) > 0]
        rho = float(pd.Series(oof_f1).rank().corr(pd.Series(test_f1).rank()))
        out["proxy"] = {"oof_f1_proj": oof_f1, "test_f1": test_f1, "spearman": rho,
                        "pairs_same_direction": len(agree), "pairs": len(pairs)}
        print("\nproxy re-check (fold model Wk, last):")
        print(pd.DataFrame({"OOF F1_proj (Fk)": oof_f1, "test F1": test_f1}).to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"Spearman {rho:.3f}; {len(agree)}/{len(pairs)} fold pairs move in the same direction")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {a.out}" + ("" if a.no_ledger else f"; ledger rows appended to {S.DEFAULT_LEDGER}"))


if __name__ == "__main__":
    main()
