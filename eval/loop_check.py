"""Loop check (declared 2026-12-03, before N1 was trained): NB8's Trainer recipe (N1) vs our
train_fold.py (W1), same fold-1 training data, same seed, scored out of fold on F1. No test data.

    python eval/loop_check.py N1_CACHE W1_CACHE

Both caches: float32 logits for the 270 F1 clips (the 3 broken-audio clips of the exclusion list left out).
Decoding: the frozen Gate A decode for one model (blank bias -2, greedy; length matching is the identity
for one member), empty decodes -> canonical. Secondary, reported only: blank bias 0.

Rule: the loop is confirmed if N1 - W1 projected F1 (pi = 0.067) is > 0 with a paired 95% interval
(2,000 sentence-clustered bootstrap resamples, seed 13) excluding zero. Otherwise it is not confirmed.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import fallback, posteriors, scorer, splits_v1  # noqa: E402
from iqra.decode import greedy_decode, log_softmax  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import oof_score as O  # noqa: E402
import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402

PRIMARY_B, SECONDARY_B = -2.0, 0.0
OUT = ROOT / "results" / "gate_reports" / "loop_check.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n1")
    ap.add_argument("w1")
    a = ap.parse_args(argv)
    vocab = Vocab.load(rebuild_vocab.ensure())
    oof = json.loads(O.SPLIT.read_text(encoding="utf-8"))
    splits_v1.check_oof5(oof)
    excluded = set(O.excluded_clips(oof["hash"]))
    f1 = sorted(set(oof["folds"]["F1"]) - excluded)
    truth = S.read_csv(O.TRUTH_OOF)
    truth = truth[truth["ID"].isin(f1)].reset_index(drop=True)
    canon = dict(zip(truth["ID"], truth["Reference_phn"]))
    lps = {}
    for name, path in (("N1", a.n1), ("W1", a.w1)):
        meta, clips = posteriors.read_cache(path)
        assert meta["vocab_hash"] == vocab.hash and meta["split"] == "F1" and meta["split_hash"] == oof["hash"], meta
        assert set(f1) <= set(clips), f"{name}: F1 clips missing"
        lps[name] = {c: log_softmax(posteriors.logits_of(clips[c])) for c in f1}
    report = {"declared": __doc__.strip().split("\n\n")[-1], "clips": len(f1), "test_read": False}
    for b in (PRIMARY_B, SECONDARY_B):
        counts, rows = {}, {}
        for name in ("N1", "W1"):
            hyp = []
            for c, lp in lps[name].items():
                x = lp.copy()
                x[:, vocab.blank_id] += b
                hyp.append({"ID": c, "Prediction": " ".join(greedy_decode(x, vocab.id2tok, vocab.blank_id)[0])})
            hyp, fb = fallback.apply(pd.DataFrame(hyp), canon)
            pc = scorer.per_clip_counts(truth, hyp)
            counts[name] = pc
            rows[name] = {**O.metrics(pc[["TR", "FR", "FA", "TA"]].sum()), "fallback_clips": len(fb)}
        g = scorer.paired_bootstrap_gain(counts["W1"], counts["N1"], canon, 2000, 0.95, 13, "f1_proj", O.PI)
        report[f"b{b:+.0f}"] = {"N1": rows["N1"], "W1": rows["W1"], "N1_minus_W1": g}
        print(f"b={b:+.0f}  N1 P_proj {rows['N1']['P_proj']:.4f} R {rows['N1']['R']:.4f} F1_proj {rows['N1']['F1_proj']:.4f}"
              f" | W1 P_proj {rows['W1']['P_proj']:.4f} R {rows['W1']['R']:.4f} F1_proj {rows['W1']['F1_proj']:.4f}"
              f" | N1-W1 {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]")
    p = report[f"b{PRIMARY_B:+.0f}"]["N1_minus_W1"]
    report["loop_confirmed"] = bool(p["gain"] > 0 and p["excludes_zero"])
    print("loop confirmed" if report["loop_confirmed"] else "loop NOT confirmed", "(primary: b = -2)")
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
