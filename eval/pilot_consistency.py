"""Consistency pilot decision (rule: results/gate_reports/pilot_consistency_rule.json, committed before training).

    python eval/pilot_consistency.py C1_CACHE W1_CACHE

C1 = W1's recipe + the consistency loss (train/train_consistency.py), W1 = our fold-1 model. Neither saw fold 1.
Scored exactly as loop_check / pilot_xlsr: the F1 clips minus the broken-audio exclusions, greedy at blank bias -2
(the frozen Gate A value), empty decodes -> canonical, projected F1 at pi = 0.067. No test data.

Rule: continue (5 FULL refits -> Gate B) ONLY if C1 - W1 >= +0.02 projected F1 with the paired 95% interval
(2,000 sentence-clustered bootstrap resamples, seed 13) excluding zero. Otherwise stop for good.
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

BLANK_BIAS, MIN_GAIN = -2.0, 0.02
OUT = ROOT / "results" / "gate_reports" / "pilot_consistency.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("c1")
    ap.add_argument("w1")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    vocab = Vocab.load(rebuild_vocab.ensure())
    oof = json.loads(O.SPLIT.read_text(encoding="utf-8"))
    splits_v1.check_oof5(oof)
    f1 = sorted(set(oof["folds"]["F1"]) - set(O.excluded_clips(oof["hash"])))
    truth = S.read_csv(O.TRUTH_OOF)
    truth = truth[truth["ID"].isin(f1)].reset_index(drop=True)
    canon = dict(zip(truth["ID"], truth["Reference_phn"]))
    counts, rows = {}, {}
    for name, path in (("C1", a.c1), ("W1", a.w1)):
        meta, clips = posteriors.read_cache(path)
        assert meta["vocab_hash"] == vocab.hash and meta["split"] == "F1" and meta["split_hash"] == oof["hash"], meta
        assert set(f1) <= set(clips), f"{name}: F1 clips missing"
        hyp = []
        for c in f1:
            x = log_softmax(posteriors.logits_of(clips[c])).copy()
            x[:, vocab.blank_id] += BLANK_BIAS
            hyp.append({"ID": c, "Prediction": " ".join(greedy_decode(x, vocab.id2tok, vocab.blank_id)[0])})
        hyp, fb = fallback.apply(pd.DataFrame(hyp), canon)
        counts[name] = scorer.per_clip_counts(truth, hyp)
        rows[name] = {**O.metrics(counts[name][["TR", "FR", "FA", "TA"]].sum()), "fallback_clips": len(fb),
                      "checkpoint": meta.get("checkpoint")}
        print(f"{name}  P_proj {rows[name]['P_proj']:.4f} R {rows[name]['R']:.4f} F1_proj {rows[name]['F1_proj']:.4f}")
    g = scorer.paired_bootstrap_gain(counts["W1"], counts["C1"], canon, 2000, 0.95, 13, "f1_proj", O.PI)
    passed = bool(g["gain"] >= MIN_GAIN and g["excludes_zero"])
    print(f"C1 - W1 {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] -> "
          + ("CONTINUE: 5 FULL refits, then Gate B" if passed else "STOP for good: finalise writeup_b.md"))
    report = {"declared": __doc__.strip().split("\n\n")[-1], "clips": len(f1), "test_read": False,
              "blank_bias": BLANK_BIAS, "systems": rows, "C1_minus_W1": g, "continue_to_refits": passed}
    Path(a.out).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
