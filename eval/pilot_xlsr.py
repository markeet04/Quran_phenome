"""Phase 2 pilot decision (declared 2026-12-08, before X1 was trained). Out of fold on fold 1; no test data.

    python eval/pilot_xlsr.py X1_CACHE W1_CACHE

X1 = XLS-R 300M + layer sum + causal dilated TCN (train/train_xlsr.py), W1 = our w2v-BERT fold-1 model.
Neither saw fold 1. Scored on the 267 F1 clips left after the broken-audio exclusions.

Decoding (no knob tuned on F1): each system greedy at blank bias -2 (the frozen Gate A value);
empty decodes -> canonical. Fusion: hypothesis level (iqra.vote): minimum-edit-distance alignment of
the two sequences, per-slot vote by token confidence, then length matching after the vote (target:
midpoint of the two greedy lengths, rounded down).

Rule (both must hold to continue to the full XLS-R family; otherwise stop and write up):
  1. X1 alone - W1 >= -0.02 projected F1 (pi = 0.067), point estimate;
  2. fused - W1 >= +0.02 projected F1, point estimate, with the paired 95% interval (2,000
     sentence-clustered bootstrap resamples, seed 13) excluding zero.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import fallback, posteriors, scorer, splits_v1, vote as V  # noqa: E402
from iqra.decode import log_softmax  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import oof_score as O  # noqa: E402
import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402

B = -2.0
ALONE_FLOOR, FUSED_GAIN = -0.02, 0.02
OUT = ROOT / "results" / "gate_reports" / "pilot_xlsr.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x1")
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

    hyps = {}
    for name, path in (("X1", a.x1), ("W1", a.w1)):
        meta, clips = posteriors.read_cache(path)
        assert meta["vocab_hash"] == vocab.hash and meta["split"] == "F1" and meta["split_hash"] == oof["hash"], meta
        assert set(f1) <= set(clips), f"{name}: F1 clips missing"
        hyps[name] = {c: V.tokens_with_confidence(log_softmax(posteriors.logits_of(clips[c])), B, vocab.blank_id,
                                                  vocab.id2tok) for c in f1}
    rows = {"X1": [], "W1": [], "fused": []}
    lens = []
    for c in f1:
        w, x = hyps["W1"][c], hyps["X1"][c]
        toks, th, target = V.vote_matched(w, x)               # system 0 = W1 (wins exact ties)
        rows["W1"].append({"ID": c, "Prediction": " ".join(w[0])})
        rows["X1"].append({"ID": c, "Prediction": " ".join(x[0])})
        rows["fused"].append({"ID": c, "Prediction": " ".join(toks)})
        lens.append((len(w[0]), len(x[0]), target, len(toks), th))
    counts, res = {}, {}
    for name, r in rows.items():
        hyp, fb = fallback.apply(pd.DataFrame(r), canon)
        pc = scorer.per_clip_counts(truth, hyp)
        counts[name] = pc
        res[name] = {**O.metrics(pc[["TR", "FR", "FA", "TA"]].sum()), "fallback_clips": len(fb)}
    gains = {n: scorer.paired_bootstrap_gain(counts["W1"], counts[n], canon, 2000, 0.95, 13, "f1_proj", O.PI)
             for n in ("X1", "fused")}
    L = np.array(lens, dtype=float)
    lengths = {"W1_mean": L[:, 0].mean(), "X1_mean": L[:, 1].mean(), "target_mean": L[:, 2].mean(),
               "fused_mean": L[:, 3].mean(), "exact_match_share": float((L[:, 3] == L[:, 2]).mean()),
               "theta_mean": L[:, 4].mean(), "canonical_mean": float(np.mean([len(canon[c].split()) for c in f1]))}
    c1 = gains["X1"]["gain"] >= ALONE_FLOOR
    c2 = gains["fused"]["gain"] >= FUSED_GAIN and gains["fused"]["excludes_zero"]
    report = {"declared": __doc__.strip().split("\n\n", 1)[1], "clips": len(f1), "test_read": False, "blank_bias": B,
              "systems": res, "vs_W1": gains, "lengths": lengths,
              "condition_1_X1_alone_ge_-0.02": bool(c1), "condition_2_fused_ge_+0.02_and_excludes_zero": bool(c2),
              "continue_to_full_family": bool(c1 and c2)}
    for n in ("W1", "X1", "fused"):
        r = res[n]
        g = f" | vs W1 {gains[n]['gain']:+.4f} [{gains[n]['lo']:+.4f}, {gains[n]['hi']:+.4f}]" if n in gains else ""
        print(f"{n:6s} P_proj {r['P_proj']:.4f} R {r['R']:.4f} F1_proj {r['F1_proj']:.4f}{g}")
    print("lengths:", {k: round(float(v), 3) for k, v in lengths.items()})
    print(f"condition 1 (X1 alone >= -0.02): {'PASS' if c1 else 'FAIL'}; "
          f"condition 2 (fused >= +0.02, interval excludes zero): {'PASS' if c2 else 'FAIL'}")
    print("CONTINUE to the full XLS-R family" if c1 and c2 else "STOP: write up (b)")
    Path(a.out).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
