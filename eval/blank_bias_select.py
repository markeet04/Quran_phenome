"""Blank-bias choice from out-of-fold scores only (Beat-0.7201 OOF protocol, rule of 2026-11-30).

    python eval/blank_bias_select.py CACHE_DIR

No test data is read. Single fold members (variant last), each clip by its out-of-fold model,
the 3 broken-audio clips excluded, empty decodes -> canonical (iqra.fallback).

Rule: walk outward from b = 0 towards negative values (-1, -2, ... -5); keep going while each
step's paired projected-F1 gain over the previous value has a 95% sentence-clustered interval
that excludes zero (and is positive). Recall guard: stop no more than one step past the first
value whose out-of-fold recall drops below RECALL_FLOOR (b = 0's recall, 0.697).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import scorer, splits_v1  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import blank_bias_check as B  # noqa: E402
import oof_score as O  # noqa: E402
import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402

WALK = (0, -1, -2, -3, -4, -5)
RECALL_FLOOR = 0.697
OUT = ROOT / "results" / "gate_reports" / "blank_bias_select.json"


def select(rows, steps):
    """rows: b -> metrics (R, F1_proj); steps: b -> paired gain of b over the previous (less negative) b."""
    chosen, guard_point, why = 0, None, ""
    for prev, b in zip(WALK, WALK[1:]):
        if guard_point is not None and b < guard_point - 1:
            why = f"recall guard: recall first fell below {RECALL_FLOOR} at b={guard_point}; at most one step past it"
            break
        g = steps[b]["f1_proj"]
        if not (g["gain"] > 0 and g["excludes_zero"]):
            why = f"b={b} does not beat b={prev} with an interval excluding zero"
            break
        chosen = b
        if guard_point is None and rows[b]["R"] < RECALL_FLOOR:
            guard_point = b
    else:
        why = f"every step to b={WALK[-1]} gained with an interval excluding zero (grid end)"
    return chosen, guard_point, why


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir")
    a = ap.parse_args(argv)
    cdir = Path(a.cache_dir)
    vocab = Vocab.load(rebuild_vocab.ensure())
    oof = json.loads(O.SPLIT.read_text(encoding="utf-8"))
    splits_v1.check_oof5(oof)
    excluded = O.excluded_clips(oof["hash"])
    truth = S.read_csv(O.TRUTH_OOF)
    truth = truth[~truth["ID"].isin(excluded)].reset_index(drop=True)
    clusters = dict(zip(truth["ID"], truth["Reference_phn"]))
    lps = {}
    for k in range(1, O.K + 1):
        lps.update(B.read(cdir / f"post_W{k}_last_oof.pt", vocab, f"F{k}", k, oof["hash"], oof["folds"][f"F{k}"]))
    lps = {c: v for c, v in lps.items() if c not in excluded}

    rows, counts = {}, {}
    for b in WALK:
        hyp, fb = B.decode(lps, b, vocab, clusters)
        off = scorer.official_score(truth, hyp)
        pc = scorer.per_clip_counts(truth, hyp)
        s = pc[["TR", "FR", "FA", "TA"]].sum()
        assert (int(s["TR"]), int(s["FR"]), int(s["FA"])) == (off["TR"], off["FR"], off["FA"])
        counts[b] = pc
        rows[b] = {**O.metrics(s), "fallback_clips": fb}
    steps = {b: {m: scorer.paired_bootstrap_gain(counts[prev], counts[b], clusters, 2000, 0.95, 13, m, O.PI)
                 for m in ("f1_proj", "precision_proj")} for prev, b in zip(WALK, WALK[1:])}
    chosen, guard_point, why = select(rows, steps)
    # the same walk without the recall guard, for the record only
    free = 0
    for prev, b in zip(WALK, WALK[1:]):
        g = steps[b]["f1_proj"]
        if not (g["gain"] > 0 and g["excludes_zero"]):
            break
        free = b
    report = {"rule": __doc__.strip().split("\n\n", 2)[2], "recall_floor": RECALL_FLOOR, "oof": rows, "steps": steps,
              "blank_bias": chosen, "reason": why, "recall_guard_point": guard_point,
              "without_recall_guard": free, "test_read": False}
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")

    t = pd.DataFrame(rows).T[["P", "R", "F1", "FAR", "P_proj", "F1_proj"]]
    t["fallback"] = [len(rows[b]["fallback_clips"]) for b in t.index]
    print(t.to_string(float_format=lambda x: f"{x:.4f}"))
    for b, g in steps.items():
        x = g["f1_proj"]
        print(f"  b={b:+d} vs b={b + 1:+d}: F1_proj {x['gain']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
              f"{' *' if x['excludes_zero'] else ''}")
    print(f"\nchosen blank bias {chosen:+d}: {why}\n(without the recall guard: {free:+d})\nwrote {OUT}")


if __name__ == "__main__":
    main()
