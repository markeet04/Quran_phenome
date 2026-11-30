"""Blank-bias rank check (Beat-0.7201 OOF protocol, declared 2026-11-30, before any score was seen).

    python eval/blank_bias_check.py CACHE_DIR [--no-test]

Question: does out-of-fold scoring rank decoding settings for the same models on the same clips
the way test does? Setting: blank bias b in {-1, 0, +1, +2}, added to the blank log-posterior
before the greedy argmax (b > 0 = more blanks = fewer emitted phonemes).

  OOF:  each Extra clip decoded by the one fold model that never saw it (variant last; the 3
        broken-audio clips of splits/extra_is26_oof5_v1_excluded.json left out). Out of fold
        there is no fusion: every other fold model trained on the clip.
  test: the W1-W5 fusion (equal-weight mean of member probabilities per frame), variant last.
        Each b is scored once, tagged P0.4 (diagnostic) in the ledger.

Pass needs both: Spearman >= 0.8 between OOF projected F1 and test F1 over the 4 values, and
projected precision (OOF) moving in the same direction as test precision on each of the 3 steps
between neighbouring values.

The blank bias itself is chosen from OOF only, and the choice is written to the report BEFORE
test is scored: highest projected F1; if its paired interval against b = 0 includes zero, the
value with the higher projected precision among those with recall >= the b = 0 recall; never
more than one grid step beyond the first value whose recall falls below b = 0's.

Empty decodes fall back to the clip's canonical sequence (iqra.fallback), on both sides; the
count is logged per run. Grid edge (2026-11-30): the OOF choice landed on b = -1, the edge, so
the grid is extended OUT OF FOLD ONLY to b in {-3, -2}; -2 or -3 replaces -1 only if it beats -1
with a paired interval excluding zero. The rank check keeps its 4 declared points.
Test rows already in the ledger (same run ID, config hash and hypothesis hash) are reused, not
re-scored.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import fallback, ledger, posteriors, scorer, splits_v1  # noqa: E402
from iqra.decode import ensemble_log_posteriors, greedy_decode, log_softmax  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import oof_score as O  # noqa: E402
import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402

GRID = (-1, 0, 1, 2)
EXTENDED = (-3, -2)                      # OOF only
OUT = ROOT / "results" / "gate_reports" / "blank_bias_check.json"
CFG_DIR = ROOT / "results" / "gate_reports" / "blank_bias_configs"


def read(path, vocab, split, fold, split_hash, ids=None):
    meta, clips = posteriors.read_cache(path)
    if (meta["vocab_hash"], meta["split"], str(meta["fold"]), meta["split_hash"]) != (vocab.hash, split, str(fold),
                                                                                     split_hash):
        raise AssertionError(f"{path.name}: unexpected meta {meta}")
    if ids is not None and set(clips) != set(ids):
        raise AssertionError(f"{path.name}: clips differ from {split}")
    return {cid: log_softmax(posteriors.logits_of(e)) for cid, e in clips.items()}


def decode(lps: dict, b, vocab, canonical):
    rows = []
    for cid, lp in lps.items():
        x = lp.copy()
        x[:, vocab.blank_id] += b
        rows.append({"ID": cid, "Prediction": " ".join(greedy_decode(x, vocab.id2tok, vocab.blank_id)[0])})
    return fallback.apply(pd.DataFrame(rows), canonical)


def choose(oof_rows, gains):
    """The pre-declared OOF rule (module docstring). oof_rows: b -> metrics; gains: b -> paired gain vs 0."""
    base_r = oof_rows[0]["R"]
    allowed, below = [], None
    for b in sorted(GRID):                       # cap: at most one step past the first recall drop (b > 0)
        if b > 0 and below is not None and b > below + 1:
            break
        allowed.append(b)
        if b > 0 and below is None and oof_rows[b]["R"] < base_r:
            below = b
    best = max(allowed, key=lambda b: oof_rows[b]["F1_proj"])
    if best == 0 or gains[best]["f1_proj"]["excludes_zero"]:
        return best, "highest OOF projected F1" + ("" if best == 0 else " (interval vs b=0 excludes zero)")
    ok = [b for b in allowed if oof_rows[b]["R"] >= base_r]
    pick = max(ok, key=lambda b: oof_rows[b]["P_proj"])
    return pick, (f"b={best} has the highest OOF projected F1 but its interval vs b=0 includes zero; "
                  f"b={pick} has the highest projected precision among values with recall >= b=0's")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir")
    ap.add_argument("--no-test", action="store_true", help="OOF side only (no test scoring, no ledger rows)")
    a = ap.parse_args(argv)
    cdir = Path(a.cache_dir)
    vocab = Vocab.load(rebuild_vocab.ensure())
    oof = json.loads(O.SPLIT.read_text(encoding="utf-8"))
    splits_v1.check_oof5(oof)
    excluded = O.excluded_clips(oof["hash"])
    truth = S.read_csv(O.TRUTH_OOF)
    truth = truth[~truth["ID"].isin(excluded)].reset_index(drop=True)
    clusters = dict(zip(truth["ID"], truth["Reference_phn"]))
    work = Path(tempfile.mkdtemp(prefix="blank_bias_"))
    truth_path = work / "truth_oof_scored.csv"
    truth.to_csv(truth_path, index=False)

    # ---- OOF side --------------------------------------------------------------------------
    lps = {}
    for k in range(1, O.K + 1):
        lps.update(read(cdir / f"post_W{k}_last_oof.pt", vocab, f"F{k}", k, oof["hash"], oof["folds"][f"F{k}"]))
    lps = {c: v for c, v in lps.items() if c not in excluded}
    report = {"declared": __doc__.strip().splitlines()[0], "grid": list(GRID), "excluded": excluded,
              "oof": {}, "oof_vs_b0": {}}
    counts = {}
    for b in GRID + EXTENDED:
        hyp, fb = decode(lps, b, vocab, clusters)
        hp = work / f"oof_b{b:+d}.csv"
        hyp.to_csv(hp, index=False)
        off = scorer.official_score(truth, hyp)
        pc = scorer.per_clip_counts(truth, hyp)
        s = pc[["TR", "FR", "FA", "TA"]].sum()
        assert (int(s["TR"]), int(s["FR"]), int(s["FA"])) == (off["TR"], off["FR"], off["FA"])
        counts[b] = pc
        report["oof"][b] = {**O.metrics(s), "official_f1": off["f1"], "fallback_clips": fb}
    for b in GRID:
        if b != 0:
            report["oof_vs_b0"][b] = {m: scorer.paired_bootstrap_gain(counts[0], counts[b], clusters, 2000, 0.95, 13,
                                                                      m, O.PI)
                                      for m in ("f1_proj", "precision_proj")}
    pick, why = choose(report["oof"], report["oof_vs_b0"])
    report["oof_choice"] = {"blank_bias": pick, "rule": why}
    if pick == min(GRID):                        # grid edge: extend out of fold only
        report["oof_vs_edge"] = {b: {m: scorer.paired_bootstrap_gain(counts[pick], counts[b], clusters, 2000, 0.95,
                                                                      13, m, O.PI)
                                     for m in ("f1_proj", "precision_proj")} for b in EXTENDED}
        better = [b for b in EXTENDED if report["oof_vs_edge"][b]["f1_proj"]["gain"] > 0
                  and report["oof_vs_edge"][b]["f1_proj"]["excludes_zero"]]
        if better:
            new = max(better, key=lambda b: report["oof"][b]["F1_proj"])
            report["oof_choice"] = {"blank_bias": new, "rule": f"extended grid: b={new} beats b={pick} with a paired "
                                                                f"interval excluding zero", "grid_choice": pick}
        else:
            report["oof_choice"]["extended"] = f"b in {list(EXTENDED)}: none beats b={pick} with an interval excluding zero"
    pick = report["oof_choice"]["blank_bias"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")   # choice fixed before test

    tab = pd.DataFrame(report["oof"]).T.sort_index()[["P", "R", "F1", "FAR", "P_proj", "F1_proj"]]
    tab["fallback"] = [len(report["oof"][b]["fallback_clips"]) for b in tab.index]
    print("OOF (each clip by its out-of-fold model, last):\n" + tab.to_string(float_format=lambda x: f"{x:.4f}"))
    for b, g in report["oof_vs_b0"].items():
        print(f"  b={b:+d} vs 0: " + "  ".join(f"{m} {x['gain']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]" for m, x in g.items()))
    for b, g in report.get("oof_vs_edge", {}).items():
        print(f"  b={b:+d} vs {min(GRID):+d}: " + "  ".join(f"{m} {x['gain']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
                                                         for m, x in g.items()))
    print(f"OOF choice (fixed before test): blank bias {pick:+d} - {report['oof_choice']['rule']}")
    if a.no_test:
        return

    # ---- test side (P0.4 diagnostic) ----------------------------------------------------------
    test_canon = O.test_canonical()
    logged = {r["run_id"]: r for r in ledger.read(S.DEFAULT_LEDGER) if r["split"] == "test" and r["gate"] == "P0.4"}
    members = [read(cdir / f"post_W{k}_last_test.pt", vocab, "test", k, oof["hash"]) for k in range(1, O.K + 1)]
    ids = sorted(members[0])
    assert len(ids) == 1642 and all(set(m) == set(ids) for m in members)
    fused = {c: ensemble_log_posteriors([m[c] for m in members]) for c in ids}
    del members
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    report["test"] = {}
    for b in GRID:
        hyp, fb = decode(fused, b, vocab, test_canon)
        cfg = CFG_DIR / f"wfus_last_bb{b:+d}.json"
        cfg.write_text(json.dumps({"members": [f"W{k}_last" for k in range(1, 6)], "fusion": "mean probability, equal",
                                   "decode": "greedy", "blank_bias": b}, indent=1), encoding="utf-8")
        hp = work / f"test_b{b:+d}.csv"
        hyp.to_csv(hp, index=False)
        run_id = f"WFUS_last_bb{b:+d}"
        if run_id in logged:                     # scored before: reuse only if it is the identical submission
            r = logged[run_id]
            if (r["decoding_config_hash"], r["hyp_sha256"]) != (ledger.config_hash(cfg), ledger.sha256_file(hp)):
                raise SystemExit(f"{run_id} is in the ledger with a different config or hypotheses; not re-scoring")
            report["test"][b] = {"P": float(r["P"]), "R": float(r["R"]), "F1": float(r["F1"]), "fallback_clips": fb,
                                 "reused_ledger_row": r["date"]}
            continue
        rep = S.score(hp, "test", gate="P0.4", config=cfg, run_id=f"WFUS_last_bb{b:+d}", members="W1-W5 last",
                      notes=f"P0.4 diagnostic: blank-bias rank check (b={b:+d}, W1-W5 fusion, greedy); blank bias is "
                            f"chosen from OOF only (b={pick:+d}, fixed before this score); {fallback.note(fb)}")
        o = rep["official"]
        report["test"][b] = {"P": o["precision"], "R": o["recall"], "F1": o["f1"], "TR": o["TR"], "FR": o["FR"],
                             "FA": o["FA"], "fallback_clips": fb}
    oof_f1 = pd.Series({b: report["oof"][b]["F1_proj"] for b in GRID})
    test_f1 = pd.Series({b: report["test"][b]["F1"] for b in GRID})
    rho = float(oof_f1.rank().corr(test_f1.rank()))
    steps = []
    for lo, hi in zip(GRID, GRID[1:]):
        d_oof = report["oof"][hi]["P_proj"] - report["oof"][lo]["P_proj"]
        d_test = report["test"][hi]["P"] - report["test"][lo]["P"]
        steps.append({"step": f"{lo:+d}->{hi:+d}", "oof_P_proj": d_oof, "test_P": d_test, "same": bool(d_oof * d_test > 0)})
    passed = rho >= 0.8 and all(s["same"] for s in steps)
    report["check"] = {"spearman_f1": rho, "precision_steps": steps, "pass": passed}
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    t = pd.DataFrame({"OOF F1_proj": oof_f1, "test F1": test_f1,
                      "OOF P_proj": {b: report["oof"][b]["P_proj"] for b in GRID},
                      "test P": {b: report["test"][b]["P"] for b in GRID},
                      "OOF R": {b: report["oof"][b]["R"] for b in GRID},
                      "test R": {b: report["test"][b]["R"] for b in GRID}})
    print("\n" + t.to_string(float_format=lambda x: f"{x:.4f}"))
    for s in steps:
        print(f"  {s['step']}: OOF P_proj {s['oof_P_proj']:+.4f}  test P {s['test_P']:+.4f}  "
              f"{'same' if s['same'] else 'DIFFERENT'}")
    print(f"Spearman (F1) {rho:.3f} -> {'PASS' if passed else 'FAIL'}\nwrote {OUT}")


if __name__ == "__main__":
    main()
