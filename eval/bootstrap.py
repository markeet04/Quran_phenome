"""Paired bootstrap (Beat-0.7201 spec P0.3): CI of F1 for two systems and of their difference.

    python eval/bootstrap.py BASE.csv NEW.csv --split dev [--unit sentence|clip] [--n 1000]

Resamples are drawn by canonical sentence by default: Extra/test sentences are read many
times, so recordings of one sentence are not independent and a clip bootstrap gives
intervals that are too narrow. --unit clip gives the spec's plain clip bootstrap.
Scores DEV freely; the test split needs --gate (it reads the answer key), like score.py.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from iqra import ledger, scorer  # noqa: E402
from score import DEFAULT_TRUTH, read_csv  # noqa: E402


def run(base_csv, new_csv, truth_csv, unit="sentence", n=1000, interval=0.95, seed=13) -> dict:
    truth = read_csv(truth_csv)
    cb = scorer.per_clip_counts(truth, read_csv(base_csv))
    cn = scorer.per_clip_counts(truth, read_csv(new_csv))
    clusters = (dict(zip(truth["ID"], truth["Reference_phn"])) if unit == "sentence"
                else dict(zip(truth["ID"], truth["ID"])))
    return {"base": scorer.bootstrap_f1_interval(cb, clusters, n, interval, seed),
            "new": scorer.bootstrap_f1_interval(cn, clusters, n, interval, seed),
            "gain": scorer.paired_bootstrap_gain(cb, cn, clusters, n, interval, seed)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--truth")
    ap.add_argument("--gate")
    ap.add_argument("--unit", choices=["sentence", "clip"], default="sentence")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--interval", type=float, default=0.95)
    a = ap.parse_args(argv)
    if a.split == "test" and a.gate not in ledger.GATES + ledger.DIAGNOSTIC_GATES:
        sys.exit("REFUSED: the test split needs --gate A|B|C (or P0.4)")
    r = run(a.base, a.new, a.truth or DEFAULT_TRUTH[a.split], a.unit, a.n, a.interval)
    pct = int(round(100 * a.interval))
    for k in ("base", "new"):
        b = r[k]
        print(f"{k:4s} F1 {b['f1']:.4f}  {pct}% CI [{b['lo']:.4f}, {b['hi']:.4f}]")
    g = r["gain"]
    print(f"gain {g['gain']:+.4f}  {pct}% CI [{g['lo']:+.4f}, {g['hi']:+.4f}]  "
          f"({g['n_clusters']} {a.unit} clusters; {'excludes' if g['excludes_zero'] else 'includes'} zero)")


if __name__ == "__main__":
    main()
