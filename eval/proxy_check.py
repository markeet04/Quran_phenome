"""Proxy check (Beat-0.7201 spec P0.4): does DEV rank checkpoints the way test does?

    python eval/proxy_check.py [--ledger results/ledger.csv] [--runs W0,A1,...]

Pairs each run's latest DEV row with its P0.4 diagnostic test row in the ledger and prints
the Spearman rank correlation of their F1. Below 0.7: enlarge DEV to 30% and repeat.
Diagnostic only: nothing may be chosen from the test column.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iqra import ledger  # noqa: E402

THRESHOLD = 0.7


def spearman(x, y) -> float:
    return float(pd.Series(list(x)).rank().corr(pd.Series(list(y)).rank()))


def pairs(rows, runs=None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    dev = df[df["split"] == "dev"].groupby("run_id").last()["F1"].astype(float)
    test = df[(df["split"] == "test") & (df["gate"] == "P0.4")].groupby("run_id").last()["F1"].astype(float)
    both = pd.DataFrame({"dev_F1": dev, "test_F1": test}).dropna()
    if runs:
        both = both.loc[[r for r in runs if r in both.index]]
    return both


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", default=str(ROOT / "results" / "ledger.csv"))
    ap.add_argument("--runs", help="comma-separated run IDs (default: every run with both rows)")
    a = ap.parse_args(argv)
    both = pairs(ledger.read(a.ledger), a.runs.split(",") if a.runs else None)
    if len(both) < 3:
        sys.exit(f"need at least 3 runs with a DEV row and a P0.4 test row; have {len(both)}")
    rho = spearman(both["dev_F1"], both["test_F1"])
    print(both.sort_values("dev_F1", ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nSpearman rho = {rho:.3f} over {len(both)} runs -> "
          + ("DEV is a usable proxy" if rho >= THRESHOLD else "BELOW 0.7: enlarge DEV to 30% and repeat P0.4"))


if __name__ == "__main__":
    main()
