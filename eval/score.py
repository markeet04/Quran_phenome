"""Scoring harness (Beat-0.7201 spec P0.3).

    python eval/score.py HYP.csv --split dev  --run-id W0 [--config cfg.yaml] [--members W0]
    python eval/score.py HYP.csv --split test --gate A --config configs/gateA.yaml --run-id gateA ...

HYP.csv: ID,Prediction (space-separated phonemes). Scores with the official IqraEval scorer
(unchanged, via iqra.scorer), prints P/R/F1/PER, error counts per type and per phoneme
class, writes a JSON report and appends one row to results/ledger.csv.

Test mode refuses to run without --gate A|B|C (P0.4 = the proxy check's diagnostic scores),
refuses a gate that was already scored, and checks the truth file against the pinned
answer key (configs/data.yaml).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iqra import analysis, ledger, scorer  # noqa: E402

DEFAULT_TRUTH = {"dev": ROOT / "data" / "truth_dev_v1.csv", "test": ROOT / "data" / "truth_test_cd27009.csv"}
DEFAULT_LEDGER = ROOT / "results" / "ledger.csv"


def pinned_test_sha() -> str:
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    return cfg["test_key"]["sha256"]


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def score(hyp_path, split, truth_path=None, gate=None, config=None, run_id=None, members="",
          train_gpu_hours="", infer_seconds="", notes="", ledger_path=DEFAULT_LEDGER, report_dir=None,
          check_test_key=True) -> dict:
    truth_path = Path(truth_path or DEFAULT_TRUTH[split])
    cfg_hash = ledger.config_hash(config) if config else ""
    ledger.check_gate(ledger_path, split, gate, cfg_hash)        # before anything is scored
    truth_sha = ledger.sha256_file(truth_path)
    if split == "test" and check_test_key and truth_sha != pinned_test_sha():
        raise ledger.GateError(f"{truth_path} is not the pinned answer key (sha256 {truth_sha[:12]}...)")
    truth, hyp = read_csv(truth_path), read_csv(hyp_path)
    official = scorer.official_score(truth, hyp)
    events = analysis.events_frame(truth, hyp)
    classes = analysis.class_table(events)
    types = analysis.error_type_table(events)
    a = classes.loc["all"]
    if (int(a["TR"]), int(a["FR"]), int(a["FA"])) != (official["TR"], official["FR"], official["FA"]):
        raise AssertionError("per-class counts do not add up to the official totals")
    run_id = run_id or Path(hyp_path).stem
    row = ledger.append(ledger_path, {
        "run_id": run_id, "members": members, "decoding_config_hash": cfg_hash, "split": split,
        "P": official["precision"], "R": official["recall"], "F1": official["f1"], "PER": official["per"],
        "train_gpu_hours": train_gpu_hours, "infer_seconds": infer_seconds, "notes": notes,
        "gate": gate or "", "hyp_sha256": ledger.sha256_file(hyp_path), "truth_sha256": truth_sha})
    report = {"ledger_row": row, "official": {k: v for k, v in official.items() if k != "stdout"},
              "classes": classes.reset_index(names="class").to_dict("records"),
              "error_types": types.reset_index().to_dict("records")}
    report_dir = Path(report_dir or ROOT / "results" / "reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{run_id}_{split}{'_gate' + gate if gate else ''}.json").write_text(
        json.dumps(report, indent=1, default=float), encoding="utf-8")
    report["tables"] = (classes, types)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hyp")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--truth", help="truth CSV (ID,Reference_phn,Annotation_phn); default data/truth_<split>...")
    ap.add_argument("--gate", help="A|B|C for test (P0.4 for the proxy check)")
    ap.add_argument("--config", help="decoding config file (.yaml/.json), hashed into the ledger")
    ap.add_argument("--run-id")
    ap.add_argument("--members", default="")
    ap.add_argument("--train-gpu-hours", default="")
    ap.add_argument("--infer-seconds", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    a = ap.parse_args(argv)
    try:
        r = score(a.hyp, a.split, a.truth, a.gate, a.config, a.run_id, a.members, a.train_gpu_hours,
                  a.infer_seconds, a.notes, a.ledger)
    except ledger.GateError as e:
        sys.exit(f"REFUSED: {e}")
    o = r["official"]
    print(f"{r['ledger_row']['run_id']} [{a.split}{' gate ' + a.gate if a.gate else ''}]  "
          f"P {o['precision']:.4f}  R {o['recall']:.4f}  F1 {o['f1']:.4f}  PER {o['per']:.4f}  "
          f"(TR {o['TR']}, FR {o['FR']}, FA {o['FA']})")
    classes, types = r["tables"]
    pd.set_option("display.width", 160)
    print("\nper phoneme class:\n" + classes.to_string(float_format=lambda x: f"{x:.4f}"))
    print("\nper error type:\n" + types.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"\nledger: {a.ledger}")


if __name__ == "__main__":
    main()
