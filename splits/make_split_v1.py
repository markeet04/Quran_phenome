"""Build splits/extra_is26_v1.json (Beat-0.7201 spec P0.1).

    python splits/make_split_v1.py OLD_SPLITS.json [--old-dev-truth truth_extra_dev.csv]

OLD_SPLITS.json is NB11's splits.json (Kaggle dataset `iqra-splits`). Needs read access to
the gated IqraEval/Iqra_Extra_IS26 (HF_TOKEN, or a Hugging Face login).
Writes (IDs only, safe to commit):  splits/extra_is26_v1.json
Writes (labels, gated, not committed): data/truth_dev_v1.csv, data/truth_extra_train_v1.csv
Checks: the dataset rows match NB11's IDs; the rebuilt DEV truth equals NB11's
truth_extra_dev.csv byte for byte (if given); both phoneme columns present; sentence-disjoint;
mispronounced-phoneme ratio of DEV within 2 points of EXTRA-TRAIN.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iqra import data, splits_v1  # noqa: E402

DATASET = "IqraEval/Iqra_Extra_IS26"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old_splits")
    ap.add_argument("--old-dev-truth", help="NB11 truth_extra_dev.csv, to prove DEV is unchanged")
    ap.add_argument("--out", default=str(ROOT / "splits" / "extra_is26_v1.json"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    a = ap.parse_args(argv)

    from datasets import load_dataset
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN") or None
    revision = HfApi().dataset_info(DATASET, token=token).sha
    extra = load_dataset(DATASET, split="train", revision=revision, token=token)
    extra = extra.remove_columns([c for c in extra.column_names if c == "audio"])
    for col in ("phoneme_ref", "phoneme_mis"):
        if col not in extra.column_names:
            sys.exit(f"STOP: {DATASET} has no {col} column ({extra.column_names}); P0.1 needs both "
                     "the canonical and the spoken phoneme sequence")

    old = data.load_splits(a.old_splits)
    ids_by_row = old["extra"]["ids_by_row"]
    if len(ids_by_row) != len(extra):
        sys.exit(f"STOP: dataset has {len(extra)} rows, NB11 split was built on {len(ids_by_row)}: "
                 "the dataset changed since NB11")
    id_col = data.find_column(extra.column_names, data.ID_COLUMNS)
    if id_col and old["extra"].get("ids_by_row") and not str(ids_by_row[0]).startswith("extra"):
        now = [str(x) for x in extra[id_col]]
        if now != [str(x) for x in ids_by_row]:
            sys.exit("STOP: dataset row IDs differ from NB11's: the dataset changed since NB11")
    canon = ["" if x is None else str(x) for x in extra["phoneme_ref"]]
    said = ["" if x is None else str(x) for x in extra["phoneme_mis"]]
    rows = {ids_by_row[i]: (canon[i], said[i]) for i in range(len(extra))}

    v1 = splits_v1.build(old, rows)
    v1["dataset_revision"] = revision
    splits_v1.check(v1)

    dd = Path(a.data_dir)
    dd.mkdir(parents=True, exist_ok=True)
    dev_truth = data.truth_frame(v1["dev"], [rows[i][0] for i in v1["dev"]], [rows[i][1] for i in v1["dev"]])
    if a.old_dev_truth:
        import pandas as pd
        old_t = pd.read_csv(a.old_dev_truth, keep_default_na=False, dtype=str).sort_values("ID").reset_index(drop=True)
        new_t = dev_truth.sort_values("ID").reset_index(drop=True)
        if not old_t.equals(new_t.astype(str)):
            sys.exit("STOP: rebuilt DEV truth differs from NB11's truth_extra_dev.csv")
        v1["dev_truth_matches_nb11"] = True
    dev_truth.to_csv(dd / "truth_dev_v1.csv", index=False)
    tr = v1["extra_train"]
    data.truth_frame(tr, [rows[i][0] for i in tr], [rows[i][1] for i in tr]).to_csv(
        dd / "truth_extra_train_v1.csv", index=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    data.save_splits(v1, a.out)
    print(json.dumps({k: v1[k] for k in ("sizes", "mispronounced_ratio", "hash", "dataset_revision")}, indent=1))
    print(f"wrote {a.out}, {dd / 'truth_dev_v1.csv'}, {dd / 'truth_extra_train_v1.csv'}")


if __name__ == "__main__":
    main()
