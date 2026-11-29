"""results/ledger.csv: one row per scored hypothesis file (Beat-0.7201 spec P0.5).

Every number reported to the team comes from this file. Test rows carry a gate; a gate is
scored once (A, B, C); P0.4 rows are the proxy check's diagnostic test scores, from which
nothing may be chosen.
"""
import csv
import datetime
import hashlib
import json
from pathlib import Path

COLUMNS = ["run_id", "date", "members", "decoding_config_hash", "split", "P", "R", "F1", "PER",
           "train_gpu_hours", "infer_seconds", "notes",
           # beyond the spec's list: which gate, and fingerprints of exactly what was scored
           "gate", "hyp_sha256", "truth_sha256"]
GATES = ("A", "B", "C")
DIAGNOSTIC_GATES = ("P0.4",)


class GateError(PermissionError):
    pass


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(config) -> str:
    """Stable 12-hex fingerprint of a decoding config (a dict, or a .yaml/.json file)."""
    if isinstance(config, (str, Path)):
        text = Path(config).read_text(encoding="utf-8")
        if str(config).endswith((".yaml", ".yml")):
            import yaml
            config = yaml.safe_load(text)
        else:
            config = json.loads(text)
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def read(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_gate(path, split, gate, cfg_hash):
    """Refuse a test scoring without a gate, or a second scoring of a gate (A/B/C)."""
    if split != "test":
        if gate:
            raise GateError("--gate is only for the test split")
        return
    if gate not in GATES + DIAGNOSTIC_GATES:
        raise GateError(f"test scoring needs --gate {'|'.join(GATES)} (or P0.4 for the proxy check)")
    if gate in GATES:
        done = [r for r in read(path) if r["split"] == "test" and r["gate"] == gate]
        if done:
            raise GateError(f"gate {gate} was already scored ({done[0]['date']}, run {done[0]['run_id']}, "
                            f"config {done[0]['decoding_config_hash']}); a gate is scored once")


def append(path, row: dict) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row)
    row.setdefault("date", datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown ledger columns: {sorted(unknown)}")
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in COLUMNS})
    return row
