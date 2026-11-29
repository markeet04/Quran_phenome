"""Hypothesis CSV from a posterior cache (Beat-0.7201 spec P0.6 / P0.4).

    python infer/greedy_from_cache.py post_BASE_extra_dev.pt OUT.csv [--ids splits/extra_is26_v1.json:dev]

Reads an NB14-format cache (iqra.posteriors: float32 logits per clip + greedy tokens) and
writes ID,Prediction from a fresh greedy decode of the stored logits. The stored greedy
tokens must agree (a cache that decodes differently from how it was written is refused).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iqra import posteriors  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402


def hyps(cache_path, vocab_path, ids=None) -> pd.DataFrame:
    meta, clips = posteriors.read_cache(cache_path)
    vocab = Vocab.load(vocab_path)
    if meta["vocab_hash"] != vocab.hash:
        raise AssertionError(f"cache vocab {meta['vocab_hash']} != {vocab_path} ({vocab.hash})")
    want = list(clips) if ids is None else list(ids)
    missing = [i for i in want if i not in clips]
    if missing:
        raise AssertionError(f"{len(missing)} clips not in the cache (e.g. {missing[:3]})")
    rows = []
    for cid in want:
        toks, _ = posteriors.decode_entry(clips[cid], vocab.id2tok, vocab.blank_id)
        if toks != list(clips[cid]["tokens"]):
            raise AssertionError(f"{cid}: greedy decode differs from the cached tokens")
        rows.append({"ID": cid, "Prediction": " ".join(toks)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("--vocab", default=str(ROOT / "data" / "phoneme_vocab.json"))
    ap.add_argument("--ids", help="SPLIT.json:key, e.g. splits/extra_is26_v1.json:dev (default: every cached clip)")
    a = ap.parse_args(argv)
    ids = None
    if a.ids:
        path, key = a.ids.rsplit(":", 1)
        ids = json.loads(Path(path).read_text(encoding="utf-8"))[key]
    df = hyps(a.cache, a.vocab, ids)
    empty = int((df["Prediction"].str.strip() == "").sum())
    df.to_csv(a.out, index=False)
    print(f"{len(df)} hypotheses -> {a.out}" + (f" ({empty} empty: the scorer rejects these)" if empty else ""))


if __name__ == "__main__":
    main()
