"""Gate A: decode test with the frozen config, then score it once (Beat-0.7201 protocol).

    python eval/gate_a.py CACHE_DIR [--config configs/gateA.yaml] [--decode-only]

Every knob comes from the config file, whose hash goes into the ledger. Per clip:
  1. members' log-posteriors (the config's caches; checkpoint, seed, vocab hash and clip set checked);
  2. equal-weight fusion (mean of member probabilities per frame);
  3. decoder: greedy, or CTC prefix beam search with the reference LM if the config enables it;
  4. length matching LAST: the fused decode's blank bias is moved per clip so its length equals the
     median of the members' greedy lengths at the frozen blank bias;
  5. empty decode -> the clip's canonical sequence (count logged).
Only the ID and Reference_phn columns of the test key are read for decoding (the canonical sequence is
an input of the task); the annotation is read only by eval/score.py, which refuses a second Gate A.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import beamlm as BL, fallback, lengthmatch as LM, posteriors  # noqa: E402
from iqra.decode import ensemble_log_posteriors, log_softmax  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import oof_score as O  # noqa: E402
import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402


def load_members(cdir, cfg, vocab):
    lps, ids = [], None
    for m in cfg["members"]:
        meta, clips = posteriors.read_cache(cdir / m["cache"])
        got = (meta["checkpoint"], int(meta.get("seed", -1)), meta["split"], meta["vocab_hash"])
        want = (m["checkpoint"], int(m["seed"]), "test", cfg["vocab_hash"])
        if got != want or vocab.hash != cfg["vocab_hash"]:
            raise AssertionError(f"{m['cache']}: meta {got} != config {want}")
        ids = ids or set(clips)
        if set(clips) != ids:
            raise AssertionError(f"{m['cache']}: clip set differs")
        lps.append({c: log_softmax(posteriors.logits_of(e)) for c, e in clips.items()})
    if len(ids) != cfg["test_clips"]:
        raise AssertionError(f"{len(ids)} clips, config says {cfg['test_clips']}")
    return lps, sorted(ids)


def decode(lps, ids, cfg, vocab, canon):
    b = float(cfg["blank_bias"])
    ref = cfg["reference_lm"]
    rows, lens = [], []
    for n, c in enumerate(ids):
        members = [m[c] for m in lps]
        fused = ensemble_log_posteriors(members)
        if ref["enabled"]:
            mlens = [LM.greedy_length(m, b, vocab.blank_id, vocab.id2tok) for m in members]
            target = LM.target_length(mlens)
            lm = BL.MixedLM(BL.UniformLM(len(vocab.phonemes()) + 1),
                            BL.WittenBellRef(canon[c], len(vocab.phonemes()) + 1, ref["order"]), ref["alpha"])
            toks, used = BL.decode_matched(fused, vocab.id2tok, vocab.blank_id, target, b, lm, ref["lambda"],
                                           beam=cfg["decoder"]["beam"])
        else:
            toks, used, target, mlens = LM.greedy_matched(fused, members, b, vocab.blank_id, vocab.id2tok)
        rows.append({"ID": c, "Prediction": " ".join(toks)})
        lens.append((len(toks), target, mlens, used))
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(ids)} decoded", flush=True)
    hyp, fb = fallback.apply(pd.DataFrame(rows), canon)
    summ = LM.summary(lens, [len(canon[c].split()) for c in ids])
    return hyp, fb, summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir")
    ap.add_argument("--config", default=str(ROOT / "configs" / "gateA.yaml"))
    ap.add_argument("--decode-only", action="store_true", help="write the hypotheses and lengths; no scoring")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    vocab = Vocab.load(rebuild_vocab.ensure())
    canon = O.test_canonical()
    t0 = time.time()
    lps, ids = load_members(Path(a.cache_dir), cfg, vocab)
    hyp, fb, summ = decode(lps, ids, cfg, vocab, canon)
    secs = time.time() - t0
    out = ROOT / "results" / "hyps"
    out.mkdir(parents=True, exist_ok=True)
    hp = out / f"{cfg['run_id']}_test.csv"
    hyp.to_csv(hp, index=False)
    print(json.dumps({"fallback_clips": len(fb), "fallback_ids": fb, "lengths": summ, "decode_seconds": round(secs)}, indent=1))
    if a.decode_only:
        return
    notes = (f"Gate A, frozen config {Path(a.config).name}; {LM.note(summ)}; {fallback.note(fb)}"
             f"; global LM dropped (declared fallback 3-gram lambda 0.2 was for a null; observed effect non-positive)")
    r = S.score(hp, "test", gate="A", config=a.config, run_id=cfg["run_id"],
                members="+".join(m["checkpoint"] for m in cfg["members"]), infer_seconds=f"{secs:.0f}", notes=notes)
    o = r["official"]
    print(f"GATE A  P {o['precision']:.4f}  R {o['recall']:.4f}  F1 {o['f1']:.4f}  (target to beat: 0.7201)")


if __name__ == "__main__":
    main()
