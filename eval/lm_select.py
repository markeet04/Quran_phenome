"""LM order, lambda and reference alpha from out-of-fold scores (Beat-0.7201 P1.4 / P1.5, 2026-11-30).

    python eval/lm_select.py CACHE_DIR [--stage lm|alpha|both]

No test data is read. Single fold members (variant last), each Extra clip decoded by the one fold
model that never saw it, the 3 broken-audio clips excluded, empty decodes -> canonical.

Pipeline per clip (as it will be deployed, iqra.beamlm): blank bias b = -2 (gate_a_decisions.json),
CTC prefix beam search (beam 16) with LM shallow fusion, then length matching (target: the member's
own greedy length at b, the one-member case of the fusion rule). Baseline: the same pipeline with
lambda = 0 (no LM).

Global LM, one per fold k (never sees fold k's text): interpolated modified Kneser-Ney on Iqra_train
canonical labels (phoneme_ref) + Iqra_TTS as spoken (phoneme_mis) + Extra as spoken (truth
Annotation_phn) for every clip outside fold k. Never dev or test text.

Stage lm: orders {3, 4, 5} x lambda {0.1 ... 0.6}. Pick the highest projected F1; if its paired
95% interval against lambda = 0 includes zero, use the winner's settings (3-gram, lambda = 0.2).
Stage alpha: reference LM (Witten-Bell trigram on the clip's canonical sequence) mixed in at
alpha {0, 0.1 ... 0.7}, with the chosen order and lambda. Recall guard: never more than one step past
the first alpha whose recall falls below alpha = 0's. Pick the highest projected F1; if its interval
against alpha = 0 includes zero, the value with the highest projected precision among those with
recall >= alpha = 0's.
Stage ref (2026-12-03, replaces the global LM): the global LM is dropped (every order/lambda scored at
or below no LM; declared fallback was for a null result). Reference LM alone, mixed with a uniform
background, P = alpha*P_ref + (1-alpha)/V, lambda 0.2 (declared default), alpha {0.1 ... 0.7}, against
no LM. Same recall guard (vs no LM's recall). Pick the highest projected F1 within the guard if its
interval against no LM excludes zero; otherwise no reference LM.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))

from iqra import beamlm as BL, fallback, lengthmatch as LM, posteriors, scorer, splits_v1  # noqa: E402
from iqra.decode import log_softmax  # noqa: E402
from iqra.vocab import Vocab  # noqa: E402

import oof_score as O  # noqa: E402
import rebuild_vocab  # noqa: E402
import score as S  # noqa: E402

BLANK_BIAS = -2.0
ORDERS = (3, 4, 5)
LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
DEFAULT_LM = (3, 0.2)
REF_LAMBDA = 0.2
LM_TEXT = ROOT / "data" / "lm"
OUT = ROOT / "results" / "gate_reports" / "lm_select.json"


def corpus_for_fold(k, oof, truth_all, vocab_syms):
    """Global-LM training lines for fold k (fold k's Extra text left out)."""
    held = set(oof["folds"][f"F{k}"])
    train = json.loads((LM_TEXT / "iqra_train.json").read_text(encoding="utf-8"))
    tts = json.loads((LM_TEXT / "iqra_tts.json").read_text(encoding="utf-8"))
    raw = ([r["phoneme_ref"] for r in train] + [r["phoneme_mis"] for r in tts]
           + [a for i, a in zip(truth_all["ID"], truth_all["Annotation_phn"]) if i not in held])
    lines = []
    for s in raw:
        toks = [t for t in str(s or "").split() if t in vocab_syms]
        if toks:
            lines.append(" ".join(toks))
    return lines


def metrics_of(truth, hyp):
    off = scorer.official_score(truth, hyp)
    pc = scorer.per_clip_counts(truth, hyp)
    s = pc[["TR", "FR", "FA", "TA"]].sum()
    assert (int(s["TR"]), int(s["FR"]), int(s["FA"])) == (off["TR"], off["FR"], off["FA"])
    return O.metrics(s), pc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir")
    ap.add_argument("--stage", choices=["lm", "alpha", "both", "ref"], default="both")
    a = ap.parse_args(argv)
    cdir = Path(a.cache_dir)
    vocab = Vocab.load(rebuild_vocab.ensure())
    syms = vocab.phonemes()
    oof = json.loads(O.SPLIT.read_text(encoding="utf-8"))
    splits_v1.check_oof5(oof)
    excluded = O.excluded_clips(oof["hash"])
    truth_all = S.read_csv(O.TRUTH_OOF)
    truth = truth_all[~truth_all["ID"].isin(excluded)].reset_index(drop=True)
    canon = dict(zip(truth["ID"], truth["Reference_phn"]))
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() and a.stage in ("alpha", "ref") else {}
    report.update({"rule": __doc__.strip().split("\n\n", 2)[2], "blank_bias": BLANK_BIAS, "test_read": False})

    # settings: (order, lambda, alpha); lambda 0 = baseline (no LM)
    if a.stage in ("lm", "both"):
        settings = [(0, 0.0, 0.0)] + [(o, l, 0.0) for o in ORDERS for l in LAMBDAS]
    elif a.stage == "ref":
        settings = [(0, 0.0, 0.0)] + [(-1, REF_LAMBDA, x) for x in ALPHAS[1:]]   # order -1 = uniform background
    else:
        o, l = report["lm_choice"]["order"], report["lm_choice"]["lambda"]
        settings = [(o, l, x) for x in ALPHAS]
    hyps = {s: [] for s in settings}
    t0 = time.time()
    for k in range(1, O.K + 1):
        meta, clips = posteriors.read_cache(cdir / f"post_W{k}_last_oof.pt")
        assert meta["vocab_hash"] == vocab.hash and meta["split_hash"] == oof["hash"] and meta["split"] == f"F{k}"
        lps = {c: log_softmax(posteriors.logits_of(e)) for c, e in clips.items() if c not in excluded}
        del clips
        targets = {c: LM.greedy_length(lp, BLANK_BIAS, vocab.blank_id, vocab.id2tok) for c, lp in lps.items()}
        lines = corpus_for_fold(k, oof, truth_all, syms)
        for order in sorted({s[0] for s in settings}):
            glob = (BL.KneserNey(order).train(lines) if order > 0
                    else BL.UniformLM(len(syms) + 1) if order < 0 else None)
            for s in [s for s in settings if s[0] == order]:
                _, lam, alpha = s
                for c, lp in lps.items():
                    lm = None
                    if glob is not None:
                        ref = BL.WittenBellRef(canon[c], glob.V) if alpha > 0 else None
                        lm = BL.MixedLM(glob, ref, alpha)
                    toks, _ = BL.decode_matched(lp, vocab.id2tok, vocab.blank_id, targets[c], BLANK_BIAS, lm, lam)
                    hyps[s].append({"ID": c, "Prediction": " ".join(toks)})
            del glob
        print(f"fold {k} done ({len(lps)} clips, {len(lines)} LM lines) {time.time() - t0:.0f}s", flush=True)

    rows, counts = {}, {}
    for s in settings:
        hyp, fb = fallback.apply(pd.DataFrame(hyps[s]), canon)
        m, pc = metrics_of(truth, hyp)
        rows[s], counts[s] = {**m, "fallback_clips": fb}, pc
    clusters = canon
    key = lambda s: f"order{s[0]}_lam{s[1]:.1f}_alpha{s[2]:.1f}"

    if a.stage in ("lm", "both"):
        base = (0, 0.0, 0.0)
        gains = {s: scorer.paired_bootstrap_gain(counts[base], counts[s], clusters, 2000, 0.95, 13, "f1_proj", O.PI)
                 for s in settings if s != base}
        best = max(gains, key=lambda s: rows[s]["F1_proj"])
        if gains[best]["gain"] > 0 and gains[best]["excludes_zero"]:
            choice, why = best, "highest OOF projected F1; interval vs no LM excludes zero"
        else:
            choice = (DEFAULT_LM[0], DEFAULT_LM[1], 0.0)
            why = (f"best (order {best[0]}, lambda {best[1]}) does not beat no LM with an interval excluding zero; "
                   f"winner's settings used (3-gram, lambda 0.2)")
        report["lm"] = {key(s): rows[s] for s in settings}
        report["lm_vs_none"] = {key(s): g for s, g in gains.items()}
        report["lm_choice"] = {"order": choice[0], "lambda": choice[1], "reason": why}
        print(pd.DataFrame({key(s): rows[s] for s in settings}).T[["P", "R", "F1", "P_proj", "F1_proj"]]
              .to_string(float_format=lambda x: f"{x:.4f}"))
        for s, g in gains.items():
            print(f"  {key(s)} vs none: {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]{' *' if g['excludes_zero'] else ''}")
        print(f"LM choice: order {choice[0]}, lambda {choice[1]} - {why}")
    elif a.stage == "ref":
        base = settings[0]
        base_r = rows[base]["R"]
        gains = {s: scorer.paired_bootstrap_gain(counts[base], counts[s], clusters, 2000, 0.95, 13, "f1_proj", O.PI)
                 for s in settings[1:]}
        allowed, guard = [], None
        for s in settings[1:]:
            if guard is not None and ALPHAS.index(s[2]) > ALPHAS.index(guard) + 1:
                break
            allowed.append(s)
            if guard is None and rows[s]["R"] < base_r:
                guard = s[2]
        best = max(allowed, key=lambda s: rows[s]["F1_proj"])
        if gains[best]["gain"] > 0 and gains[best]["excludes_zero"]:
            choice, why = best, "highest OOF projected F1 within the recall guard; interval vs no LM excludes zero"
        else:
            choice, why = base, (f"best within the guard (alpha {best[2]}) does not beat no LM with an interval "
                                 f"excluding zero; no reference LM")
        report["ref"] = {key(s): rows[s] for s in settings}
        report["ref_vs_none"] = {key(s): g for s, g in gains.items()}
        report["ref_choice"] = {"use_reference_lm": choice != base, "alpha": choice[2],
                                "lambda": choice[1], "reason": why, "recall_guard_alpha": guard}
        report["global_lm"] = {"used": False, "departure": "declared fallback was 3-gram lambda 0.2 under a null; "
                               "observed effect non-positive across all settings; dropped (2026-12-03)"}
        print(pd.DataFrame({key(s): rows[s] for s in settings}).T[["P", "R", "F1", "P_proj", "F1_proj"]]
              .to_string(float_format=lambda x: f"{x:.4f}"))
        for s, g in gains.items():
            print(f"  {key(s)} vs none: {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]{' *' if g['excludes_zero'] else ''}")
        print(f"reference LM choice: {report['ref_choice']}")
    else:
        base = settings[0]
        base_r = rows[base]["R"]
        gains = {s: scorer.paired_bootstrap_gain(counts[base], counts[s], clusters, 2000, 0.95, 13, m, O.PI)
                 for s in settings[1:] for m in ("f1_proj",)}
        allowed, guard = [base], None
        for s in settings[1:]:
            if guard is not None and ALPHAS.index(s[2]) > ALPHAS.index(guard) + 1:
                break
            allowed.append(s)
            if guard is None and rows[s]["R"] < base_r:
                guard = s[2]
        best = max(allowed, key=lambda s: rows[s]["F1_proj"])
        if best != base and gains[best]["gain"] > 0 and gains[best]["excludes_zero"]:
            choice, why = best, "highest OOF projected F1 within the recall guard; interval vs alpha 0 excludes zero"
        else:
            ok = [s for s in allowed if rows[s]["R"] >= base_r]
            choice = max(ok, key=lambda s: rows[s]["P_proj"])
            why = ("no alpha beats alpha 0 with an interval excluding zero; highest projected precision among "
                   "values with recall >= alpha 0's")
        report["alpha"] = {key(s): rows[s] for s in settings}
        report["alpha_vs_0"] = {key(s): g for s, g in gains.items()}
        report["alpha_choice"] = {"alpha": choice[2], "reason": why, "recall_guard_alpha": guard}
        print(pd.DataFrame({key(s): rows[s] for s in settings}).T[["P", "R", "F1", "P_proj", "F1_proj"]]
              .to_string(float_format=lambda x: f"{x:.4f}"))
        for s, g in gains.items():
            print(f"  {key(s)} vs alpha 0: {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}]{' *' if g['excludes_zero'] else ''}")
        print(f"alpha choice: {choice[2]} - {why}")
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"wrote {OUT}")
    if a.stage == "both":
        main([a.cache_dir, "--stage", "alpha"])


if __name__ == "__main__":
    main()
