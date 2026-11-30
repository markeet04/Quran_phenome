"""One OOF fold model Wk (Beat-0.7201 P1.1 + P1.2 + P0.6), on one GPU.

    python train/train_fold.py --fold K --gpu G --ckpt STAGE1_DIR --cache-root IQRA_CACHE \
        --out /kaggle/working/W{K} --work /tmp/W{K} --test-audio /tmp/test_audio.npz [--probe-steps 200]

Train: the BASE/NB8 recipe (train.RUNS["W"]) from the stage-1 checkpoint, on every Extra fold except
Fk (splits/extra_is26_oof5_v1.json, x20) + all of Iqra_train and Iqra_TTS, seed K, 8,000 steps;
checkpoints at 6000-8000 every 500 (kept in --work, outside the saved output).
Average (P1.2): avg3 = steps 7000-8000, avg5 = steps 6000-8000.
Cache (P0.6): for each of last / avg3 / avg5, float32 logits for the held-out fold Fk (out of fold)
and for the test audio (no labels), crash-isolated with eager attention as in NB16.
Saved to --out: the three checkpoints, the six caches, run_summary.json, fold_report.json.
--probe-steps: train that many steps, report step time, then run averaging and caching on 20 clips
(caches and the report are saved; no checkpoints).

Refit (Gate A members, 2026-11-30): --fold 0 --seed S trains the same recipe on ALL labelled Extra
clips of the split (no held-out fold), saves only the step-8000 checkpoint (weight averaging is
out) and caches the test audio only. Run name and cache prefix: FULL_s{S}.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="1-5: fold model Wk; 0: refit on all Extra (needs --seed)")
    ap.add_argument("--seed", type=int, help="refit seed (--fold 0 only)")
    ap.add_argument("--gpu", type=int, required=True, help="physical GPU index (the job sees only this one)")
    ap.add_argument("--ckpt", required=True, help="stage-1 checkpoint-5000 directory")
    ap.add_argument("--cache-root", required=True, help="iqra-cache folder (phoneme_vocab.json, arrow data)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--test-audio", help="npz of the test audio (iqra.safe_infer.save_audio); full runs only")
    ap.add_argument("--probe-steps", type=int)
    a = ap.parse_args(argv)
    if (a.fold == 0) != (a.seed is not None):
        ap.error("--seed goes with --fold 0 (refit) and only with it")
    if a.fold == 0 and not a.test_audio and not a.probe_steps:
        ap.error("a refit caches only the test audio: pass --test-audio")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    import shutil
    import torch
    from datasets import load_dataset, load_from_disk
    from transformers import AutoConfig, AutoFeatureExtractor
    from iqra import data, model as M, parity, posteriors, safe_infer as SI, splits_v1, train as T
    from iqra.config import Config
    from iqra.vocab import Vocab

    k, out, work = a.fold, Path(a.out), Path(a.work)
    refit = k == 0
    tag = f"FULL_s{a.seed}" if refit else f"W{k}"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_fold.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{tag} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    par = parity.verify_environment(device)
    cfg = Config()
    cfg.paths.cache_root = a.cache_root
    vocab = Vocab.load(cfg.paths.vocab)
    oof = data.load_splits(ROOT / "splits" / "extra_is26_oof5_v1.json")
    splits_v1.check_oof5(oof)
    held_out = [] if refit else list(oof["folds"][f"F{k}"])
    run = (replace(T.RUNS["W"], seed=a.seed, name=tag, save_last=1) if refit
           else replace(T.RUNS["W"], seed=k, name=tag))
    report = {"fold": k, "seed": run.seed, "refit": refit, "run": T.run_config_dict(run), "split_hash": oof["hash"], "held_out_clips": len(held_out),
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "parity": par["pass"]}

    # ---- data (as NB13) -------------------------------------------------------------------------
    fe = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    train_split = load_from_disk(cfg.paths.train_arrow)["train"]
    tts = load_from_disk(cfg.paths.tts_arrow)
    tts = tts["train"] if hasattr(tts, "keys") and "train" in tts.keys() else tts
    extra = load_dataset(cfg.datasets.extra, split="train", revision=oof["dataset_revision"],
                         token=os.environ.get("HF_TOKEN"))
    ex_ids = [str(x) for x in list(extra["id"])]
    ex_mis = dict(zip(ex_ids, [str(x) for x in list(extra["phoneme_mis"])]))
    missing = [c for c in oof["all"] if c not in ex_mis]
    assert not missing, f"{len(missing)} split clips not in Iqra_Extra_IS26 (e.g. {missing[:3]})"
    splits = ({"extra": {"oof_train": sorted(oof["all"]), "extra_dev": []}} if refit else T.oof_splits(oof, k))
    srcs = T.build_sources(run, train_split, [str(x) for x in list(train_split["phoneme_ref"])], tts,
                           [str(x) for x in list(tts["phoneme_mis"])], extra, ex_ids, ex_mis, splits)
    trained_extra = set(srcs[2].rows)
    held_rows = {ex_ids.index(c) for c in held_out}
    assert not trained_extra & held_rows, "held-out fold clips in the training mix"
    if refit:
        assert len(trained_extra) == len(oof["all"]), "a refit trains on every labelled Extra clip of the split"
    ds = T.CTCDataset(srcs, fe, vocab.tok2id, vocab.tok2id["<unk>"])
    log(f"{len(ds)} training entries ({', '.join(f'{s.name} {len(s.rows)}' for s in srcs)}); "
        + ("refit on all Extra" if refit else f"held out F{k}: {len(held_out)}"))

    # ---- train ----------------------------------------------------------------------------------
    m, info = M.load_model(a.ckpt, device)
    assert not any(info.values()), info
    report["active"] = T.configure(m, run)
    s = T.train(run, m, T.make_loader(ds, run), None, work, device, probe_steps=a.probe_steps, log=log,
                feature_extractor=fe)
    report["train"] = {key: s.get(key) for key in ("steps", "hours", "sec_per_step", "peak_mem_gb", "kept")}
    if a.probe_steps:
        report["projected_train_hours"] = round(s["sec_per_step"] * run.max_steps / 3600, 2)
        log(f"probe: {s['sec_per_step']:.3f} s/step -> {report['projected_train_hours']} h for {run.max_steps} steps")
        # exercise the averaging + caching tail on 20 clips, so a full run cannot fail there after 7 h
        for tag in ("p1", "p2"):
            m.save_pretrained(work / tag, safe_serialization=True)
            fe.save_pretrained(work / tag)
        kept = {1: str(work / "p1"), 2: str(work / "p2")}
        held_out = held_out[:20]
        if refit:
            kept = {1: str(work / "p1")}
    else:
        kept = {step: path for _, step, path in s["kept"]}
        assert sorted(kept) == T.save_steps(run), sorted(kept)
    del m
    torch.cuda.empty_cache()

    # ---- average (P1.2) -------------------------------------------------------------------------
    steps = sorted(kept)
    if refit:                             # weight averaging is out (gate_a_decisions.json)
        variants = {"last": Path(kept[steps[-1]])}
    else:
        variants = {"last": Path(kept[steps[-1]]),
                    "avg3": T.average_checkpoints([kept[x] for x in steps[-3:]], work / "avg3", fe),
                    "avg5": T.average_checkpoints([kept[x] for x in steps[-5:]], work / "avg5", fe)}
        if a.probe_steps:
            variants = {"last": variants["last"], "avg3": variants["avg3"]}

    # ---- cache (P0.6): out-of-fold Fk and test audio ----------------------------------------------
    rate = posteriors.model_frame_rate(AutoConfig.from_pretrained(variants["last"]))
    audio_sets = [("test", "test", a.test_audio)] if a.test_audio else []
    if held_out:
        row_of = {c: r for r, c in enumerate(ex_ids)}
        oof_audio = {c: data.to_16k(*data.decode_audio(extra.data.slice(row_of[c], 1).column("audio").to_pylist()[0]))
                     for c in held_out}
        oof_npz = str(work / f"oof_F{k}.npz")
        SI.save_audio(oof_audio, oof_npz)
        audio_sets = [("oof", f"F{k}", oof_npz)] + audio_sets
    report["caches"] = []
    for vname, vdir in variants.items():
        for split_tag, split, npz in audio_sets:
            name = f"{tag}_{vname}_{split_tag}"
            logits, rep = SI.run_model(name, str(vdir), npz, str(work / "infer"), gpu_index=a.gpu, attn="eager", log=log)
            entries = {cid: posteriors.make_entry(lg, vocab.id2tok, vocab.blank_id) for cid, lg in logits.items()}
            posteriors.write_cache(out / f"post_{name}.pt", entries, checkpoint=f"{tag}_{vname}", split=split,
                                   vocab_hash=vocab.hash, frame_rate=rate,
                                   extra_meta={"fold": k, "seed": run.seed, "variant": vname, "attn": "eager",
                                               "split_hash": oof["hash"]})
            report["caches"].append({"name": name, "clips": len(entries), **rep})
            log(f"cached {name}: {len(entries)} clips in {rep['minutes']} min")

    if a.probe_steps:                     # probe: report only, no checkpoints in the output
        (out / "fold_report.json").write_text(json.dumps(report, indent=1, default=str))
        log("probe done (training, averaging and caching all ran)")
        return

    # ---- keep the three checkpoints in the saved output ----------------------------------------------
    for vname, vdir in variants.items():
        dst = out / f"ckpt_{vname}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(vdir, dst)
    report["saved"] = sorted(p.name for p in out.iterdir())
    (out / "fold_report.json").write_text(json.dumps(report, indent=1, default=str))
    log("done")


if __name__ == "__main__":
    main()
