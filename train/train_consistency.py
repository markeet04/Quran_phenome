"""Consistency-regularised member (pilot C1 or a Gate B refit), on one GPU (+ optionally a teacher GPU).

    python train/train_consistency.py --fold 1 --gpu 0 [--teacher-gpu 1] --ckpt STAGE1_DIR --cache-root IQRA_CACHE \
        --out /kaggle/working/C1 --work /tmp/C1 [--resume PREVIOUS/C1/resume] [--session-hours 11]
    python train/train_consistency.py --fold 0 --seed 101 --gpu 0 ... --test-audio /tmp/test_audio.npz

Rule and recipe: results/gate_reports/pilot_consistency_rule.json; training: iqra.consistency.
Data exactly as train_fold.py (W1: every Extra fold except Fk x20 + Iqra_train + Iqra_TTS, seed k; a refit
trains on every labelled Extra clip, seed S). Member = the student at step 8,000.

Sessions: if the session budget would run out before step 8,000, the full training state is saved to
OUT/resume and the script exits with code 3 (PAUSED). Attach that output in a new session and pass it as
--resume. After step 8,000: caches float32 logits (eager attention, crash-isolated) for the held-out fold
(fold runs: post_C{k}_last_oof.pt) and the test audio when given (post_CFULL_s{S}_last_test.pt). No labels
of dev or test are read here.
"""
import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PAUSED = 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, help="1-5: fold model Ck; 0: refit on all Extra (needs --seed)")
    ap.add_argument("--seed", type=int, help="refit seed (--fold 0 only)")
    ap.add_argument("--gpu", type=int, required=True, help="physical GPU index of the student")
    ap.add_argument("--teacher-gpu", type=int, help="physical GPU index of the EMA teacher (default: the student's)")
    ap.add_argument("--ckpt", required=True, help="stage-1 checkpoint-5000 directory")
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--test-audio", help="npz of the test audio (refits)")
    ap.add_argument("--resume", help="a previous session's OUT/resume directory")
    ap.add_argument("--session-hours", type=float, default=11.0, help="pause before this much wall time")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--probe-steps", type=int)
    a = ap.parse_args(argv)
    if (a.fold == 0) != (a.seed is not None):
        ap.error("--seed goes with --fold 0 (refit) and only with it")
    if a.fold == 0 and not a.test_audio and not a.probe_steps:
        ap.error("a refit caches only the test audio: pass --test-audio")
    two = a.teacher_gpu is not None and a.teacher_gpu != a.gpu
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{a.gpu},{a.teacher_gpu}" if two else str(a.gpu)

    import torch
    from datasets import load_dataset, load_from_disk
    from transformers import AutoConfig, AutoFeatureExtractor
    from iqra import consistency as C, data, model as M, parity, posteriors, safe_infer as SI, splits_v1, train as T
    from iqra.config import Config
    from iqra.vocab import Vocab

    k, out, work = a.fold, Path(a.out), Path(a.work)
    refit = k == 0
    tag = f"CFULL_s{a.seed}" if refit else f"C{k}"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_consistency.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{tag} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    cuda = torch.cuda.is_available()
    device = "cuda:0" if cuda else "cpu"
    teacher_device = ("cuda:1" if two else "cuda:0") if cuda else "cpu"
    par = parity.verify_environment("cuda" if cuda else "cpu")
    cfg = Config()
    cfg.paths.cache_root = a.cache_root
    vocab = Vocab.load(cfg.paths.vocab)
    oof = data.load_splits(ROOT / "splits" / "extra_is26_oof5_v1.json")
    splits_v1.check_oof5(oof)
    held_out = [] if refit else list(oof["folds"][f"F{k}"])
    seed = a.seed if refit else k
    run = replace(T.RUNS["W"], seed=seed, name=tag, adapter_layerdrop_fix=True)
    cc = C.ConsistencyConfig(micro_batch=a.micro_batch)
    rule = json.loads((ROOT / "results" / "gate_reports" / "pilot_consistency_rule.json").read_text(encoding="utf-8"))
    assert (cc.beta, cc.gamma, cc.ema_decay, cc.distill_start) == (
        rule["loss"]["beta"], rule["loss"]["gamma"], rule["loss"]["ema_decay"], rule["loss"]["distillation_starts_at_step"])
    report = {"tag": tag, "fold": k, "seed": seed, "refit": refit, "run": T.run_config_dict(run),
              "consistency": C.asdict(cc), "split_hash": oof["hash"], "held_out_clips": len(held_out),
              "device": torch.cuda.get_device_name(0) if cuda else "cpu",
              "teacher_device": torch.cuda.get_device_name(1) if two else "same GPU", "parity": par["pass"],
              "resumed_from": a.resume}

    # ---- data (exactly as train_fold.py) ------------------------------------------------------------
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
    ds = C.PairDataset(srcs, fe, vocab.tok2id, vocab.tok2id["<unk>"], cc, seed=run.seed)
    log(f"{len(ds)} training entries ({', '.join(f'{s.name} {len(s.rows)}' for s in srcs)}); "
        + ("refit on all Extra" if refit else f"held out F{k}: {len(held_out)}")
        + f"; teacher on {'its own GPU' if two else 'the student GPU'}")

    # ---- train ----------------------------------------------------------------------------------------
    m, info = M.load_model(a.ckpt, "cpu")
    assert not any(info.values()), info
    report["active"] = T.configure(m, run)
    assert report["active"]["adapter_layerdrop"] == 0.0 and not report["active"]["apply_spec_augment"]
    s = C.train(run, cc, m, ds, work, device, teacher_device, resume=a.resume, pause_dir=out / "resume",
                session_hours=a.session_hours, probe_steps=a.probe_steps, num_workers=a.workers, log=log,
                feature_extractor=fe)
    report["train"] = {key: s.get(key) for key in ("paused", "step", "steps", "resumed_from", "train_hours",
                                                    "sec_per_step", "peak_mem_gb", "micro_batch", "oom_events")}
    if os.path.exists(work / "train_log.csv"):
        shutil.copy2(work / "train_log.csv", out / f"train_log_from{s.get('resumed_from', 0) or 0}.csv")
    if s["paused"]:
        (out / "c_report.json").write_text(json.dumps(report, indent=1, default=str))
        log(f"PAUSED at step {s['step']}: save this version, attach its output in a new session, resume from "
            f"{tag}/resume")
        sys.exit(PAUSED)
    if a.probe_steps:                    # exercise the caching tail on 20 clips with the probe's weights
        report["projected_train_hours"] = round(s["sec_per_step"] * run.max_steps / 3600, 2)
        log(f"probe: {s['sec_per_step']:.3f} s/step -> {report['projected_train_hours']} h for {run.max_steps} steps")
        ckpt = work / "probe_ckpt"
        held_out = held_out[:20]
        m.save_pretrained(ckpt, safe_serialization=True)
        fe.save_pretrained(ckpt)
    else:
        ckpt = Path(s["checkpoint"])
    del m
    torch.cuda.empty_cache()

    # ---- cache: held-out fold and/or test audio ---------------------------------------------------------
    rate = posteriors.model_frame_rate(AutoConfig.from_pretrained(ckpt))
    audio_sets = [("test", "test", a.test_audio)] if a.test_audio else []
    if held_out:
        row_of = {c: r for r, c in enumerate(ex_ids)}
        oof_audio = {c: data.to_16k(*data.decode_audio(extra.data.slice(row_of[c], 1).column("audio").to_pylist()[0]))
                     for c in held_out}
        oof_npz = str(work / f"oof_F{k}.npz")
        SI.save_audio(oof_audio, oof_npz)
        audio_sets = [("oof", f"F{k}", oof_npz)] + audio_sets
    report["caches"] = []
    for split_tag, split, npz in audio_sets:
        name = f"{tag}_last_{split_tag}"
        logits, rep = SI.run_model(name, str(ckpt), npz, str(work / "infer"), gpu_index=a.gpu, attn="eager", log=log)
        entries = {cid: posteriors.make_entry(lg, vocab.id2tok, vocab.blank_id) for cid, lg in logits.items()}
        posteriors.write_cache(out / f"post_{name}.pt", entries, checkpoint=f"{tag}_last", split=split,
                               vocab_hash=vocab.hash, frame_rate=rate,
                               extra_meta={"fold": k, "seed": seed, "variant": "last", "attn": "eager",
                                           "split_hash": oof["hash"], "recipe": "consistency C1"})
        report["caches"].append({"name": name, "clips": len(entries), **rep})
        log(f"cached {name}: {len(entries)} clips in {rep['minutes']} min")

    if not a.probe_steps:
        dst = out / "ckpt_last"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ckpt, dst)
        shutil.rmtree(out / "resume", ignore_errors=True)
    report["saved"] = sorted(p.name for p in out.iterdir())
    (out / "c_report.json").write_text(json.dumps(report, indent=1, default=str))
    log("probe done (training and caching ran)" if a.probe_steps else "done")


if __name__ == "__main__":
    main()
