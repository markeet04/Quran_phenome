"""Phase 2 pilot: one XLS-R + TCN fold model (X1), trained on fold 1's split, on one GPU.

    python train/train_xlsr.py --fold 1 --gpu 0 --cache-root IQRA_CACHE --out /kaggle/working/X1 \
        --work /tmp/X1 [--probe-steps 200]

Recipe (iqra.xlsr): facebook/wav2vec2-xls-r-300m (CNN feature encoder frozen) fine-tuned at lr 1e-5,
learnable softmax layer sum + causal dilated TCN head at lr 1e-4; CTC (blank <pad>, mean, zero_infinity);
fp16 autocast + GradScaler; AdamW (0.9/0.999, eps 1e-8, no weight decay), grad clip 1.0; batch 8 x 2;
8,000 steps; linear warmup 500 then cosine to 0 (the head starts from random); gradient checkpointing.
SpecAugment and layerdrop: the XLS-R checkpoint's own config defaults (logged).
Data: our mix exactly as W1's: all Iqra_train (phoneme_ref) + all Iqra_TTS (phoneme_mis) + Extra
folds except F1 x20 (phoneme_mis), shuffled without replacement, seed 1. No dev evaluation.
After training: the step-8000 model is saved, and float32 logits for the 270 held-out F1 clips are
cached (fp32, one clip at a time) as post_X1_last_oof.pt (frame rate 50 Hz). No test audio.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ENC_LR, HEAD_LR = 1e-5, 1e-4
WARMUP, MAX_STEPS, BATCH, ACCUM, CLIP = 500, 8000, 8, 2, 1.0
HOURS_BUDGET = 10.5                       # Kaggle session 12 h; caching and setup need the rest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--probe-steps", type=int)
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    import numpy as np
    import pandas as pd
    import torch
    from datasets import load_dataset, load_from_disk
    from transformers import Wav2Vec2FeatureExtractor
    from iqra import data, posteriors, splits_v1, train as T
    from iqra.config import Config
    from iqra.vocab import Vocab
    from iqra.xlsr import ENCODER, XLSRTCN

    k, out, work = a.fold, Path(a.out), Path(a.work)
    tag = f"X{k}"
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_xlsr.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{tag} {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(k)
    np.random.seed(k)
    cfg = Config()
    cfg.paths.cache_root = a.cache_root
    vocab = Vocab.load(cfg.paths.vocab)
    oof = data.load_splits(ROOT / "splits" / "extra_is26_oof5_v1.json")
    splits_v1.check_oof5(oof)
    held_out = list(oof["folds"][f"F{k}"])
    run = T.RUNS["W"]                                   # data recipe only (Extra x20, sources, labels)
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16_000, padding_value=0.0,
                                  do_normalize=True, return_attention_mask=True)

    # ---- data: W1's mix ---------------------------------------------------------------------------
    train_split = load_from_disk(cfg.paths.train_arrow)["train"]
    tts = load_from_disk(cfg.paths.tts_arrow)
    tts = tts["train"] if hasattr(tts, "keys") and "train" in tts.keys() else tts
    extra = load_dataset(cfg.datasets.extra, split="train", revision=oof["dataset_revision"],
                         token=os.environ.get("HF_TOKEN"))
    ex_ids = [str(x) for x in list(extra["id"])]
    ex_mis = dict(zip(ex_ids, [str(x) for x in list(extra["phoneme_mis"])]))
    srcs = T.build_sources(run, train_split, [str(x) for x in list(train_split["phoneme_ref"])], tts,
                           [str(x) for x in list(tts["phoneme_mis"])], extra, ex_ids, ex_mis, T.oof_splits(oof, k))
    held_rows = {ex_ids.index(c) for c in held_out}
    assert not set(srcs[2].rows) & held_rows, "held-out clips in the training mix"

    class WaveDataset(T.CTCDataset):
        def __getitem__(self, i):
            s, j = self.index[i]
            src = self.sources[s]
            cell = src.ds.data.slice(src.rows[j], 1).column("audio").to_pylist()[0]
            audio = data.to_16k(*data.decode_audio(cell))
            labels = [self.tok2id.get(t, self.unk) for t in str(src.labels[j]).split()]
            return {"audio": audio, "labels": labels}

    def collate(items):
        b = fe([it["audio"] for it in items], sampling_rate=16_000, padding=True, return_tensors="pt",
               return_attention_mask=True)
        n = max(1, max(len(it["labels"]) for it in items))
        labels = torch.full((len(items), n), -100, dtype=torch.long)
        for r, it in enumerate(items):
            if it["labels"]:
                labels[r, :len(it["labels"])] = torch.tensor(it["labels"])
        return {"input_values": b["input_values"], "attention_mask": b["attention_mask"], "labels": labels}

    ds = WaveDataset(srcs, fe, vocab.tok2id, vocab.tok2id["<unk>"])
    g = torch.Generator().manual_seed(k)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, sampler=torch.utils.data.RandomSampler(ds, generator=g),
                                         collate_fn=collate, num_workers=2, drop_last=True, persistent_workers=True)
    log(f"{len(ds)} training entries ({', '.join(f'{s.name} {len(s.rows)}' for s in srcs)}); held out F{k}: {len(held_out)}")

    # ---- model ----------------------------------------------------------------------------------------
    model = XLSRTCN.from_encoder(ENCODER, len(vocab.id2tok), vocab.blank_id).to(device)
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    c = model.encoder.config
    report = {"fold": k, "seed": k, "encoder": ENCODER, "enc_lr": ENC_LR, "head_lr": HEAD_LR, "warmup": WARMUP,
              "max_steps": MAX_STEPS, "batch": f"{BATCH}x{ACCUM}", "fp16": True, "head": model.head_cfg,
              "encoder_config": {x: getattr(c, x, None) for x in ("apply_spec_augment", "mask_time_prob",
                                 "mask_time_length", "mask_feature_prob", "layerdrop", "hidden_dropout",
                                 "attention_dropout", "activation_dropout", "feat_proj_dropout")},
              "split_hash": oof["hash"], "held_out_clips": len(held_out),
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    log(f"config: {json.dumps(report)}")
    groups = model.param_groups(ENC_LR, HEAD_LR)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    base = [x["lr"] for x in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    params = [p for x in groups for p in x["params"]]

    # ---- train --------------------------------------------------------------------------------------
    total = a.probe_steps or MAX_STEPS
    batches = T.forever(loader)
    rows, t0, tw = [], time.time(), time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, total + 1):
        f = T.cosine_factor(step - 1, WARMUP, MAX_STEPS)
        for grp, lr0 in zip(opt.param_groups, base):
            grp["lr"] = lr0 * f
        loss_sum = 0.0
        for _ in range(ACCUM):
            b = {kk: v.to(device) for kk, v in next(batches).items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                _, loss = model(b["input_values"], b["attention_mask"], b["labels"])
            scaler.scale(loss / ACCUM).backward()
            loss_sum += float(loss) / ACCUM
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == total:
            dt = (time.time() - tw) / (50 if step % 50 == 0 else step % 50)
            tw = time.time()
            mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            w = model.layer_weights().detach().cpu().numpy()
            rows.append({"step": step, "ctc": round(loss_sum, 4), "grad_norm": round(gn, 3),
                         "lr_enc": opt.param_groups[0]["lr"], "sec_per_step": round(dt, 3), "peak_mem_gb": round(mem, 2),
                         "top_layers": [int(i) for i in np.argsort(w)[::-1][:3]]})
            log(f"step {step}/{total} | ctc {loss_sum:.4f} | grad {gn:.2f} | lr {opt.param_groups[0]['lr']:.2e}/"
                f"{opt.param_groups[1]['lr']:.2e} | {dt:.2f} s/step | peak {mem:.1f} GB | top layers {rows[-1]['top_layers']}")
            pd.DataFrame(rows).to_csv(out / "train_log.csv", index=False)
        if not a.probe_steps and step == 200:
            proj = (time.time() - t0) / step * MAX_STEPS / 3600
            log(f"projection at step 200: {proj:.1f} h for {MAX_STEPS} steps")
            if proj > HOURS_BUDGET:
                raise RuntimeError(f"projected {proj:.1f} h > {HOURS_BUDGET} h: stop and re-plan")
    report["train"] = {"steps": total, "hours": round((time.time() - t0) / 3600, 3),
                       "sec_per_step": round((time.time() - t0) / total, 3),
                       "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
                       "layer_weights": [round(float(x), 4) for x in model.layer_weights().detach().cpu()]}
    if a.probe_steps:
        report["projected_train_hours"] = round(report["train"]["sec_per_step"] * MAX_STEPS / 3600, 2)
        log(f"probe: {report['train']['sec_per_step']} s/step -> {report['projected_train_hours']} h")
        held_out = held_out[:20]
    else:
        model.save(out / "model")

    # ---- cache the held-out fold (fp32, one clip at a time) ---------------------------------------------
    model.eval()
    row_of = {c_: r for r, c_ in enumerate(ex_ids)}
    entries, t1 = {}, time.time()
    with torch.no_grad():
        for cid in held_out:
            audio = data.to_16k(*data.decode_audio(extra.data.slice(row_of[cid], 1).column("audio").to_pylist()[0]))
            x = fe(audio, sampling_rate=16_000, return_tensors="pt", return_attention_mask=True)
            logits, _ = model(x["input_values"].to(device), x["attention_mask"].to(device))
            entries[cid] = posteriors.make_entry(logits[0].float().cpu().numpy(), vocab.id2tok, vocab.blank_id)
    name = f"{tag}_last_oof"
    posteriors.write_cache(out / f"post_{name}.pt", entries, checkpoint=f"{tag}_last", split=f"F{k}",
                           vocab_hash=vocab.hash, frame_rate=50.0,
                           extra_meta={"fold": k, "seed": k, "variant": "last", "family": "xlsr300m_tcn",
                                       "split_hash": oof["hash"]})
    report["cache"] = {"name": name, "clips": len(entries), "minutes": round((time.time() - t1) / 60, 2),
                       "mean_frames": float(np.mean([e["logits"].shape[0] for e in entries.values()])),
                       "mean_greedy_tokens": float(np.mean([len(e["tokens"]) for e in entries.values()]))}
    log(f"cached {name}: {report['cache']}")
    (out / "xlsr_report.json").write_text(json.dumps(report, indent=1, default=str))
    log("done")


if __name__ == "__main__":
    main()
