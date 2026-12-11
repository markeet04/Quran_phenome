"""Consistency-regularised stage-2 training: pilot C1 and its refits.

Declared in results/gate_reports/pilot_consistency_rule.json (committed before this code). W1's recipe
(train.RUNS["W"]: lr 5e-5 cosine, 200 warmup, AdamW, clip 1.0, fp16, 8,000 steps, the same data mix and
order) plus, per clip:

    loss = CTC(v1) + CTC(v2) + beta * symKL(v1, v2) + gamma * T^2 * KL(teacher_T || student_v1_T)

v1 and v2 are two independently perturbed views of the clip (gain, additive noise, feature masks; all
length-preserving, so their frames align); the teacher is an fp32 EMA copy of the student, run in eval mode
on the clean features. The adapter's layerdrop is off (decision 33): otherwise a pass can skip the adapter
and come out at twice the frame rate, and the views would not align.

The run can pause at a 500-step boundary (saving model, optimiser, scaler, teacher, step and RNG) and resume
in a new session on the same trajectory: the data order is a pure function of (seed, step) and every view's
perturbation a pure function of (seed, sample position).
"""
import copy
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .losses import real_frame_mask, symmetric_kl
from .train import CTCDataset, cosine_factor


@dataclass
class ConsistencyConfig:
    beta: float = 1.0
    gamma: float = 0.5
    distill_start: int = 1000           # gamma applies from this step on
    temperature: float = 2.0
    ema_decay: float = 0.999
    gain_db: float = 6.0                # gain uniform in [-gain_db, +gain_db]
    snr_low: float = 15.0
    snr_high: float = 30.0
    time_mask_prob: float = 0.05
    time_mask_len: int = 10
    freq_masks: int = 2
    freq_mask_max: int = 8
    mel_bins: int = 80
    loader_batch: int = 8               # W1: batch 8 x 2 accumulation
    loader_batches_per_step: int = 2
    micro_batch: int = 4                # memory only; halves on out-of-memory
    resume_every: int = 500
    reserve_hours: float = 1.0          # kept free at the end of a session for caching


# --------------------------------------------------------------------------- views
def perturb_audio(x, rng, cc: ConsistencyConfig):
    """Gain uniform in +-gain_db dB, then white Gaussian noise at an SNR uniform in [snr_low, snr_high]
    dB of the clip's own power. Same length as x."""
    x = np.asarray(x, dtype=np.float64)
    gain = 10.0 ** (rng.uniform(-cc.gain_db, cc.gain_db) / 20.0)
    snr = rng.uniform(cc.snr_low, cc.snr_high)
    power = float(np.mean(x ** 2)) if len(x) else 0.0
    noise = rng.standard_normal(len(x)) * math.sqrt(power / 10.0 ** (snr / 10.0)) if power > 0 else 0.0
    return (gain * (x + noise)).astype(np.float32)


def mask_features(f, rng, cc: ConsistencyConfig):
    """SpecAugment-style masks on normalised w2v-BERT features [T, D] (D = stacked copies of mel_bins):
    floor(p*T/L + u) time masks of L frames, and freq_masks bands of width 0..freq_mask_max mel bins,
    each applied to every stacked copy. Masked values -> 0 (the per-bin mean after normalisation)."""
    f = np.array(f, dtype=np.float32, copy=True)
    T, D = f.shape
    if D % cc.mel_bins:
        raise ValueError(f"feature dim {D} is not a multiple of {cc.mel_bins} mel bins")
    L = cc.time_mask_len
    n = int(math.floor(cc.time_mask_prob * T / L + rng.uniform()))
    for _ in range(n):
        s = int(rng.integers(0, max(1, T - L + 1)))
        f[s:s + L] = 0.0
    for _ in range(cc.freq_masks):
        w = int(rng.integers(0, cc.freq_mask_max + 1))
        b0 = int(rng.integers(0, cc.mel_bins - w + 1))
        for h in range(D // cc.mel_bins):
            f[:, h * cc.mel_bins + b0: h * cc.mel_bins + b0 + w] = 0.0
    return f


class PairDataset(CTCDataset):
    """CTCDataset whose items are keyed (row, sample position) and carry the clean features plus two
    perturbed views. The perturbation RNG is seeded by (seed, position): resumable and worker-independent."""

    def __init__(self, sources, feature_extractor, tok2id, unk_id, cc: ConsistencyConfig, seed: int):
        super().__init__(sources, feature_extractor, tok2id, unk_id)
        self.cc, self.seed = cc, int(seed)

    def __getitem__(self, key):
        i, pos = key
        s, k = self.index[i]
        src = self.sources[s]
        cell = src.ds.data.slice(src.rows[k], 1).column("audio").to_pylist()[0]
        audio = data.to_16k(*data.decode_audio(cell))
        rng = np.random.default_rng([self.seed, int(pos)])
        feat = lambda a: self.fe(a, sampling_rate=16_000).input_features[0]
        clean = feat(audio)
        v1 = mask_features(feat(perturb_audio(audio, rng, self.cc)), rng, self.cc)
        v2 = mask_features(feat(perturb_audio(audio, rng, self.cc)), rng, self.cc)
        if not (clean.shape == v1.shape == v2.shape):
            raise RuntimeError(f"views changed the length: {clean.shape} {v1.shape} {v2.shape}")
        labels = [self.tok2id.get(t, self.unk) for t in str(src.labels[k]).split()]
        return {"clean": clean, "v1": v1, "v2": v2, "labels": labels}


class PairCollator:
    def __init__(self, feature_extractor):
        self.fe = feature_extractor

    def __call__(self, items):
        import torch
        out = {}
        for key in ("clean", "v1", "v2"):
            b = self.fe.pad([{"input_features": it[key]} for it in items], return_tensors="pt")
            out[key] = b["input_features"]
            out["attention_mask"] = b["attention_mask"]      # identical for the three (same lengths)
        n = max(1, max(len(it["labels"]) for it in items))
        labels = torch.full((len(items), n), -100, dtype=torch.long)
        for r, it in enumerate(items):
            if it["labels"]:
                labels[r, :len(it["labels"])] = torch.tensor(it["labels"])
        out["labels"] = labels
        return out


class W1BatchSampler:
    """Batches exactly as W1's DataLoader(RandomSampler(generator=seed), batch_size, drop_last=True) drew
    them, epoch after epoch, starting at loader batch `start_batch`; yields (row, sample position) keys.

    RandomSampler draws one randperm per epoch and, when the BatchSampler exhausts it, one more (the empty
    remainder slice `randperm(n)[:0]` still advances the generator); both are replayed here."""

    def __init__(self, n, batch_size, seed, start_batch=0):
        self.n, self.b, self.seed, self.start = int(n), int(batch_size), int(seed), int(start_batch)
        if self.n < self.b:
            raise ValueError("fewer rows than one batch")

    def __iter__(self):
        import torch
        g = torch.Generator()
        g.manual_seed(self.seed)
        per_epoch = self.n // self.b
        epoch, j0 = divmod(self.start, per_epoch)
        for _ in range(epoch):
            torch.randperm(self.n, generator=g)
            torch.randperm(self.n, generator=g)
        pos = self.start * self.b
        while True:
            perm = torch.randperm(self.n, generator=g).tolist()
            for j in range(j0, per_epoch):
                yield [(i, pos + t) for t, i in enumerate(perm[j * self.b:(j + 1) * self.b])]
                pos += self.b
            torch.randperm(self.n, generator=g)
            j0 = 0


def make_loader(dataset: PairDataset, cc: ConsistencyConfig, start_batch=0, num_workers=2):
    from torch.utils.data import DataLoader
    return DataLoader(dataset, batch_sampler=W1BatchSampler(len(dataset), cc.loader_batch, dataset.seed, start_batch),
                      collate_fn=PairCollator(dataset.fe), num_workers=num_workers,
                      persistent_workers=num_workers > 0)


# --------------------------------------------------------------------------- losses
def distill_kl(teacher_logits, student_logits, mask, temperature):
    """T^2 * KL(softmax(z_t / T) || softmax(z_s / T)) per frame, averaged over real frames; fp32."""
    import torch.nn.functional as F
    lt = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    ls = F.log_softmax(student_logits.float() / temperature, dim=-1)
    per_frame = (lt.exp() * (lt - ls)).sum(-1) * temperature ** 2
    m = mask.to(per_frame.dtype)
    return (per_frame * m).sum() / m.sum().clamp(min=1.0)


def c1_loss(model, teacher, b, cc: ConsistencyConfig, gamma, device, teacher_device, use_amp):
    """(total, parts) for one micro-batch."""
    import torch
    am = b["attention_mask"].to(device)
    labels = b["labels"].to(device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        o1 = model(input_features=b["v1"].to(device), attention_mask=am, labels=labels)
        o2 = model(input_features=b["v2"].to(device), attention_mask=am, labels=labels)
    if o1.logits.shape != o2.logits.shape:
        raise RuntimeError(f"views at different frame counts {tuple(o1.logits.shape)} vs {tuple(o2.logits.shape)}: "
                           "the adapter's layerdrop must be off")
    mask = real_frame_mask(am, model.config, o1.logits.shape[1])
    skl = symmetric_kl(o1.logits, o2.logits, mask)
    total = o1.loss + o2.loss + cc.beta * skl
    dkl = torch.zeros((), device=o1.logits.device)
    if gamma > 0:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            zt = teacher(input_features=b["clean"].to(teacher_device), attention_mask=am.to(teacher_device)).logits
        zt = zt.to(o1.logits.device)
        if zt.shape != o1.logits.shape:
            raise RuntimeError(f"teacher frames {tuple(zt.shape)} != student {tuple(o1.logits.shape)}")
        dkl = distill_kl(zt, o1.logits, mask, cc.temperature)
        total = total + gamma * dkl
    parts = {"ctc1": float(o1.loss.detach()), "ctc2": float(o2.loss.detach()), "skl": float(skl.detach()),
             "dkl": float(dkl.detach())}
    return total, parts


def split_batch(b, size):
    n = b["labels"].shape[0]
    return [{k: v[i:i + size] for k, v in b.items()} for i in range(0, n, size)]


def ema_update(teacher, student, decay):
    import torch
    with torch.no_grad():
        for pt, ps in zip(teacher.parameters(), student.parameters()):
            pt.lerp_(ps.detach().to(pt.device, dtype=pt.dtype), 1.0 - decay)
        for bt, bs in zip(teacher.buffers(), student.buffers()):
            bt.copy_(bs.detach().to(bt.device))


# --------------------------------------------------------------------------- state
def save_state(path, model, teacher, opt, scaler, step, micro_batch, train_hours):
    import torch
    path = Path(path)
    tmp = path.with_name(path.name + "_new")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    state = {"model": model.state_dict(), "teacher": teacher.state_dict(), "opt": opt.state_dict(),
             "scaler": scaler.state_dict(), "step": int(step), "micro_batch": int(micro_batch),
             "train_hours": float(train_hours), "rng_cpu": torch.get_rng_state(),
             "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save(state, tmp / "state.pt")
    (tmp / "state.json").write_text(json.dumps({"step": int(step), "micro_batch": int(micro_batch),
                                                "train_hours": round(float(train_hours), 3)}))
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def load_state(path, model, teacher, opt, scaler):
    """Restores weights, optimiser and scaler; returns the state (call restore_rng(state) after the data
    iterator exists: creating it draws from the global RNG)."""
    import torch
    st = torch.load(Path(path) / "state.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    teacher.load_state_dict(st["teacher"])
    opt.load_state_dict(st["opt"])
    scaler.load_state_dict(st["scaler"])
    return st


def restore_rng(st):
    import torch
    torch.set_rng_state(st["rng_cpu"])
    if st["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["rng_cuda"][:torch.cuda.device_count()])


# --------------------------------------------------------------------------- loop
def train(run, cc: ConsistencyConfig, model, dataset: PairDataset, work_dir, device, teacher_device=None,
          resume=None, pause_dir=None, session_hours=None, probe_steps=None, num_workers=2, log=print,
          feature_extractor=None, _fail_once=None):
    """Train the student; returns a summary dict. `paused` is True if the session budget ran out first:
    the full state is then in pause_dir (pass it as `resume` in the next session).

    run: train.RunConfig (W1's settings; batch fields are ignored in favour of cc's loader batches).
    _fail_once: test hook, a step at which one simulated out-of-memory error is raised."""
    import torch
    teacher_device = teacher_device or device
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    t_session = time.time()
    torch.manual_seed(run.seed)
    teacher = copy.deepcopy(model).to(teacher_device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    model.to(device).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": run.learning_rate}], betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.0)
    use_amp = run.fp16 and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start, micro, hours_before, st = 0, cc.micro_batch, 0.0, None
    if resume:
        st = load_state(resume, model, teacher, opt, scaler)
        start, micro, hours_before = st["step"], st["micro_batch"], st["train_hours"]
        log(f"resumed at step {start} (micro-batch {micro}, {hours_before:.2f} h trained before)")
    total_steps = probe_steps or run.max_steps
    loader = make_loader(dataset, cc, start_batch=start * cc.loader_batches_per_step, num_workers=num_workers)
    it = iter(loader)
    if st is not None:
        restore_rng(st)
        del st
    if use_amp:
        for d in {torch.device(device), torch.device(teacher_device)}:
            torch.cuda.reset_peak_memory_stats(d)
    rows, oom_events = [], []
    t_train = t_window = time.time()
    chunk_t0, chunk_s = time.time(), None
    parts_acc = {}
    step = start
    for step in range(start + 1, total_steps + 1):
        f = cosine_factor(step - 1, run.warmup_steps, run.max_steps)
        opt.param_groups[0]["lr"] = run.learning_rate * f
        gamma = cc.gamma if step >= cc.distill_start else 0.0
        batches = [next(it) for _ in range(cc.loader_batches_per_step)]
        while True:
            try:
                if _fail_once is not None and step == _fail_once and not oom_events:
                    raise torch.cuda.OutOfMemoryError("simulated")
                micro_batches = [mb for b in batches for mb in split_batch(b, micro)]
                parts_acc = {}
                for mb in micro_batches:
                    loss, parts = c1_loss(model, teacher, mb, cc, gamma, device, teacher_device, use_amp)
                    scaler.scale(loss / len(micro_batches)).backward()
                    for k, v in parts.items():
                        parts_acc[k] = parts_acc.get(k, 0.0) + v / len(micro_batches)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                loss = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if micro <= 1:
                    raise
                micro //= 2
                oom_events.append({"step": step, "micro_batch": micro})
                log(f"out of memory at step {step}: redoing the step with micro-batch {micro}")
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, run.max_grad_norm))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        ema_update(teacher, model, cc.ema_decay)
        if step % 50 == 0 or step == total_steps:
            n = 50 if step % 50 == 0 else step % 50
            dt = (time.time() - t_window) / n
            t_window = time.time()
            mem = max(torch.cuda.max_memory_allocated(d) for d in {torch.device(device), torch.device(teacher_device)}) \
                / 2**30 if use_amp else 0.0
            rows.append({"step": step, **{k: round(v, 5) for k, v in parts_acc.items()}, "gamma": gamma,
                         "lr": opt.param_groups[0]["lr"], "grad_norm": round(gnorm, 3), "sec_per_step": round(dt, 3),
                         "peak_mem_gb": round(mem, 2), "micro_batch": micro})
            log(f"step {step}/{total_steps} | ctc {parts_acc['ctc1']:.4f}/{parts_acc['ctc2']:.4f} "
                f"skl {parts_acc['skl']:.5f} dkl {parts_acc['dkl']:.5f} | lr {opt.param_groups[0]['lr']:.2e} "
                f"| grad {gnorm:.2f} | {dt:.2f} s/step | peak {mem:.1f} GB | mb {micro}")
            pd.DataFrame(rows).to_csv(work / "train_log.csv", index=False)
        if step == start + 200 and not probe_steps:
            sec = (time.time() - t_train) / 200
            log(f"projection: {sec:.2f} s/step -> {sec * (run.max_steps - start) / 3600:.1f} h for the remaining "
                f"{run.max_steps - start} steps (+ {hours_before:.1f} h already trained)")
        if not probe_steps and step % cc.resume_every == 0 and step < total_steps:
            chunk_s = time.time() - chunk_t0
            chunk_t0 = time.time()
            hours = hours_before + (time.time() - t_train) / 3600
            elapsed = (time.time() - t_session) / 3600
            if session_hours and elapsed + chunk_s / 3600 * 1.1 + cc.reserve_hours > session_hours:
                save_state(pause_dir, model, teacher, opt, scaler, step, micro, hours)
                log(f"PAUSED at step {step} after {elapsed:.2f} h this session: state saved to {pause_dir}")
                return {"paused": True, "step": step, "train_hours": round(hours, 3), "oom_events": oom_events,
                        "pause_dir": str(pause_dir), "log": rows}
            save_state(work / "resume", model, teacher, opt, scaler, step, micro, hours)
    hours = hours_before + (time.time() - t_train) / 3600
    summary = {"paused": False, "steps": total_steps, "resumed_from": start, "train_hours": round(hours, 3),
               "sec_per_step": round((time.time() - t_train) / max(1, total_steps - start), 3),
               "peak_mem_gb": rows[-1]["peak_mem_gb"] if rows else None, "micro_batch": micro,
               "oom_events": oom_events, "config": asdict(cc)}
    if not probe_steps:
        path = work / f"ckpt_step{total_steps:05d}"
        model.save_pretrained(path, safe_serialization=True)
        if feature_extractor is not None:
            feature_extractor.save_pretrained(path)
        summary["checkpoint"] = str(path)
        shutil.rmtree(work / "resume", ignore_errors=True)
    (work / "c_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary
