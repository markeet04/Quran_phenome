"""Consistency training (pilot C1) on CPU: data order, views, losses, EMA, resume and the OOM fallback."""
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")
pytest.importorskip("soundfile")

from iqra import consistency as C  # noqa: E402
from iqra import train as T  # noqa: E402
from test_model import _tiny  # noqa: E402
from test_train import FE, TOK2ID, setup  # noqa: E402,F401


def _w1_batches(n, batch, seed, count):
    """Batches as W1's loader drew them: DataLoader(RandomSampler(generator), batch, drop_last), forever."""
    from torch.utils.data import DataLoader, RandomSampler
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(list(range(n)), batch_size=batch, sampler=RandomSampler(range(n), generator=g),
                    drop_last=True, collate_fn=list)
    out = []
    while len(out) < count:
        for b in dl:
            out.append(b)
            if len(out) == count:
                break
    return out


@pytest.mark.parametrize("n", [37, 40])
def test_batch_sampler_replays_w1_order_and_resumes(n):
    ref = _w1_batches(n, 8, 1, 20)                                   # several epochs
    it = iter(C.W1BatchSampler(n, 8, 1))
    got = [next(it) for _ in range(20)]
    assert [[i for i, _ in b] for b in got] == ref
    assert [p for b in got for _, p in b] == list(range(20 * 8))     # positions are global and unique
    for start in (3, 4, 9):
        it = iter(C.W1BatchSampler(n, 8, 1, start_batch=start))
        assert [next(it) for _ in range(20 - start)] == got[start:]


def test_views_preserve_length_and_follow_the_declared_ranges():
    cc = C.ConsistencyConfig()
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, 16000).astype(np.float32)
    y = C.perturb_audio(x, np.random.default_rng(1), cc)
    assert y.shape == x.shape and y.dtype == np.float32
    snrs, gains = [], []
    for s in range(200):
        r = np.random.default_rng(s)
        g = 10 ** (r.uniform(-6, 6) / 20)
        snr = r.uniform(15, 30)
        y = C.perturb_audio(x, np.random.default_rng(s), cc)
        noise = y / g - x
        snrs.append(10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean(noise ** 2)) - snr)
        gains.append(g)
    assert abs(np.mean(snrs)) < 0.2
    assert 10 ** (-6 / 20) <= min(gains) and max(gains) <= 10 ** (6 / 20)
    f = np.random.default_rng(2).normal(size=(500, 160)).astype(np.float32) + 5.0
    m = C.mask_features(f, np.random.default_rng(3), cc)
    assert m.shape == f.shape
    zero_rows = np.all(m == 0, axis=1).mean()
    assert 0.02 <= zero_rows <= 0.12                                  # ~5% of frames
    cols = np.where(np.all(m == 0, axis=0))[0]
    assert set(cols % 80) == set((cols + 80) % 160 % 80)              # bands hit both stacked halves
    assert all((c + 80) in cols for c in cols if c < 80)
    assert len(cols) <= 2 * 8 * 2


def test_distill_and_symmetric_kl():
    z = torch.randn(2, 6, 5)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    assert float(C.distill_kl(z, z, mask, 2.0)) == pytest.approx(0.0, abs=1e-6)
    z2 = z.clone()
    z2[0, 4:] += 50.0                                                  # padding frames only
    assert float(C.distill_kl(z, z2, mask, 2.0)) == pytest.approx(0.0, abs=1e-6)
    z3 = z + torch.randn_like(z)
    lt, ls = torch.log_softmax(z / 2, -1), torch.log_softmax(z3 / 2, -1)
    want = ((lt.exp() * (lt - ls)).sum(-1) * 4)[mask].mean()
    assert float(C.distill_kl(z, z3, mask, 2.0)) == pytest.approx(float(want), rel=1e-5)


def test_ema_update():
    a, b = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    wa, wb = a.weight.detach().clone(), b.weight.detach().clone()
    C.ema_update(a, b, 0.999)
    assert torch.allclose(a.weight, 0.999 * wa + 0.001 * wb, atol=1e-7)


def _setup_run(setup, n_steps):
    run = replace(T.RUNS["W"], seed=1, max_steps=n_steps, warmup_steps=1, adapter_layerdrop_fix=True, fp16=False)
    srcs = T.build_sources(run, setup["train_ds"], setup["train_labels"], setup["tts_ds"], setup["tts_labels"],
                           setup["extra_ds"], setup["extra_ids_by_row"], setup["extra_labels_by_id"],
                           {"extra": {"oof_train": setup["splits"]["extra"]["fold_a"], "extra_dev": []}})
    srcs[2].rows, srcs[2].labels = srcs[2].rows[:6], srcs[2].labels[:6]      # keep the toy mix small
    cc = C.ConsistencyConfig(distill_start=2, resume_every=2, loader_batch=4, micro_batch=2)
    ds = C.PairDataset(srcs, FE, TOK2ID, TOK2ID["<unk>"], cc, seed=run.seed)
    return run, cc, ds


def _model():
    m = _tiny(layerdrop=0.1, seed=0)
    T.configure(m, replace(T.RUNS["W"], adapter_layerdrop_fix=True))
    return m


def test_pair_dataset_is_deterministic_per_position(setup):
    _, _, ds = _setup_run(setup, 2)
    a, b, c = ds[(0, 5)], ds[(0, 5)], ds[(0, 6)]
    assert np.array_equal(a["v1"], b["v1"]) and np.array_equal(a["v2"], b["v2"])
    assert not np.array_equal(a["v1"], a["v2"]) and not np.array_equal(a["v1"], c["v1"])
    assert a["clean"].shape == a["v1"].shape


def test_resume_reproduces_the_uninterrupted_run(setup, tmp_path):
    run, cc, ds = _setup_run(setup, 4)
    full = C.train(run, cc, _model(), ds, tmp_path / "full", "cpu", num_workers=0, log=lambda *a: None)
    assert not full["paused"] and full["steps"] == 4
    w_full = transformers.Wav2Vec2BertForCTC.from_pretrained(full["checkpoint"]).state_dict()
    # the uninterrupted run left its step-2 state behind only transiently; recreate it with a 2-step run
    first = C.train(run, cc, _model(), ds, tmp_path / "a", "cpu", num_workers=0, log=lambda *a: None,
                    session_hours=1e-9, pause_dir=tmp_path / "pause")
    assert first["paused"] and first["step"] == 2
    second = C.train(run, cc, _model(), ds, tmp_path / "b", "cpu", num_workers=0, log=lambda *a: None,
                     resume=tmp_path / "pause")
    assert not second["paused"] and second["resumed_from"] == 2
    w_res = transformers.Wav2Vec2BertForCTC.from_pretrained(second["checkpoint"]).state_dict()
    assert set(w_full) == set(w_res)
    for k in w_full:
        assert torch.equal(w_full[k], w_res[k]), k


def test_distillation_starts_on_time_and_oom_halves_the_micro_batch(setup, tmp_path):
    run, cc, ds = _setup_run(setup, 3)
    s = C.train(run, cc, _model(), ds, tmp_path, "cpu", num_workers=0, log=lambda *a: None, _fail_once=2)
    assert s["oom_events"] == [{"step": 2, "micro_batch": 1}] and s["micro_batch"] == 1
    import pandas as pd
    log = pd.read_csv(tmp_path / "train_log.csv")
    assert log["gamma"].iloc[-1] == 0.5


def test_c1_loss_runs_on_aligned_views():
    cc = C.ConsistencyConfig()
    m = _tiny(layerdrop=1.0, seed=0).train()
    m.wav2vec2_bert.adapter.layerdrop = 0.0
    m.config.layerdrop = 0.0
    x = FE(np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32), sampling_rate=16000,
           return_tensors="pt")
    b = {"clean": x["input_features"], "v1": x["input_features"], "v2": x["input_features"],
         "attention_mask": x["attention_mask"], "labels": torch.tensor([[2, 3]])}
    total, parts = C.c1_loss(m, m, b, cc, 0.5, "cpu", "cpu", False)
    assert parts["skl"] >= 0 and torch.isfinite(total)
