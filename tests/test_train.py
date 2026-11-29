"""T5 training loop on CPU with a tiny w2v-BERT and fake data."""
import io
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")
sf = pytest.importorskip("soundfile")

from conftest import PHONEMES, VOCAB_TOKENS  # noqa: E402
from iqra import model as M  # noqa: E402
from iqra import train as T  # noqa: E402
from test_model import _tiny  # noqa: E402

TOK2ID = {t: i for i, t in enumerate(VOCAB_TOKENS)}
FE = transformers.SeamlessM4TFeatureExtractor()


def _wav(seconds, seed, sr=16000):
    x = np.random.default_rng(seed).normal(0, 0.05, int(seconds * sr)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV")
    return {"bytes": buf.getvalue(), "path": None}, x


def _ds(n, seed, extra_cols=None):
    rng = np.random.default_rng(seed)
    cells = [_wav(rng.uniform(0.6, 1.5), seed * 1000 + i)[0] for i in range(n)]
    cols = {"audio": cells}
    feats = {"audio": {"bytes": datasets.Value("binary"), "path": datasets.Value("string")}}
    for name, values in (extra_cols or {}).items():
        cols[name] = values
        feats[name] = datasets.Value("string")
    ds = datasets.Dataset.from_dict(cols, features=datasets.Features(feats))
    return ds.cast_column("audio", datasets.Audio(decode=False))


def _phon(rng, n):
    return " ".join(PHONEMES[i] for i in rng.integers(0, len(PHONEMES), n))


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    train_ds = _ds(12, 1)
    tts_ds = _ds(10, 2)
    extra_ids = [f"e{i}" for i in range(9)]
    extra_ds = _ds(9, 3, {"id": extra_ids})
    splits = {"extra": {"ids_by_row": extra_ids, "fold_a": extra_ids[:3], "fold_b": extra_ids[3:6],
                        "extra_dev": extra_ids[6:]}}
    labels = {c: _phon(rng, 4) for c in extra_ids}
    sw = pd.DataFrame({"dataset": ["iqra_train"] * 12 + ["iqra_tts"] * 10,
                       "row": list(range(12)) + list(range(10)),
                       "weight": [0.2] + [1.0] * 11 + [3.0] + [1.0] * 9})
    return dict(train_ds=train_ds, train_labels=[_phon(rng, 5) for _ in range(12)], tts_ds=tts_ds,
                tts_labels=[_phon(rng, 5) for _ in range(10)], extra_ds=extra_ds, extra_ids_by_row=extra_ids,
                extra_labels_by_id=labels, splits=splits, sample_weights=sw)


def test_run_configs_match_the_spec():
    base, a, b = T.RUNS["BASE"], T.RUNS["A"], T.RUNS["B"]
    assert (base.fusion, base.consistency_lambda, base.sample_weights, base.spec_augment) == (False, 0.0, False, False)
    assert base.extra_folds == ("fold_a", "fold_b")
    for r, fold in ((a, ("fold_a",)), (b, ("fold_b",))):
        assert (r.fusion, r.consistency_lambda, r.sample_weights, r.spec_augment) == (True, 1.0, True, True)
        assert r.extra_folds == fold and r.consistency_every == 2          # decision 32
        assert r.adapter_layerdrop_fix                                      # decision 33
    assert not base.adapter_layerdrop_fix                                   # BASE = NB8 recipe
    for r in (base, a, b):                                                  # NB8 settings, equal length
        assert (r.learning_rate, r.warmup_steps, r.max_steps) == (5e-5, 200, 8000)
        assert r.batch_size * r.grad_accum == 16                            # same effective batch
    assert (base.batch_size, base.grad_accum) == (8, 2)                     # NB8 exactly
    assert (a.batch_size, a.grad_accum) == (b.batch_size, b.grad_accum) == (4, 4)   # decision 34


def test_adapter_layerdrop_fix():
    """A/B: the adapter is never skipped (constant output length over many training passes);
    BASE keeps the library behaviour. Encoder layerdrop is untouched in both."""
    feats = T.Collator(FE)([{"input_features": FE(np.random.default_rng(0).normal(0, .1, 32000).astype(np.float32),
                                                   sampling_rate=16000).input_features[0], "labels": [5, 6]}])
    batch = {k: v for k, v in feats.items() if k != "labels"}
    lengths = {}
    for name in ("BASE", "A"):
        m = _tiny(layerdrop=0.5).train()
        active = T.configure(m, T.RUNS[name])
        torch.manual_seed(0)
        with torch.no_grad():
            lengths[name] = {m(**batch).logits.shape[1] for _ in range(20)}
        assert active["layerdrop"] == 0.5                                   # encoder layerdrop kept
        assert active["adapter_layerdrop"] == (0.0 if name == "A" else 0.5)
    assert len(lengths["A"]) == 1 and len(lengths["BASE"]) == 2


def test_cosine_factor():
    assert T.cosine_factor(0, 200, 8000) == 0.0
    assert T.cosine_factor(100, 200, 8000) == 0.5
    assert T.cosine_factor(200, 200, 8000) == 1.0
    assert T.cosine_factor(8000, 200, 8000) == pytest.approx(0.0, abs=1e-12)


def test_build_sources_and_dataset(setup):
    run = replace(T.RUNS["A"], extra_repeat=20)
    srcs = T.build_sources(run, **setup)
    assert [s.name for s in srcs] == ["iqra_train", "iqra_tts", "extra"]
    assert len(srcs[2].rows) == 3 * 20                             # fold A only, x20
    ds = T.CTCDataset(srcs, FE, TOK2ID, TOK2ID["<unk>"])
    w = ds.weights()
    assert w[0] == 0.2 and w[12] == 3.0 and len(w) == 12 + 10 + 60
    item = ds[0]
    assert item["input_features"].shape[1] == 160 and len(item["labels"]) == 5
    batch = T.Collator(FE)([ds[0], ds[13], ds[30]])               # 5, 5 and 4 label tokens
    assert batch["labels"].shape == (3, 5)
    assert int((batch["labels"][2] == -100).sum()) == 1 and int((batch["labels"][0] == -100).sum()) == 0
    assert batch["attention_mask"].shape[:2] == batch["input_features"].shape[:2]
    base = T.build_sources(T.RUNS["BASE"], **setup)
    assert len(base[2].rows) == 6 * 20 and base[0].weights is None   # folds A+B, unweighted


def test_build_sources_refuses_extra_dev(setup):
    bad = dict(setup)
    bad["splits"] = {"extra": dict(setup["splits"]["extra"], fold_a=setup["splits"]["extra"]["extra_dev"])}
    with pytest.raises(AssertionError):
        T.build_sources(T.RUNS["A"], **bad)


def test_checkpoint_keeper_keeps_best_three(tmp_path):
    m = _tiny()
    keeper = T.CheckpointKeeper(tmp_path, 3, FE)
    for step, f1 in [(500, 0.30), (1000, 0.35), (1500, 0.32), (2000, 0.31), (2500, 0.40), (3000, 0.10)]:
        keeper.offer(m, step, f1)
    assert [s for _, s, _ in keeper.kept] == [2500, 1000, 1500]
    assert sorted(p.name for p in tmp_path.glob("ckpt_step*")) == ["ckpt_step01000", "ckpt_step01500", "ckpt_step02500"]


def _evaluator(setup):
    from iqra import data
    dev_ids = setup["splits"]["extra"]["extra_dev"]
    rows = {c: r for r, c in enumerate(setup["extra_ids_by_row"])}
    dev_audio = {c: data.to_16k(*data.decode_audio(
        setup["extra_ds"].data.slice(rows[c], 1).column("audio").to_pylist()[0])) for c in dev_ids}
    ref = setup["extra_labels_by_id"]
    said = {c: ref[c].split()[:-1] + ["a"] for c in dev_ids}        # one real error per clip
    truth = pd.DataFrame({"ID": dev_ids, "Reference_phn": [ref[c] for c in dev_ids],
                          "Annotation_phn": [" ".join(said[c]) for c in dev_ids]})
    slice_audio = {f"s{i}": data.to_16k(*data.decode_audio(setup["train_ds"].data.slice(i, 1).column("audio").to_pylist()[0]))
                   for i in range(3)}
    slice_refs = {f"s{i}": setup["train_labels"][i] for i in range(3)}
    return T.DevEvaluator(dev_audio, truth, slice_audio, slice_refs, FE, VOCAB_TOKENS, 0, "cpu",
                          dict(zip(truth["ID"], truth["Reference_phn"])))


class _Always:
    """Evaluator stub returning a scripted F1 sequence (the tiny model's own F1 is ~0)."""
    def __init__(self, f1s, fe):
        self.f1s, self.fe, self.k = list(f1s), fe, 0

    def __call__(self, model):
        f = self.f1s[min(self.k, len(self.f1s) - 1)]
        self.k += 1
        return {"f1": f, "precision": f, "recall": f, "per_dev": 0.5, "per_slice": 0.5}


def test_end_to_end_tiny_training(setup, tmp_path):
    run = replace(T.RUNS["A"], max_steps=6, eval_every=2, warmup_steps=2, batch_size=2, grad_accum=2,
                  num_workers=0, fp16=False, keep_best=2, extra_repeat=2)
    m = _tiny()
    active = T.configure(m, run)
    assert active["fusion"] and active["apply_spec_augment"] and active["mask_time_prob"] == 0.05
    w0 = M.fusion_weights(m).copy()
    ds = T.CTCDataset(T.build_sources(run, **setup), FE, TOK2ID, TOK2ID["<unk>"])
    summary = T.train(run, m, T.make_loader(ds, run), _Always([0.0, 0.2, 0.5, 0.3], FE), tmp_path, "cpu",
                      log=lambda *a: None)
    assert [e["step"] for e in summary["evals"]] == [0, 2, 4, 6]
    assert [s for _, s, _ in summary["kept"]] == [4, 6]             # best 2 by F1
    log = pd.read_csv(tmp_path / "train_log.csv")
    assert np.isfinite(log["ctc"]).all() and (log["kl"] >= 0).all()
    assert np.abs(M.fusion_weights(m) - w0).max() > 0               # fusion weights move (lr 1e-2)
    reloaded, info = M.load_model(tmp_path / "ckpt_step00004")
    assert not any(info.values()) and getattr(reloaded.config, M.FUSION_FLAG)


def test_real_evaluator_and_probe(setup, tmp_path):
    run = replace(T.RUNS["BASE"], max_steps=50, batch_size=2, grad_accum=1, num_workers=0, fp16=False,
                  extra_repeat=1)
    m = _tiny()
    T.configure(m, run)
    ds = T.CTCDataset(T.build_sources(run, **setup), FE, TOK2ID, TOK2ID["<unk>"])
    summary = T.train(run, m, T.make_loader(ds, run), _evaluator(setup), tmp_path, "cpu",
                      probe_steps=3, log=lambda *a: None)
    assert summary["steps"] == 3 and summary["kept"] == []           # probe keeps nothing
    assert "projected_hours_full_run" in summary and "f1" in summary["step0_eval"]


def test_saved_base_and_recipe_v2_checkpoints_reload_cleanly(tmp_path):
    """T6 dry-run finding: BASE sets mask probabilities to 0 after the SpecAugment mask vector
    exists, so its checkpoint holds a vector its config no longer builds. It must still load
    with no other missing/unexpected keys and give the same logits."""
    x = {k: v for k, v in FE(np.random.default_rng(3).normal(0, .1, 24000).astype(np.float32),
                             sampling_rate=16000, return_tensors="pt").items()}
    for name in ("BASE", "A"):
        m = _tiny()
        T.configure(m, T.RUNS[name])
        m.eval().save_pretrained(tmp_path / name)
        back, info = M.load_model(tmp_path / name)
        assert not any(info.values()), (name, info)
        with torch.no_grad():
            assert torch.allclose(m(**x).logits, back(**x).logits, atol=1e-5)


def test_full_run_mode(setup, tmp_path):
    """Second attempt: NB8 recipe on all Extra (Extra-dev included), no evaluation, the
    step-max checkpoint saved; seeds give different data orders."""
    full = T.RUNS["FULL"]
    base = T.RUNS["BASE"]
    assert full.extra_folds == ("fold_a", "fold_b", "extra_dev") and full.allow_extra_dev and full.final_only
    for f in ("fusion", "consistency_lambda", "sample_weights", "spec_augment", "adapter_layerdrop_fix",
              "learning_rate", "warmup_steps", "max_steps", "batch_size", "grad_accum"):
        assert getattr(full, f) == getattr(base, f), f                    # BASE recipe exactly
    srcs = T.build_sources(full, **setup)
    assert len(srcs[2].rows) == 9 * 20                                    # all 9 Extra clips x20
    with pytest.raises(ValueError):
        T.train(full, _tiny(), None, _Always([0.0], FE), tmp_path, "cpu")
    run = replace(full, max_steps=3, warmup_steps=1, batch_size=2, grad_accum=1, num_workers=0, fp16=False,
                  extra_repeat=1, seed=101)
    m = _tiny()
    T.configure(m, run)
    ds = T.CTCDataset(T.build_sources(run, **setup), FE, TOK2ID, TOK2ID["<unk>"])
    s = T.train(run, m, T.make_loader(ds, run), None, tmp_path, "cpu", log=lambda *a: None, feature_extractor=FE)
    assert s["evals"] == [] and s["step0_eval"] is None and s["kept"][0][1] == 3
    reloaded, info = M.load_model(tmp_path / "ckpt_step00003")
    assert not any(info.values())
    order = lambda seed: list(iter(T.make_loader(ds, replace(run, seed=seed)).sampler))
    assert order(101) != order(202) and order(101) == order(101)


# --------------------------------------------------------------------------- OOF fold runs (Beat-0.7201)
def test_w_run_keeps_last_five_and_oof_splits():
    run = T.RUNS["W"]
    assert T.save_steps(run) == [6000, 6500, 7000, 7500, 8000]
    assert (run.fusion, run.consistency_lambda, run.sample_weights, run.spec_augment) == (False, 0.0, False, False)
    base = T.RUNS["BASE"]
    assert (run.learning_rate, run.max_steps, run.batch_size, run.grad_accum, run.extra_repeat) == \
        (base.learning_rate, base.max_steps, base.batch_size, base.grad_accum, base.extra_repeat)
    oof = {"folds": {f"F{j}": [f"c{j}{i}" for i in range(3)] for j in range(1, 6)}}
    sp = T.oof_splits(oof, 2)
    assert sorted(sp["extra"]["extra_dev"]) == oof["folds"]["F2"]
    assert not set(sp["extra"]["oof_train"]) & set(oof["folds"]["F2"]) and len(sp["extra"]["oof_train"]) == 12


def test_average_checkpoints(tmp_path):
    import torch
    import transformers
    from safetensors.torch import load_file
    cfg = transformers.Wav2Vec2BertConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                          intermediate_size=32, output_hidden_size=16, vocab_size=5,
                                          feature_projection_input_dim=8, conv_depthwise_kernel_size=3,
                                          add_adapter=False)
    paths = []
    for seed in range(3):
        torch.manual_seed(seed)
        m = transformers.Wav2Vec2BertForCTC(cfg)
        p = tmp_path / f"m{seed}"
        m.save_pretrained(p, safe_serialization=True)
        paths.append(p)
    out = T.average_checkpoints(paths, tmp_path / "avg")
    sds = [load_file(str(p / "model.safetensors")) for p in paths]
    avg = load_file(str(out / "model.safetensors"))
    assert set(avg) == set(sds[0])
    for k, v in avg.items():
        if v.is_floating_point():
            assert torch.allclose(v, sum(sd[k] for sd in sds) / 3, atol=1e-6), k
    m = transformers.Wav2Vec2BertForCTC.from_pretrained(out)          # loads like an original


def test_average_keeps_params_the_config_does_not_create(tmp_path):
    """Stage-1 checkpoints carry masked_spec_embed although SpecAugment is off (Kaggle probe failure)."""
    import torch
    import transformers
    from safetensors.torch import load_file, save_file
    cfg = transformers.Wav2Vec2BertConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                          intermediate_size=32, output_hidden_size=16, vocab_size=5,
                                          feature_projection_input_dim=8, conv_depthwise_kernel_size=3,
                                          add_adapter=False, mask_time_prob=0.0)
    paths = []
    for seed in range(2):
        torch.manual_seed(seed)
        p = tmp_path / f"m{seed}"
        transformers.Wav2Vec2BertForCTC(cfg).save_pretrained(p, safe_serialization=True)
        sd = load_file(str(p / "model.safetensors"))
        sd["wav2vec2_bert.masked_spec_embed"] = torch.full((16,), float(seed))
        save_file(sd, str(p / "model.safetensors"), metadata={"format": "pt"})
        paths.append(p)
    out = T.average_checkpoints(paths, tmp_path / "avg")
    avg = load_file(str(out / "model.safetensors"))
    assert torch.allclose(avg["wav2vec2_bert.masked_spec_embed"], torch.full((16,), 0.5))
    transformers.Wav2Vec2BertForCTC.from_pretrained(out)
