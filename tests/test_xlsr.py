import torch

from iqra.xlsr import TCNHead, XLSRTCN


def test_tcn_is_causal():
    torch.manual_seed(0)
    head = TCNHead(16, 7, hidden=8).eval()
    x = torch.randn(1, 40, 16)
    y = head(x)
    x2 = x.clone()
    x2[:, 25:] = torch.randn(1, 15, 16)            # change only the future
    y2 = head(x2)
    assert torch.allclose(y[:, :25], y2[:, :25], atol=1e-6)
    assert not torch.allclose(y[:, 25:], y2[:, 25:])


def tiny_model(vocab=7):
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16, 16), conv_stride=(5, 4), conv_kernel=(10, 8), num_conv_pos_embeddings=16,
                         num_conv_pos_embedding_groups=2, feat_extract_norm="layer", do_stable_layer_norm=True,
                         mask_time_prob=0.0, layerdrop=1.0)       # would skip every layer if left on
    enc = Wav2Vec2Model(cfg)
    enc.freeze_feature_encoder()
    return XLSRTCN(enc, vocab, 0, {"hidden": 8, "kernel": 3, "dilations": (1, 2), "dropout": 0.0})


def test_forward_loss_backward_and_groups(tmp_path):
    torch.manual_seed(0)
    m = tiny_model()
    x = torch.randn(2, 4000)
    mask = torch.ones(2, 4000, dtype=torch.long)
    mask[1, 3000:] = 0
    labels = torch.tensor([[1, 2, 3], [4, 5, -100]])
    logits, loss = m(x, mask, labels)
    assert logits.shape[0] == 2 and logits.shape[2] == 7 and torch.isfinite(loss)
    loss.backward()
    assert m.layer_logits.grad is not None and m.head.out.weight.grad is not None
    g = m.param_groups(1e-5, 1e-4)
    assert [x["lr"] for x in g] == [1e-5, 1e-4]
    assert len(m.layer_weights()) == 3                      # embeddings + 2 layers
    m.save(tmp_path / "m")
    m.eval()
    m2 = XLSRTCN.load(tmp_path / "m")
    with torch.no_grad():
        assert torch.allclose(m(x, mask)[0], m2(x, mask)[0], atol=1e-5)


def test_layerdrop_off_keeps_every_hidden_state():
    torch.manual_seed(0)
    m = tiny_model().train()
    assert m.encoder.config.layerdrop == 0.0
    logits, loss = m(torch.randn(2, 4000), torch.ones(2, 4000, dtype=torch.long), torch.tensor([[1, 2], [3, 4]]))
    assert torch.isfinite(loss)
