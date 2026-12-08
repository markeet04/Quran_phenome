"""XLS-R 300M + learnable layer sum + causal dilated TCN head, CTC (Phase 2 pilot, 2026-12-08).

The recipe as instructed: encoder facebook/wav2vec2-xls-r-300m fine-tuned at lr 1e-5 (its CNN
feature encoder frozen, as usual for wav2vec2 fine-tuning); the CTC head reads a softmax-weighted
sum of all hidden states (embedding output + 24 layers; weights learnable, uniform at start) and
runs a causal dilated TCN on it, at lr 1e-4 (head and layer weights). CTC with blank = <pad> (id 0),
mean reduction, zero_infinity, as the w2v-BERT members. fp16 autocast in training.

TCN: Linear 1024 -> 512, then 4 residual blocks (kernel 3, dilations 1, 2, 4, 8; left padding only,
so frame t sees frames <= t; GELU, dropout 0.1, LayerNorm), then Linear 512 -> vocab.
Padding frames sit at the end of each clip, so a causal head never lets them change real frames.

Encoder layerdrop is OFF (XLS-R's config default is 0.1): the layer sum needs a fixed mapping from
weight k to layer k, and in training transformers 5.x leaves skipped layers out of hidden_states (23
instead of 25 states; found on the first Kaggle run, 2026-12-09). SpecAugment and dropout keep the
checkpoint's defaults.
"""
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

ENCODER = "facebook/wav2vec2-xls-r-300m"
HEAD = {"hidden": 512, "kernel": 3, "dilations": (1, 2, 4, 8), "dropout": 0.1}


class CausalBlock(nn.Module):
    def __init__(self, dim, kernel, dilation, dropout):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(dim, dim, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):                       # x [B, T, D]
        y = self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        return self.norm(x + self.drop(F.gelu(y)))


class TCNHead(nn.Module):
    def __init__(self, in_dim, vocab, hidden=512, kernel=3, dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList(CausalBlock(hidden, kernel, d, dropout) for d in dilations)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x):
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


class XLSRTCN(nn.Module):
    def __init__(self, encoder, vocab_size, blank_id=0, head=HEAD):
        super().__init__()
        self.encoder = encoder
        encoder.config.layerdrop = 0.0                      # see the module docstring
        n = encoder.config.num_hidden_layers + 1
        self.layer_logits = nn.Parameter(torch.zeros(n))
        self.head = TCNHead(encoder.config.hidden_size, vocab_size, **head)
        self.blank_id, self.vocab_size, self.head_cfg = blank_id, vocab_size, dict(head)

    @classmethod
    def from_encoder(cls, name, vocab_size, blank_id=0, **enc_kw):
        from transformers import Wav2Vec2Model
        enc = Wav2Vec2Model.from_pretrained(name, **enc_kw)
        enc.freeze_feature_encoder()
        return cls(enc, vocab_size, blank_id)

    def layer_weights(self):
        return torch.softmax(self.layer_logits.float(), 0)

    def output_lengths(self, attention_mask):
        return self.encoder._get_feat_extract_output_lengths(attention_mask.sum(-1)).long()

    def forward(self, input_values, attention_mask=None, labels=None):
        out = self.encoder(input_values, attention_mask=attention_mask, output_hidden_states=True)
        if len(out.hidden_states) != len(self.layer_logits):
            raise RuntimeError(f"{len(out.hidden_states)} hidden states for {len(self.layer_logits)} layer weights")
        hs = torch.stack(out.hidden_states, 0)                      # [L, B, T, D]
        w = self.layer_weights().to(hs.dtype).view(-1, 1, 1, 1)
        logits = self.head((w * hs).sum(0))
        loss = None
        if labels is not None:
            lens = (self.output_lengths(attention_mask) if attention_mask is not None
                    else torch.full((logits.shape[0],), logits.shape[1], device=logits.device, dtype=torch.long))
            mask = labels >= 0
            targets = labels.masked_select(mask)
            lp = F.log_softmax(logits.float(), -1).transpose(0, 1)
            with torch.backends.cudnn.flags(enabled=False):
                loss = F.ctc_loss(lp, targets, lens, mask.sum(-1), blank=self.blank_id,
                                  reduction="mean", zero_infinity=True)
        return logits, loss

    def param_groups(self, enc_lr=1e-5, head_lr=1e-4):
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        head = [self.layer_logits] + list(self.head.parameters())
        return [{"params": enc, "lr": enc_lr}, {"params": head, "lr": head_lr}]

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out / "encoder", safe_serialization=True)
        torch.save({"layer_logits": self.layer_logits.detach().cpu(),
                    "head": {k: v.cpu() for k, v in self.head.state_dict().items()}}, out / "head.pt")
        (out / "xlsr_tcn.json").write_text(json.dumps({"vocab_size": self.vocab_size, "blank_id": self.blank_id,
                                                       "head": self.head_cfg, "encoder": ENCODER}, indent=1))

    @classmethod
    def load(cls, model_dir, device="cpu"):
        from transformers import Wav2Vec2Model
        d = Path(model_dir)
        cfg = json.loads((d / "xlsr_tcn.json").read_text())
        m = cls(Wav2Vec2Model.from_pretrained(d / "encoder"), cfg["vocab_size"], cfg["blank_id"],
                {**cfg["head"], "dilations": tuple(cfg["head"]["dilations"])})
        st = torch.load(d / "head.pt", map_location="cpu")
        m.layer_logits.data.copy_(st["layer_logits"])
        m.head.load_state_dict(st["head"])
        return m.to(device).eval()
