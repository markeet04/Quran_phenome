"""Per-clip length matching for a fused system (Beat-0.7201 protocol, decided 2026-11-30).

Equal-weight probability averaging spreads the members' CTC peaks (they fall on slightly
different frames), so blank wins more often and the fusion emits fewer phonemes than any member
(W1-W5 on test at b = 0: 30.05 per clip against 31.9-32.1). Out-of-fold scoring cannot see this,
because out of fold every clip has a single model.

Rule: for each clip, the target length is the median of the members' output lengths at the
chosen out-of-fold blank bias b; the fused system's blank bias for that clip is the value on a
fixed grid around b whose output length is closest to the target (ties: closest to b). Uses only
that clip's own model outputs: no labels, no statistics over a test set, nothing tuned. Applied
LAST, after any LM shallow fusion, since the LM changes output length too: `length_at` is
whatever decoder the system uses, as a function of the blank bias.
"""
import numpy as np

from .config import DROP_TOKENS
from .decode import greedy_decode

GRID_HALF_WIDTH = 6.0
GRID_STEP = 0.125


def bias_grid(b):
    return b + np.arange(-GRID_HALF_WIDTH, GRID_HALF_WIDTH + GRID_STEP / 2, GRID_STEP)


def target_length(member_lengths) -> int:
    """Median of the members' lengths (lower middle value for an even count)."""
    x = sorted(int(n) for n in member_lengths)
    if not x:
        raise ValueError("no members")
    return x[(len(x) - 1) // 2]


def choose_bias(length_at, target, b):
    """Grid value whose length is closest to target; ties go to the value closest to b."""
    best = None
    for g in bias_grid(b):
        key = (abs(length_at(g) - target), abs(g - b))
        if best is None or key < best[0]:
            best = (key, float(g))
    return best[1]


def greedy_length(lp, b, blank_id, id2tok, drop=DROP_TOKENS) -> int:
    """Number of tokens greedy_decode would emit with blank bias b (vectorised)."""
    x = np.array(lp, dtype=np.float64, copy=True)
    x[:, blank_id] += b
    ids = x.argmax(-1)
    if len(ids) == 0:
        return 0
    starts = np.concatenate([[True], ids[1:] != ids[:-1]])
    run_ids = ids[starts]
    dropped = {i for i, t in enumerate(id2tok) if t in drop}
    return int(sum(1 for i in run_ids if i != blank_id and int(i) not in dropped))


def greedy_matched(fused_lp, member_lps, b, blank_id, id2tok):
    """Greedy decode of one clip's fused log-posteriors with per-clip length matching.
    Returns (tokens, bias used, target length, member lengths)."""
    member_lengths = [greedy_length(m, b, blank_id, id2tok) for m in member_lps]
    target = target_length(member_lengths)
    used = choose_bias(lambda g: greedy_length(fused_lp, g, blank_id, id2tok), target, b)
    x = np.array(fused_lp, dtype=np.float64, copy=True)
    x[:, blank_id] += used
    tokens = greedy_decode(x, id2tok, blank_id)[0]
    return tokens, used, target, member_lengths


def summary(rows, canonical_lengths=None) -> dict:
    """rows: list of (fused length, target, member lengths, bias used). For the run's log."""
    fused = np.array([r[0] for r in rows], dtype=float)
    out = {"clips": len(rows), "fused_mean_length": float(fused.mean()),
           "target_mean_length": float(np.mean([r[1] for r in rows])),
           "member_mean_lengths": [float(v) for v in np.mean([r[2] for r in rows], axis=0)],
           "exact_match_share": float(np.mean([r[0] == r[1] for r in rows])),
           "bias_used_mean": float(np.mean([r[3] for r in rows]))}
    if canonical_lengths is not None:
        out["canonical_mean_length"] = float(np.mean(canonical_lengths))
    return out


def note(s) -> str:
    """Compact ledger-notes form of summary()."""
    m = "/".join(f"{v:.2f}" for v in s["member_mean_lengths"])
    c = f" canonical {s['canonical_mean_length']:.2f};" if "canonical_mean_length" in s else ""
    return (f"length matching: fused {s['fused_mean_length']:.2f};{c} members {m}; "
            f"target {s['target_mean_length']:.2f}; exact {s['exact_match_share']:.3f}")
