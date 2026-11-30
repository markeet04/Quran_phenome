"""Rebuild the gitignored data/phoneme_vocab.json and check it against the pinned hash.

    python tools/rebuild_vocab.py SOURCE.json

SOURCE.json: NB1's phoneme_vocab.json (Kaggle iqra-cache: iqra_prep/phoneme_vocab.json) or the
vocab.json saved with any trained checkpoint of this project. Refused unless its
iqra.vocab.Vocab.hash equals configs/data.yaml vocab.hash (the hash every posterior cache stores).
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iqra.vocab import Vocab  # noqa: E402


def pinned():
    import yaml
    v = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))["vocab"]
    return ROOT / v["file"], str(v["hash"])


def rebuild(source) -> Path:
    dst, want = pinned()
    got = Vocab.load(source).hash
    if got != want:
        raise SystemExit(f"REFUSED: {source} has vocab hash {got}, pinned {want}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dst)
    return dst


def ensure() -> Path:
    """Path of a verified local vocab; raises with the rebuild command if it is missing or wrong."""
    dst, want = pinned()
    if not dst.exists():
        raise SystemExit(f"{dst} is missing: run python tools/rebuild_vocab.py SOURCE.json (see its docstring)")
    got = Vocab.load(dst).hash
    if got != want:
        raise SystemExit(f"{dst} has vocab hash {got}, pinned {want}: rebuild it with tools/rebuild_vocab.py")
    return dst


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print("wrote", rebuild(sys.argv[1]))
