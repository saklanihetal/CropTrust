"""Step 3-5 of the manual: download, audit and split the data.

    python preprocessing.py download            # all datasets (Kaggle sign-in needed)
    python preprocessing.py audit               # decode check, SHA-256, pHash/dHash, union-find
    python preprocessing.py split --seed 42     # duplicate-aware 70/10/10/10 split
    python preprocessing.py manifest            # list of evaluation images and their groups
    python preprocessing.py val-manifest        # validation images (temperature fitting)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without pip install -e .

from croptrust.cli import dispatch

COMMANDS = {
    "download": ("croptrust.data.download", "download and verify every dataset"),
    "audit": ("croptrust.audit.run", "audit images: decode, exact and near duplicates"),
    "split": ("croptrust.splits", "duplicate-aware train/val/calib/test split"),
    "manifest": ("croptrust.ood_manifest", "evaluation manifest (familiar + unfamiliar sets)"),
    "val-manifest": ("croptrust.val_manifest", "validation manifest for temperature fitting"),
}

if __name__ == "__main__":
    raise SystemExit(dispatch("preprocessing.py", __doc__.splitlines()[0], COMMANDS))
