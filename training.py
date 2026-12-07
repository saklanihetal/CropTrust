"""Step 6 of the manual: fine-tune the backbones and cache their outputs (GPU needed).

    python training.py convnext --plantvillage-root <pv>/raw/color
    python training.py vit      --plantvillage-root <pv>/raw/color
    python training.py extract  --arch convnext --checkpoint <ckpt>/best.pt \\
                                --data-root <data> --out-dir cache/convnext
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # works without pip install -e .

from croptrust.cli import dispatch

COMMANDS = {
    "convnext": ("croptrust.train", "fine-tune ConvNeXt-Tiny (Algorithm 2)"),
    "vit": ("croptrust.train_vit", "fine-tune ViT-Small (Algorithm 2)"),
    "extract": ("croptrust.extract_features", "cache logits and features of every evaluation image"),
}

if __name__ == "__main__":
    raise SystemExit(dispatch("training.py", __doc__.splitlines()[0], COMMANDS))
