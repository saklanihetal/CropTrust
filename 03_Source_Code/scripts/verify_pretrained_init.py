"""Phase 2: build ConvNeXt-Tiny and verify the pretrained weights actually loaded.

Run on a GPU machine (Kaggle notebook) with torch/timm installed:

    python scripts/verify_pretrained_init.py --num-classes 34

Writes reports/phase2/init_verification_report.md (+ .json) and exits non-zero if
pretrained weights could not be verified.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from croptrust.model import PretrainedWeightsUnavailable, verify_pretrained_init  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-classes", type=int, default=34,
                     help="Number of in-distribution classes (34 per configs/decisions.md).")
    ap.add_argument("--out", type=Path,
                     default=Path(__file__).resolve().parents[1] / "reports" / "phase2" / "init_verification_report.md")
    args = ap.parse_args()

    try:
        report = verify_pretrained_init(num_classes=args.num_classes)
    except PretrainedWeightsUnavailable as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1

    report.write_markdown(args.out)
    print(f"PASSED. Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
