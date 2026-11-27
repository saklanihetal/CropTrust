"""Finish Phase 1 on your own machine in one command.

    python scripts/phase1_complete.py

Steps: download every dataset not yet on disk -> verify against the publisher -> audit ->
unified manifest -> reports/audit/audit_report.md

A failed download is reported and the dataset is marked MISSING; nothing is substituted.
"""
import sys
from pathlib import Path

from croptrust.audit.run import run
from croptrust.config import DATASETS
from croptrust.data import download

MARKERS = {"cassava": "train.csv", "plant_pathology_2020": "train.csv",
           "digigreen": "annotations.csv", "plantvillage": "raw/color",
           "coco_val2017": "annotations/stuff_val2017.json"}


def main() -> int:
    todo = [k for k, m in MARKERS.items() if not (DATASETS[k].local_dir / m).exists()]
    print("Already on disk:", [k for k in MARKERS if k not in todo] or "none")
    if todo:
        print("Downloading:", todo)
        download.main(todo)  # prints and returns non-zero on failure; we continue and audit what exists
    out = Path(__file__).resolve().parents[1] / "reports" / "audit"
    s = run(list(DATASETS), out, near_t=4, workers=4, n_examples=5)
    print("\nSummary")
    for k, d in s["datasets"].items():
        v = s.get("verification", {}).get(k, {}).get("status", "?")
        print(f"  {k:22s} {d['status'].split(' - ')[0]:10s} verification: {v}")
    missing = [k for k, d in s["datasets"].items() if not d["status"].startswith("AVAILABLE")]
    print(f"\nReport: {out / 'audit_report.md'}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
