"""Phase 3: evaluate OOD detection for one model's cached features (croptrust.extract_features
output) against every OOD group in reports/phase3/ood_manifest.csv.

For each of the 4 scoring methods (croptrust.ood_scores):
  1. Fit (if the method needs fitting) on the rows tagged ood_group == "fit_train".
  2. Score id_test (ood_label=1) together with each OOD group (ood_label=0) in turn.
  3. Compute AUROC and FPR@95%TPR, where "positive" = in-distribution (id_test), so a
     perfect detector gives AUROC=1.0 and FPR@95TPR=0.0.

fit_calib rows are reserved for Phase 4 (calibration/conformal) and are not used here.

Usage (Kaggle), once features are extracted for a model:
    python -m croptrust.evaluate_ood \\
        --features-dir reports/phase3/features/convnext \\
        --out-csv reports/phase3/ood_eval_convnext.csv \\
        --out-report reports/phase3/ood_eval_convnext_report.md \\
        --arch convnext
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from croptrust.ood_scores import KNNDistanceScorer, MahalanobisScorer, all_scores

EVAL_GROUPS = (
    "near_ood",
    "external_plant_pathology",
    "far_ood_cassava",
    "far_ood_digigreen",
    "far_ood_coco",
)


def _auroc(scores_id: np.ndarray, scores_ood: np.ndarray) -> float:
    """AUROC with id_test as the positive class, via the Mann-Whitney U statistic
    (equivalent to sklearn.metrics.roc_auc_score, no sklearn dependency needed here)."""
    labels = np.concatenate([np.ones_like(scores_id), np.zeros_like(scores_ood)])
    scores = np.concatenate([scores_id, scores_ood])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)

    # average ranks for ties
    sorted_scores = scores[order]
    sorted_ranks = ranks[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg = sorted_ranks[i:j + 1].mean()
            sorted_ranks[i:j + 1] = avg
        i = j + 1
    ranks[order] = sorted_ranks

    n_pos = len(scores_id)
    n_neg = len(scores_ood)
    sum_ranks_pos = ranks[:n_pos].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def _fpr_at_95_tpr(scores_id: np.ndarray, scores_ood: np.ndarray) -> float:
    """Fraction of OOD samples scored (falsely) above the threshold that keeps 95% of
    id_test samples classified as in-distribution (higher score = more familiar)."""
    threshold = np.quantile(scores_id, 0.05)  # keep 95% of id samples above this
    fpr = float((scores_ood >= threshold).mean())
    return fpr


def evaluate(features_dir: Path, ood_manifest_path: Path, arch: str) -> tuple[pd.DataFrame, dict]:
    logits = np.load(features_dir / "logits.npy")
    features = np.load(features_dir / "features.npy")
    rows = pd.read_csv(features_dir / "rows.csv")

    assert len(rows) == len(logits) == len(features), "cached arrays and rows.csv are out of sync"

    fit_mask = rows["ood_group"] == "fit_train"
    fit_features = features[fit_mask.values]
    fit_labels = rows.loc[fit_mask, "label"].values

    knn = KNNDistanceScorer(k=10).fit(fit_features)
    maha = MahalanobisScorer().fit(fit_features, fit_labels)

    scores = all_scores(logits, features, knn, maha)
    for name, s in scores.items():
        rows[f"score_{name}"] = s

    id_mask = (rows["ood_group"] == "id_test").values
    results = []
    for group in EVAL_GROUPS:
        group_mask = (rows["ood_group"] == group).values
        n_ood = int(group_mask.sum())
        if n_ood == 0:
            continue
        for method in scores:
            col = f"score_{method}"
            s_id = rows.loc[id_mask, col].values
            s_ood = rows.loc[group_mask, col].values
            results.append({
                "arch": arch,
                "ood_group": group,
                "method": method,
                "n_id_test": int(id_mask.sum()),
                "n_ood": n_ood,
                "auroc": _auroc(s_id, s_ood),
                "fpr_at_95tpr": _fpr_at_95_tpr(s_id, s_ood),
            })

    out = pd.DataFrame(results)
    report = {
        "arch": arch,
        "n_fit_train": int(fit_mask.sum()),
        "n_id_test": int(id_mask.sum()),
        "groups_evaluated": {g: int((rows["ood_group"] == g).sum()) for g in EVAL_GROUPS},
    }
    return out, report


def write_report_markdown(out: pd.DataFrame, report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Phase 3 OOD evaluation report ({report['arch']})",
        "",
        f"Fit set: {report['n_fit_train']:,} in-distribution train images. "
        f"id_test: {report['n_id_test']:,} images.",
        "",
        "| OOD group | Method | AUROC | FPR@95%TPR | n_ood |",
        "|---|---|---|---|---|",
    ]
    for _, r in out.iterrows():
        lines.append(f"| {r['ood_group']} | {r['method']} | {r['auroc']:.4f} | "
                      f"{r['fpr_at_95tpr']:.4f} | {r['n_ood']:,} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", type=Path, required=True,
                     help="Output dir from croptrust.extract_features (logits.npy, features.npy, rows.csv).")
    ap.add_argument("--ood-manifest", type=Path, default=Path("reports/phase3/ood_manifest.csv"),
                     help="Not read directly (rows.csv already carries ood_group/ood_label); kept for "
                          "provenance/logging symmetry with the other Phase 3 scripts.")
    ap.add_argument("--arch", choices=("convnext", "vit"), required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    args = ap.parse_args()

    out_df, report = evaluate(args.features_dir, args.ood_manifest, args.arch)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    write_report_markdown(out_df, report, args.out_report)
    print(out_df.to_string(index=False))
    print(f"\nWrote {args.out_csv} and {args.out_report}")
