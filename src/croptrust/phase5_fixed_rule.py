"""Phase 5 (revised): certify the two-step rule the app actually uses, instead of eight
single-score thresholds that were never the app's decision rule.

Problem with the original Phase 5 (reports/phase5/all_method_certification.csv):
`select_threshold`'s 5% target risk never binds on in-distribution data (~99.5% accurate), so
the maximum-coverage search always collapses to the single least-familiar calibration score --
a degenerate threshold that happens to pass certification without the target ever constraining
anything (every one of the 8 certified configurations has 100% selection coverage).

The rule certified here instead:
  1. Familiarity gate: k-NN distance (k=10, Phase 3's croptrust.ood_scores), threshold = the 5th
     percentile of the SELECTION half's k-NN scores -- i.e. accept the familiarity of 95% of
     familiar (in-distribution) images, independent of any accuracy target (same quantity as
     the FPR@95%TPR numbers already measured in Phase 3, computed only from familiar images, no
     OOD data involved in setting it).
  2. Answer only if the 95% LAC conformal prediction set (Phase 4's croptrust.conformal) has
     exactly one class; otherwise "Not confident enough".

q_hat is refit on the SELECTION half only (not the full fit_calib split Phase 4 used), because
certifying on the other half of the same data q_hat was fitted on would be optimistic -- Phase
4's own calibration/conformal results are untouched.

Usage:
    python -m croptrust.phase5_fixed_rule --arch convnext
    python -m croptrust.phase5_fixed_rule --arch vit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from croptrust.calibration import softmax
from croptrust.conformal import conformal_quantile, lac_scores, lac_sets
from croptrust.ood_scores import KNNDistanceScorer

SEED = 42
ALPHA = 0.05            # Clopper-Pearson significance AND (1 - LAC target coverage): 95% sets
KNN_FAMILIAR_QUANTILE = 5  # percentile of selection-half scores kept as the familiarity floor

EVAL_GROUPS = (
    "id_test",
    "near_ood",
    "external_plant_pathology",
    "far_ood_cassava",
    "far_ood_digigreen",
    "far_ood_coco",
)


def _clopper_pearson_upper(errors: int, n: int, alpha: float = ALPHA) -> float:
    if n == 0:
        return 1.0
    if errors == n:
        return 1.0
    return float(beta.ppf(1 - alpha, errors + 1, n - errors))


def _stratified_half_split(labels: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Per-class 50/50 split of positional indices into (selection, certification)."""
    rng = np.random.default_rng(seed)
    sel, cert = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        half = len(idx) // 2
        sel.extend(idx[:half])
        cert.extend(idx[half:])
    return np.array(sorted(sel)), np.array(sorted(cert))


def run(features_dir: Path, arch: str, phase4_dir: Path) -> tuple[dict, pd.DataFrame]:
    rows = pd.read_csv(features_dir / "rows.csv", keep_default_na=False, low_memory=False)
    feats = np.load(features_dir / "features.npy")
    logits = np.load(features_dir / "logits.npy")
    assert len(rows) == len(feats) == len(logits), "rows.csv / features.npy / logits.npy out of sync"

    temperature = json.loads((phase4_dir / "temperature.json").read_text())["temperature"]

    fit_train_mask = (rows["ood_group"] == "fit_train").to_numpy()
    knn = KNNDistanceScorer(k=10).fit(feats[fit_train_mask])
    classes = sorted(rows.loc[fit_train_mask, "label"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    calib_mask = (rows["ood_group"] == "fit_calib").to_numpy()
    calib_idx = np.flatnonzero(calib_mask)
    calib_labels = rows.loc[calib_idx, "label"].to_numpy()
    sel_local, cert_local = _stratified_half_split(calib_labels, seed=SEED)
    sel_idx, cert_idx = calib_idx[sel_local], calib_idx[cert_local]

    def encode(idx):
        return rows.loc[idx, "label"].map(class_to_idx).to_numpy()

    def knn_scores(idx):
        return knn.score(feats[idx])

    def probs(idx):
        return softmax(logits[idx], temperature)

    # --- fit the rule on the selection half ---
    sel_knn = knn_scores(sel_idx)
    knn_threshold = float(np.percentile(sel_knn, KNN_FAMILIAR_QUANTILE))

    sel_probs = probs(sel_idx)
    sel_labels = encode(sel_idx)
    qhat = float(conformal_quantile(lac_scores(sel_probs, sel_labels), ALPHA))

    def apply_rule(idx):
        k = knn_scores(idx)
        p = probs(idx)
        sets = lac_sets(p, qhat)
        familiar = k >= knn_threshold
        singleton = sets.sum(axis=1) == 1
        answered = familiar & singleton
        pred = sets.argmax(axis=1)  # valid only where singleton is True
        return answered, pred

    # --- certify on the (disjoint) certification half ---
    cert_answered, cert_pred = apply_rule(cert_idx)
    cert_labels = encode(cert_idx)
    n_answered = int(cert_answered.sum())
    n_errors = int((cert_pred[cert_answered] != cert_labels[cert_answered]).sum())
    upper = _clopper_pearson_upper(n_errors, n_answered)
    certification = {
        "arch": arch,
        "rule": "knn_familiarity_gate + lac_95pct_singleton",
        "seed": SEED,
        "temperature": temperature,
        "knn_threshold": knn_threshold,
        "knn_familiar_quantile": KNN_FAMILIAR_QUANTILE,
        "conformal_qhat": qhat,
        "n_selection": len(sel_idx),
        "n_certification": len(cert_idx),
        "n_answered": n_answered,
        "answer_rate": float(n_answered / len(cert_idx)),
        "n_errors": n_errors,
        "empirical_risk": (n_errors / n_answered) if n_answered else None,
        "risk_upper_bound": upper,
        "target_risk": 0.05,
        "alpha": ALPHA,
        "certified": bool(upper <= 0.05),
    }

    # --- evaluate the fixed rule, unchanged, on every group ---
    eval_rows = []
    for group in EVAL_GROUPS:
        idx = np.flatnonzero((rows["ood_group"] == group).to_numpy())
        if len(idx) == 0:
            continue
        answered, pred = apply_rule(idx)
        entry = {
            "ood_group": group,
            "n": len(idx),
            "n_answered": int(answered.sum()),
            "answer_rate": float(answered.mean()),
        }
        if group == "id_test":
            labels = encode(idx)
            if answered.any():
                entry["accuracy_answered"] = float((pred[answered] == labels[answered]).mean())
            else:
                entry["accuracy_answered"] = None
        eval_rows.append(entry)

    return certification, pd.DataFrame(eval_rows)


def write_report_markdown(cert: dict, out: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Phase 5 (revised): certified two-step rule ({cert['arch']})",
        "",
        "Replaces the 8 single-score thresholds in `all_method_certification.csv`, none of which "
        "was the rule the app (Phase 7) actually uses, and all of which had the 5% target risk "
        "never bind (100% selection coverage every time -- a degenerate threshold).",
        "",
        "**Rule**: familiar (k-NN score >= the 5th percentile of the selection half's familiar "
        "scores) AND the 95% LAC conformal prediction set has exactly one class. Otherwise: "
        "unfamiliar / not confident enough.",
        "",
        f"- k-NN threshold: {cert['knn_threshold']:.4f}",
        f"- Conformal q̂ (fit on the selection half only, not all of fit_calib): {cert['conformal_qhat']:.4f}",
        f"- Temperature (Phase 4): {cert['temperature']:.4f}",
        "",
        "## Certification (on the disjoint certification half)",
        "",
        f"- n = {cert['n_certification']:,}, answered = {cert['n_answered']:,} "
        f"(answer rate {cert['answer_rate']:.1%})",
        f"- errors among answered = {cert['n_errors']}, "
        f"95% Clopper-Pearson upper risk bound = {cert['risk_upper_bound']:.4f} "
        f"(target {cert['target_risk']:.0%})",
        f"- **Certified: {cert['certified']}**",
        "",
        "## Evaluation (fixed rule, no retuning)",
        "",
        "| OOD group | n | Answered | Answer rate | Accuracy (answered) |",
        "|---|---|---|---|---|",
    ]
    for _, r in out.iterrows():
        acc = f"{r['accuracy_answered']:.4f}" if "accuracy_answered" in r and pd.notna(r.get("accuracy_answered")) else "--"
        lines.append(f"| {r['ood_group']} | {r['n']:,} | {r['n_answered']:,} | {r['answer_rate']:.1%} | {acc} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("convnext", "vit"), required=True)
    ap.add_argument("--features-dir", type=Path, default=None,
                     help="defaults to reports/phase3/features/<arch>")
    ap.add_argument("--phase4-dir", type=Path, default=None,
                     help="defaults to reports/phase4/<arch>")
    ap.add_argument("--out-dir", type=Path, default=Path("reports/phase5"))
    args = ap.parse_args()

    features_dir = args.features_dir or Path(f"reports/phase3/features/{args.arch}")
    phase4_dir = args.phase4_dir or Path(f"reports/phase4/{args.arch}")

    cert, out_df = run(features_dir, args.arch, phase4_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"fixed_rule_certification_{args.arch}.json").write_text(
        json.dumps(cert, indent=2), encoding="utf-8")
    out_df.to_csv(args.out_dir / f"fixed_rule_evaluation_{args.arch}.csv", index=False)
    write_report_markdown(cert, out_df, args.out_dir / f"fixed_rule_report_{args.arch}.md")

    print(json.dumps(cert, indent=2))
    print(out_df.to_string(index=False))
