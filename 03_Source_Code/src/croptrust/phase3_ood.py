"""Phase 3: evaluate MSP, energy, k-NN and Mahalanobis OOD detection from cached features.

Protocol (fixed before looking at any OOD result):
- kNN and Mahalanobis are fitted on pv_train features only.
- Hyper-parameters are fixed a priori: energy T = 1 (Liu et al.), k = 50 (Sun et al.),
  Mahalanobis on raw penultimate features (Lee et al.). No OOD data is used to choose
  anything. A k sensitivity table is reported for transparency, NOT used for selection.
- Metrics compare pv_test (ID, positive) against each OOD set.
- The operating threshold for "flag rates" keeps 95% of pv_val images (val, not test, so
  the threshold does not reuse the evaluation data).
- External label-compatible data (ext_pp_apple) is NOT OOD by definition; only its flag rate is
  reported, as a measure of how strongly the domain shift alone triggers each detector.

Usage:
    python -m croptrust.phase3_ood --features artifacts/features/convnext --out-dir reports/phase3/convnext
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from croptrust.eval_sets import EXTERNAL_SETS, OOD_KIND, OOD_SETS
from croptrust.features import load_cache
from croptrust.ood import KNNScorer, MahalanobisScorer, energy_score, msp_score
from croptrust.ood_metrics import evaluate, threshold_at_tpr

DETECTORS = ("msp", "energy", "knn", "mahalanobis")
K_SENSITIVITY = (1, 5, 10, 20, 50, 100, 200)


def compute_scores(sets: dict, k: int = 50, maha_normalise: bool = False):
    n_classes = int(sets["pv_train"]["logits"].shape[1])
    tr = sets["pv_train"]
    knn = KNNScorer(k=k).fit(tr["features"])
    maha = MahalanobisScorer(normalise=maha_normalise).fit(tr["features"], tr["labels"], n_classes)
    scores = {}
    for name, s in sets.items():
        if name == "pv_train":
            continue
        scores[name] = {"msp": msp_score(s["logits"]), "energy": energy_score(s["logits"]),
                        "knn": knn.score(s["features"]), "mahalanobis": maha.score(s["features"])}
    return scores, knn


def run(feature_dir: Path, out_dir: Path, k: int = 50, n_boot: int = 1000, maha_normalise: bool = False):
    sets, meta = load_cache(feature_dir)
    for req in ("pv_train", "pv_val", "pv_test"):
        if req not in sets:
            raise SystemExit(f"{req} missing from {feature_dir}; extract it with croptrust.features")
    out_dir.mkdir(parents=True, exist_ok=True)
    scores, knn = compute_scores(sets, k, maha_normalise)

    ood_present = [s for s in OOD_SETS if s in scores]
    rows = []
    for s in ood_present:
        for d in DETECTORS:
            m = evaluate(scores["pv_test"][d], scores[s][d], n_boot=n_boot)
            rows.append({"ood_set": s, "ood_kind": OOD_KIND[s], "detector": d,
                         "n_id": len(scores["pv_test"][d]), "n_ood": len(scores[s][d]), **m})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "ood_metrics.csv", index=False)

    # flag rate at the val-derived 95%-TPR threshold, for every set (ID, external, OOD)
    thr = {d: threshold_at_tpr(scores["pv_val"][d], 0.95) for d in DETECTORS}
    flag = pd.DataFrame([{"set": s, "n": len(scores[s]["msp"]),
                          **{d: float((scores[s][d] < thr[d]).mean()) for d in DETECTORS}}
                         for s in scores])
    flag.to_csv(out_dir / "flag_rates_at_val_tpr95.csv", index=False)

    # k sensitivity (transparency only)
    sens = []
    ks = [kk for kk in K_SENSITIVITY if kk <= len(sets["pv_train"]["features"])]
    id_k = knn.score_many_k(sets["pv_test"]["features"], ks)
    for s in ood_present:
        ood_k = knn.score_many_k(sets[s]["features"], ks)
        for kk in ks:
            m = evaluate(id_k[kk], ood_k[kk], n_boot=0)
            sens.append({"ood_set": s, "k": kk, "auroc": m["auroc"], "fpr95": m["fpr95"]})
    pd.DataFrame(sens).to_csv(out_dir / "knn_k_sensitivity.csv", index=False)

    np.savez_compressed(out_dir / "scores.npz",
                        **{f"{s}__{d}": v for s, dd in scores.items() for d, v in dd.items()})
    (out_dir / "thresholds_val_tpr95.json").write_text(json.dumps(thr, indent=2), encoding="utf-8")

    acc = {s: float((sets[s]["logits"].argmax(1) == sets[s]["labels"]).mean())
           for s in ("pv_test",) + EXTERNAL_SETS if s in sets}
    _plots(scores, ood_present, out_dir)
    _report(meta, metrics, flag, pd.DataFrame(sens), acc, k, n_boot, maha_normalise, out_dir)
    return metrics


def _plots(scores, ood_present, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extra = [s for s in EXTERNAL_SETS if s in scores]
    fig, axes = plt.subplots(1, len(DETECTORS), figsize=(5 * len(DETECTORS), 4))
    for ax, d in zip(axes, DETECTORS):
        allv = np.concatenate([scores[s][d] for s in ["pv_test"] + extra + ood_present])
        lo, hi = np.quantile(allv, [0.005, 0.995])
        bins = np.linspace(lo, hi, 60)
        for s in ["pv_test"] + extra + ood_present:
            ax.hist(np.clip(scores[s][d], lo, hi), bins=bins, density=True, histtype="step",
                    lw=1.5 if s == "pv_test" else 1, label=s)
        ax.set_title(d)
        ax.set_xlabel("score (higher = more familiar)")
    axes[0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_score_histograms.png", dpi=120)
    plt.close(fig)


def _fmt_ci(r, key):
    lo, hi = r.get(f"{key}_ci_low"), r.get(f"{key}_ci_high")
    if lo is None or pd.isna(lo):
        return f"{r[key]:.3f}"
    return f"{r[key]:.3f} [{lo:.3f}, {hi:.3f}]"


def _report(meta, metrics, flag, sens, acc, k, n_boot, maha_normalise, out_dir):
    L = [f"# Phase 3: OOD detection ({meta['arch']}, `{meta['model_name']}`)", "",
         "All numbers below are measured from the cached features in this run.", "",
         f"- Checkpoint: `{meta['checkpoint']}` (epoch {meta.get('checkpoint_epoch')}, "
         f"SHA-256 `{meta['checkpoint_sha256'][:16]}...`)",
         f"- Fixed a priori: energy T = 1, k = {k}, Mahalanobis on "
         f"{'L2-normalised' if maha_normalise else 'raw'} penultimate features, shared covariance.",
         "- kNN and Mahalanobis fitted on pv_train only. ID reference = pv_test. "
         + (f"95% bootstrap CIs from {n_boot} resamples." if n_boot else "No bootstrap CIs."),
         f"- Sanity check, top-1 accuracy: " + ", ".join(f"{s} {v:.4f}" for s, v in acc.items()), ""]
    for s, g in metrics.groupby("ood_set", sort=False):
        L += [f"## {s} ({g['ood_kind'].iloc[0]}, n_ood = {g['n_ood'].iloc[0]:,}, n_id = {g['n_id'].iloc[0]:,})", "",
              "| Detector | AUROC [95% CI] | FPR@95%TPR [95% CI] | AUPR-In | AUPR-Out |", "|---|---|---|---|---|"]
        for r in g.to_dict("records"):
            L.append(f"| {r['detector']} | {_fmt_ci(r, 'auroc')} | {_fmt_ci(r, 'fpr95')} | "
                     f"{r['aupr_in']:.3f} | {r['aupr_out']:.3f} |")
        L.append("")
    L += ["## Flag rate at the pv_val 95%-TPR threshold", "",
          "Fraction of each set flagged as unfamiliar. For pv_* it should be about 5%; for ext_pp_apple "
          "(label-compatible, only the domain differs) a high rate means the detector reacts to the "
          "capture conditions, not to novelty (design limitation 2).", "",
          "| Set | n | " + " | ".join(DETECTORS) + " |", "|---|---|" + "---|" * len(DETECTORS)]
    for r in flag.to_dict("records"):
        L.append(f"| {r['set']} | {r['n']:,} | " + " | ".join(f"{r[d]:.3f}" for d in DETECTORS) + " |")
    if len(sens):
        piv = sens.pivot(index="ood_set", columns="k", values="auroc")
        L += ["", "## kNN AUROC vs k (sensitivity only; k was fixed in advance)", "",
              "| OOD set | " + " | ".join(f"k={c}" for c in piv.columns) + " |",
              "|---|" + "---|" * len(piv.columns)]
        for s, r in piv.iterrows():
            L.append(f"| {s} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")
    L += ["", "![score histograms](fig_score_histograms.png)", "",
          "Limitation (design section 6.2): every external set differs from PlantVillage in capture "
          "conditions as well as content, so far-OOD AUROC alone cannot separate 'new crop' from "
          "'not a lab photo'. Compare with near_ood_pv_heldout (same capture conditions, new disease)."]
    (out_dir / "ood_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--maha-normalise", action="store_true")
    a = ap.parse_args(argv)
    m = run(a.features, a.out_dir, a.k, a.n_boot, a.maha_normalise)
    print((a.out_dir / "ood_report.md").read_text(encoding="utf-8"))
    print(f"{len(m)} metric rows written to {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
