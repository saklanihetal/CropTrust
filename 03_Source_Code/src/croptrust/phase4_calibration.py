"""Phase 4: temperature scaling + split conformal prediction, from cached logits.

Protocol (design sections 3 and 5):
- Temperature T is fitted on pv_val only.
- Conformal thresholds q_hat are fitted on pv_calib only, using temperature-scaled
  probabilities. pv_calib is disjoint from pv_val, so the threshold does not reuse the data
  that fitted T.
- Guaranteed coverage (>= 1 - alpha) applies to pv_test only (exchangeable with pv_calib).
  On ext_pp_apple, coverage is MEASURED under domain shift, not guaranteed.
- OOD sets have no label in the model's label space: only set sizes are reported (large or
  empty sets are a signal that the image is unfamiliar).

Usage:
    python -m croptrust.phase4_calibration --features artifacts/features/convnext --out-dir reports/phase4/convnext
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from croptrust.calibration import calibration_metrics, fit_temperature, reliability
from croptrust.conformal import METHODS, calibrate, predict_sets, set_metrics
from croptrust.eval_sets import EXTERNAL_SETS, OOD_SETS
from croptrust.features import load_cache
from croptrust.ood import softmax

ALPHAS = (0.01, 0.05, 0.10, 0.20)
LABELLED_EVAL = ("pv_val", "pv_calib", "pv_test") + EXTERNAL_SETS


def run(feature_dir: Path, out_dir: Path, alphas=ALPHAS):
    sets, meta = load_cache(feature_dir)
    for req in ("pv_val", "pv_calib", "pv_test"):
        if req not in sets:
            raise SystemExit(f"{req} missing from {feature_dir}; extract it with croptrust.features")
    out_dir.mkdir(parents=True, exist_ok=True)

    T = fit_temperature(sets["pv_val"]["logits"], sets["pv_val"]["labels"])
    cal_rows = []
    for s in LABELLED_EVAL:
        if s not in sets:
            continue
        for name, t in (("uncalibrated", 1.0), ("temperature_scaled", T)):
            cal_rows.append({"set": s, "probabilities": name, "temperature": t,
                             **calibration_metrics(sets[s]["logits"], sets[s]["labels"], t)})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(out_dir / "calibration_metrics.csv", index=False)

    probs = {s: softmax(v["logits"], T) for s, v in sets.items() if s != "pv_train"}
    cp, cy = probs["pv_calib"], sets["pv_calib"]["labels"]
    qhats, conf_rows = {}, []
    for method in METHODS:
        for alpha in alphas:
            q = calibrate(method, cp, cy, alpha)
            qhats[f"{method}@{alpha}"] = q
            for s in [x for x in ("pv_test",) + EXTERNAL_SETS + OOD_SETS if x in probs]:
                labels = sets[s]["labels"] if s in LABELLED_EVAL else None
                m = set_metrics(predict_sets(method, probs[s], q), labels)
                conf_rows.append({"method": method, "alpha": alpha, "target_coverage": 1 - alpha,
                                  "qhat": q, "set": s, **m})
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out_dir / "conformal_metrics.csv", index=False)

    (out_dir / "temperature.json").write_text(json.dumps(
        {"temperature": T, "fitted_on": "pv_val", "n": int(len(sets["pv_val"]["labels"]))}, indent=2),
        encoding="utf-8")
    (out_dir / "conformal_qhat.json").write_text(json.dumps(
        {"fitted_on": "pv_calib", "probabilities": "temperature_scaled", "temperature": T,
         "n_calib": int(len(cy)), "qhat": qhats}, indent=2), encoding="utf-8")

    _plots(sets, T, out_dir)
    _report(meta, T, cal, conf, out_dir)
    return cal, conf


def _plots(sets, T, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [s for s in ("pv_test",) + EXTERNAL_SETS if s in sets]
    fig, axes = plt.subplots(1, len(show), figsize=(5 * len(show), 4.5), squeeze=False)
    for ax, s in zip(axes[0], show):
        for name, t in (("uncalibrated", 1.0), (f"T = {T:.3f}", T)):
            rel = reliability(softmax(sets[s]["logits"], t), sets[s]["labels"], 15, "width")
            ax.plot([r["confidence"] for r in rel], [r["accuracy"] for r in rel], "o-", ms=3, label=name)
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set(title=f"reliability: {s}", xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_reliability.png", dpi=120)
    plt.close(fig)


def _report(meta, T, cal, conf, out_dir):
    L = [f"# Phase 4: temperature scaling and split conformal prediction ({meta['arch']})", "",
         "All numbers below are measured from the cached logits in this run.", "",
         f"- Checkpoint: `{meta['checkpoint']}` (epoch {meta.get('checkpoint_epoch')})",
         f"- **Temperature T = {T:.4f}**, fitted on pv_val by exact NLL minimisation "
         f"({'T > 1: the model was over-confident' if T > 1 else 'T < 1: the model was under-confident'}).",
         "- pv_val numbers are in-sample for T; pv_calib and pv_test are held out.", "",
         "## Calibration", "",
         "| Set | Probabilities | n | Accuracy | Mean conf. | NLL | Brier | ECE (15 equal-width) | ECE (15 equal-mass) | MCE |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cal.to_dict("records"):
        L.append(f"| {r['set']} | {r['probabilities']} | {r['n']:,} | {r['accuracy']:.4f} | "
                 f"{r['mean_confidence']:.4f} | {r['nll']:.4f} | {r['brier']:.4f} | "
                 f"{r['ece_15_width']:.4f} | {r['ece_15_mass']:.4f} | {r['mce_15']:.4f} |")
    L += ["", "## Split conformal prediction (q_hat fitted on pv_calib)", "",
          "Coverage is guaranteed (>= target) only on pv_test. On external sets it is measured under shift.", "",
          "| Method | Target | Set | n | Coverage | Min class coverage | Mean size | Singleton | Empty | Size >= 3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    lab = conf[conf["coverage"].notna()] if "coverage" in conf else conf.iloc[0:0]
    for r in lab.to_dict("records"):
        L.append(f"| {r['method'].upper()} | {r['target_coverage']:.2f} | {r['set']} | {r['n']:,} | "
                 f"{r['coverage']:.4f} | {r['min_class_coverage']:.4f} | {r['mean_size']:.2f} | "
                 f"{r['frac_singleton']:.3f} | {r['frac_empty']:.3f} | {r['frac_size_ge3']:.3f} |")
    unl = conf[conf["coverage"].isna()] if "coverage" in conf else conf
    if len(unl):
        L += ["", "## Prediction-set sizes on OOD sets (no label in the model's label space)", "",
              "| Method | Target | Set | n | Mean size | Singleton | Empty | Size >= 3 |", "|---|---|---|---|---|---|---|---|"]
        for r in unl.to_dict("records"):
            L.append(f"| {r['method'].upper()} | {r['target_coverage']:.2f} | {r['set']} | {r['n']:,} | "
                     f"{r['mean_size']:.2f} | {r['frac_singleton']:.3f} | {r['frac_empty']:.3f} | {r['frac_size_ge3']:.3f} |")
    L += ["", "![reliability](fig_reliability.png)", "",
          "Limitations: the coverage guarantee is marginal (over images and calibration draws), not per class "
          "or per image, and it assumes exchangeability (design section 6.4). A singleton set on an OOD image "
          "is a confident wrong answer: conformal prediction alone does not detect unfamiliar inputs."]
    (out_dir / "phase4_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    a = ap.parse_args(argv)
    run(a.features, a.out_dir, tuple(a.alphas))
    print((a.out_dir / "phase4_report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
