"""Phase 4: temperature scaling, split conformal prediction and selective classification,
computed on CPU from the cached Phase 3 arrays (croptrust.extract_features output).

Data roles (docs/EXPERIMENTAL_DESIGN.md section 3; nothing is fitted on evaluation rows):

| role                         | rows                                              |
|------------------------------|---------------------------------------------------|
| fit the temperature T        | fit_val  (PlantVillage val split, croptrust.val_manifest) |
| fit conformal q_hat          | fit_calib (PlantVillage calib split)              |
| fit k-NN / Mahalanobis       | fit_train (same as Phase 3)                       |
| evaluate, guarantee applies  | id_test                                           |
| evaluate under domain shift  | external_plant_pathology (labels translated via APPROVED pairs) |
| set sizes only (no label)    | near_ood, far_ood_*                               |

Fallback when no validation cache exists (--temperature-on calib_half): fit_calib is split in
two halves by split_group (leakage-safe); T is fitted on one half and q_hat on the other.
The report states which protocol was used.

Usage:
    python -m croptrust.evaluate_calibration --arch convnext \\
        --features-dir reports/phase3/features/convnext \\
        --val-features-dir reports/phase4/features_val/convnext \\
        --out-dir reports/phase4/convnext
    python -m croptrust.evaluate_calibration --compare reports/phase4/convnext reports/phase4/vit \\
        --compare-out reports/phase4/comparison.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from croptrust.calibration import calibration_metrics, fit_temperature, reliability, softmax
from croptrust.conformal import METHODS, calibrate, predict_sets, set_metrics
from croptrust.selective import risk_coverage, selective_metrics

ALPHAS = (0.01, 0.05, 0.10, 0.20)
EXTERNAL = "external_plant_pathology"
OOD_GROUPS = ("near_ood", "far_ood_cassava", "far_ood_digigreen", "far_ood_coco")
SELECTIVE_SCORES = ("softmax", "softmax_T", "energy", "knn_distance", "mahalanobis")


# --------------------------------------------------------------------------- loading
def load_cache(d: Path):
    d = Path(d)
    rows = pd.read_csv(d / "rows.csv", keep_default_na=False)
    logits = np.load(d / "logits.npy")
    feats = np.load(d / "features.npy", mmap_mode="r") if (d / "features.npy").exists() else None
    c2i = json.loads((d / "class_to_idx.json").read_text(encoding="utf-8"))
    if len(rows) != len(logits) or (feats is not None and len(feats) != len(rows)):
        raise ValueError(f"{d}: rows.csv and cached arrays have different lengths")
    return rows, logits, feats, c2i


def approved_pairs(path: Path) -> dict[str, str]:
    c = pd.read_csv(path)
    ok = c[c["status"].astype(str).str.upper().str.startswith("APPROVED")
           & (c["source_dataset"] == "plant_pathology_2020")]
    return dict(zip(ok["source_label"], ok["target_label"]))


def label_indices(rows: pd.DataFrame, c2i: dict, pairs: dict) -> np.ndarray:
    """Class index per row, -1 when the row has no label in the model's label space."""
    lab = rows["label"].astype(str)
    ext = rows["ood_group"] == EXTERNAL
    mapped = np.where(ext, lab.map(pairs).fillna(""), lab)
    y = np.array([c2i.get(l, -1) for l in mapped], dtype=np.int64)
    bad = ext & (y == -1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} external rows have no APPROVED mapping: "
                         f"{sorted(set(lab[bad]))[:5]}")
    return y


def _half(split_group: str) -> int:
    return int(hashlib.md5(split_group.encode("utf-8")).hexdigest(), 16) % 2


def calib_halves(calib_rows: pd.DataFrame, split_csv: Path) -> np.ndarray:
    """Boolean mask over fit_calib rows: True = temperature half, False = conformal half.
    Split by split_group so near-duplicate images never sit in both halves."""
    sg = pd.read_csv(split_csv).set_index("image_id")["split_group"]
    g = calib_rows["image_id"].map(sg)
    if g.isna().any():
        raise ValueError(f"{int(g.isna().sum())} fit_calib rows not found in {split_csv}")
    return g.map(_half).to_numpy() == 0


# --------------------------------------------------------------------------- evaluation
def run(arch: str, features_dir: Path, val_features_dir: Path | None, out_dir: Path,
        correspondence: Path, split_csv: Path, temperature_on: str = "val",
        alphas=ALPHAS, feature_scores: bool = True, knn_k: int = 10) -> dict:
    rows, logits, feats, c2i = load_cache(features_dir)
    y = label_indices(rows, c2i, approved_pairs(correspondence))
    group = rows["ood_group"].to_numpy()
    out_dir.mkdir(parents=True, exist_ok=True)

    sets: dict[str, dict] = {}
    for g in ("fit_calib", "id_test", EXTERNAL) + OOD_GROUPS:
        m = group == g
        if m.any():
            sets[g] = {"logits": logits[m], "y": y[m], "idx": np.flatnonzero(m)}

    # ---- which rows fit T, which fit q_hat
    if temperature_on == "val":
        if val_features_dir is None or not (Path(val_features_dir) / "logits.npy").exists():
            raise SystemExit("No validation cache. Extract it (see README, Phase 4) or pass "
                             "--temperature-on calib_half.")
        vrows, vlogits, _, vc2i = load_cache(val_features_dir)
        if vc2i != c2i:
            raise ValueError("validation cache was made with a different class_to_idx (different checkpoint?)")
        sets["fit_val"] = {"logits": vlogits, "y": label_indices(vrows, c2i, {})}
        t_fit, q_fit = sets["fit_val"], sets["fit_calib"]
        protocol = "T fitted on fit_val (PlantVillage val split); q_hat fitted on fit_calib."
    elif temperature_on == "calib_half":
        h = calib_halves(rows[group == "fit_calib"].reset_index(drop=True), split_csv)
        c = sets["fit_calib"]
        t_fit = {"logits": c["logits"][h], "y": c["y"][h]}
        q_fit = {"logits": c["logits"][~h], "y": c["y"][~h]}
        sets["fit_calib_T_half"], sets["fit_calib_q_half"] = t_fit, q_fit
        protocol = (f"Fallback: fit_calib split by split_group; T fitted on {int(h.sum()):,} images, "
                    f"q_hat on the other {int((~h).sum()):,}.")
    else:
        raise ValueError(temperature_on)

    T = fit_temperature(t_fit["logits"], t_fit["y"])

    # ---- 4.1 calibration
    cal_rows = []
    for g in ("fit_val", "fit_calib_T_half", "fit_calib", "fit_calib_q_half", "id_test", EXTERNAL):
        if g not in sets:
            continue
        for name, t in (("uncalibrated", 1.0), ("temperature_scaled", T)):
            cal_rows.append({"group": g, "probabilities": name, "temperature": t,
                             **calibration_metrics(sets[g]["logits"], sets[g]["y"], t)})
    cal = pd.DataFrame(cal_rows)
    cal.to_csv(out_dir / "calibration_metrics.csv", index=False)

    # ---- 4.2 split conformal
    probs = {g: softmax(s["logits"], T) for g, s in sets.items()}
    qp = softmax(q_fit["logits"], T)
    conf_rows, qhats = [], {}
    for method in METHODS:
        for a in alphas:
            q = calibrate(method, qp, q_fit["y"], a)
            qhats[f"{method}@{a}"] = q
            for g in ("id_test", EXTERNAL) + OOD_GROUPS:
                if g not in sets:
                    continue
                labelled = g in ("id_test", EXTERNAL)
                m = set_metrics(predict_sets(method, probs[g], q), sets[g]["y"] if labelled else None)
                conf_rows.append({"method": method, "alpha": a, "target_coverage": 1 - a, "qhat": q,
                                  "group": g, **m})
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out_dir / "conformal_metrics.csv", index=False)

    # ---- 4.3 selective classification
    scores = {g: {} for g in ("id_test", EXTERNAL) if g in sets}
    for g in scores:
        lo = sets[g]["logits"]
        scores[g]["softmax"] = softmax(lo).max(1)
        scores[g]["softmax_T"] = probs[g].max(1)
        z = lo.astype(np.float64)
        mx = z.max(1, keepdims=True)
        scores[g]["energy"] = (mx.squeeze(1) + np.log(np.exp(z - mx).sum(1)))  # -E(x), T = 1
    if feature_scores and feats is not None:
        from croptrust.ood_scores import KNNDistanceScorer, MahalanobisScorer

        tr = group == "fit_train"
        ftr = np.asarray(feats[tr])
        knn = KNNDistanceScorer(k=knn_k).fit(ftr)
        maha = MahalanobisScorer().fit(ftr, rows.loc[tr, "label"].to_numpy())
        for g in scores:
            fg = np.asarray(feats[sets[g]["idx"]])
            scores[g]["knn_distance"] = knn.score(fg)
            scores[g]["mahalanobis"] = maha.score(fg)
    sel_rows, curves = [], {}
    for g, sc in scores.items():
        correct = (sets[g]["logits"].argmax(1) == sets[g]["y"]).astype(float)
        for name, s in sc.items():
            sel_rows.append({"group": g, "score": name, **selective_metrics(s, correct)})
            curves[(g, name)] = risk_coverage(s, correct)
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(out_dir / "selective_metrics.csv", index=False)

    # ---- artefacts
    acc = {g: float((sets[g]["logits"].argmax(1) == sets[g]["y"]).mean())
           for g in ("id_test", EXTERNAL) if g in sets}
    (out_dir / "temperature.json").write_text(json.dumps(
        {"arch": arch, "temperature": T, "protocol": protocol, "n_fit": int(len(t_fit["y"]))}, indent=2),
        encoding="utf-8")
    (out_dir / "conformal_qhat.json").write_text(json.dumps(
        {"arch": arch, "temperature": T, "n_calib": int(len(q_fit["y"])), "qhat": qhats}, indent=2),
        encoding="utf-8")
    summary = _summary(arch, T, protocol, acc, sets, cal, conf, sel)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plots(arch, sets, T, curves, out_dir)
    _report(arch, T, protocol, acc, sets, cal, conf, sel, out_dir)
    return summary


def _pick(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= np.isclose(df[k], v) if isinstance(v, float) else (df[k] == v).to_numpy()
    r = df[m]
    return r.iloc[0].to_dict() if len(r) else None


def _summary(arch, T, protocol, acc, sets, cal, conf, sel) -> dict:
    s = {"arch": arch, "temperature": T, "protocol": protocol, "accuracy": acc,
         "n": {g: int(len(v["y"])) for g, v in sets.items()}, "calibration": {}, "conformal": {},
         "selective": {}}
    for g in ("id_test", EXTERNAL):
        for p in ("uncalibrated", "temperature_scaled"):
            r = _pick(cal, group=g, probabilities=p)
            if r:
                s["calibration"][f"{g}/{p}"] = {k: r[k] for k in ("ece_15_width", "nll", "brier", "mean_confidence")}
    for method in ("lac", "aps"):
        for a in (0.05, 0.10):
            for g in ("id_test", EXTERNAL, "near_ood"):
                r = _pick(conf, method=method, alpha=a, group=g)
                if r:
                    s["conformal"][f"{method}@{a}/{g}"] = {k: r.get(k) for k in ("coverage", "mean_size", "frac_singleton")}
    for r in sel.to_dict("records"):
        s["selective"][f"{r['group']}/{r['score']}"] = {k: r[k] for k in ("aurc", "eaurc", "acc@90%cov", "cov@1%risk")}
    return s


def _plots(arch, sets, T, curves, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [g for g in ("id_test", EXTERNAL) if g in sets]
    fig, axes = plt.subplots(1, len(show), figsize=(5.5 * len(show), 4.5), squeeze=False)
    for ax, g in zip(axes[0], show):
        for name, t in (("uncalibrated", 1.0), (f"T = {T:.3f}", T)):
            rel = reliability(softmax(sets[g]["logits"], t), sets[g]["y"], 15, "width")
            ax.plot([r["confidence"] for r in rel], [r["accuracy"] for r in rel], "o-", ms=3, label=name)
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set(title=f"{arch}: reliability, {g}", xlabel="confidence", ylabel="accuracy",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig_reliability.png", dpi=120)
    plt.close(fig)

    groups = sorted({g for g, _ in curves})
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4.5), squeeze=False)
    for ax, g in zip(axes[0], groups):
        for (gg, name), (cov, risk) in curves.items():
            if gg == g:
                ax.plot(cov, risk, label=name, lw=1.2)
        ax.set(title=f"{arch}: risk-coverage, {g}", xlabel="coverage", ylabel="error among accepted")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_risk_coverage.png", dpi=120)
    plt.close(fig)


def _report(arch, T, protocol, acc, sets, cal, conf, sel, out_dir):
    L = [f"# Phase 4 report ({arch})", "",
         "Every number below is computed from the cached Phase 3 logits/features in this run.", "",
         f"- Protocol: {protocol}",
         f"- **Temperature T = {T:.4f}** "
         f"({'> 1: the raw model was over-confident' if T > 1 else '< 1: the raw model was under-confident'}).",
         "- Accuracy (unchanged by T): " + ", ".join(f"{g} {v:.4f}" for g, v in acc.items()),
         f"- Rows: " + ", ".join(f"{g} {len(v['y']):,}" for g, v in sets.items()), "",
         "## 4.1 Calibration", "",
         "fit_val / T-half numbers are in-sample for T. ECE uses 15 equal-width bins (Guo et al. 2017).", "",
         "| Group | Probabilities | n | Accuracy | Mean conf. | ECE | ECE (equal-mass) | NLL | Brier |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in cal.to_dict("records"):
        L.append(f"| {r['group']} | {r['probabilities']} | {r['n']:,} | {r['accuracy']:.4f} | "
                 f"{r['mean_confidence']:.4f} | {r['ece_15_width']:.4f} | {r['ece_15_mass']:.4f} | "
                 f"{r['nll']:.4f} | {r['brier']:.4f} |")
    L += ["", "## 4.2 Split conformal prediction", "",
          "Coverage is guaranteed (>= target, marginally) on id_test only. On the external set it is "
          "measured under domain shift. `aps` = cumulative mass including the true class (conservative); "
          "`aps_rand` = randomised APS.", "",
          "| Method | Target | Group | n | Coverage | Min class cov. | Mean size | Singleton | Empty |",
          "|---|---|---|---|---|---|---|---|---|"]
    lab = conf[conf["coverage"].notna()] if "coverage" in conf else conf.iloc[0:0]
    for r in lab.to_dict("records"):
        L.append(f"| {r['method']} | {r['target_coverage']:.2f} | {r['group']} | {r['n']:,} | "
                 f"{r['coverage']:.4f} | {r['min_class_coverage']:.4f} | {r['mean_size']:.2f} | "
                 f"{r['frac_singleton']:.3f} | {r['frac_empty']:.3f} |")
    unl = conf[conf["coverage"].isna()] if "coverage" in conf else conf
    if len(unl):
        L += ["", "### Set sizes on OOD groups (no label in the model's label space)", "",
              "A singleton set on an OOD image is a confident wrong answer; large sets signal unfamiliarity.", "",
              "| Method | Target | Group | n | Mean size | Singleton | Size >= 3 |", "|---|---|---|---|---|---|---|"]
        for r in unl.to_dict("records"):
            L.append(f"| {r['method']} | {r['target_coverage']:.2f} | {r['group']} | {r['n']:,} | "
                     f"{r['mean_size']:.2f} | {r['frac_singleton']:.3f} | {r['frac_size_ge3']:.3f} |")
    L += ["", "## 4.3 Selective classification", "",
          "AURC: lower is better. E-AURC removes the part due to the error rate itself.", "",
          "| Group | Score | n | Accuracy | AURC | E-AURC | Acc @80% | Acc @90% | Acc @95% | Cov @1% risk | Cov @0.5% risk |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sel.to_dict("records"):
        L.append(f"| {r['group']} | {r['score']} | {r['n']:,} | {r['accuracy']:.4f} | {r['aurc']:.5f} | "
                 f"{r['eaurc']:.5f} | {r['acc@80%cov']:.4f} | {r['acc@90%cov']:.4f} | {r['acc@95%cov']:.4f} | "
                 f"{r['cov@1%risk']:.3f} | {r['cov@0.5%risk']:.3f} |")
    L += ["", "![reliability](fig_reliability.png)", "", "![risk-coverage](fig_risk_coverage.png)", "",
          "Limitations: id_test accuracy is near ceiling, so it has few errors and its ECE/AURC estimates rest "
          "on a small number of mistakes; the external set is the more informative test. Conformal coverage is "
          "marginal, not per class, and assumes exchangeability (design section 6)."]
    (out_dir / f"phase4_report_{arch}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- comparison
def compare(dirs: list[Path], out: Path) -> str:
    S = [json.loads((Path(d) / "summary.json").read_text(encoding="utf-8")) for d in dirs]
    names = [s["arch"] for s in S]

    def row(label, get):
        vals = []
        for s in S:
            try:
                v = get(s)
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            except (KeyError, TypeError):
                vals.append("n/a")
        return f"| {label} | " + " | ".join(vals) + " |"

    L = ["# Phase 4 comparison", "", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names),
         row("Protocol", lambda s: s["protocol"].split(";")[0]),
         row("Temperature T", lambda s: s["temperature"])]
    for g in ("id_test", EXTERNAL):
        L.append(row(f"Accuracy, {g}", lambda s, g=g: s["accuracy"][g]))
        for p in ("uncalibrated", "temperature_scaled"):
            for k in ("ece_15_width", "nll"):
                L.append(row(f"{k.split('_')[0].upper()} {p}, {g}", lambda s, g=g, p=p, k=k: s["calibration"][f"{g}/{p}"][k]))
    for method in ("lac", "aps"):
        for a in (0.10, 0.05):
            for g in ("id_test", EXTERNAL):
                L.append(row(f"{method.upper()} coverage (target {1 - a:.2f}), {g}",
                             lambda s, m=method, a=a, g=g: s["conformal"][f"{m}@{a}/{g}"]["coverage"]))
                L.append(row(f"{method.upper()} mean set size (target {1 - a:.2f}), {g}",
                             lambda s, m=method, a=a, g=g: s["conformal"][f"{m}@{a}/{g}"]["mean_size"]))
    for g in ("id_test", EXTERNAL):
        for sc in SELECTIVE_SCORES:
            L.append(row(f"AURC {sc}, {g}", lambda s, g=g, sc=sc: s["selective"][f"{g}/{sc}"]["aurc"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("convnext", "vit"))
    ap.add_argument("--features-dir", type=Path, help="Phase 3 cache: logits.npy, features.npy, rows.csv, class_to_idx.json")
    ap.add_argument("--val-features-dir", type=Path, help="extract_features output for reports/phase4/val_manifest.csv")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--temperature-on", choices=("val", "calib_half"), default="val")
    ap.add_argument("--correspondence", type=Path, default=Path("configs/label_correspondence.csv"))
    ap.add_argument("--split-csv", type=Path, default=Path("reports/splits/plantvillage_indist_splits.csv"))
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--no-feature-scores", action="store_true", help="skip k-NN/Mahalanobis in 4.3 (faster)")
    ap.add_argument("--compare", type=Path, nargs="+", help="Phase 4 output dirs to compare side by side")
    ap.add_argument("--compare-out", type=Path, default=Path("reports/phase4/comparison.md"))
    a = ap.parse_args(argv)

    if a.compare:
        print(compare(a.compare, a.compare_out))
        return 0
    if not (a.arch and a.features_dir and a.out_dir):
        ap.error("--arch, --features-dir and --out-dir are required (or use --compare)")
    s = run(a.arch, a.features_dir, a.val_features_dir, a.out_dir, a.correspondence, a.split_csv,
            a.temperature_on, tuple(a.alphas), not a.no_feature_scores)
    print((a.out_dir / f"phase4_report_{a.arch}.md").read_text(encoding="utf-8"))
    print(f"T = {s['temperature']:.4f}; outputs in {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
