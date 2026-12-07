"""Figures and a markdown report for the final evaluation (reads reports/final_eval/<arch>/metrics.json).

Figures need only logits and labels, so they are cheap; the k-NN/Mahalanobis numbers come from
metrics.json written by croptrust.final_evaluation.

Usage:
    python -m croptrust.final_eval_report --cache convnext=<phase3 cache> --cache vit=<phase3 cache>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .calibration import softmax  # noqa: E402

NAMES = {"convnext": "ConvNeXt-Tiny", "vit": "ViT-Small"}
COL = {"convnext": "#2a78d6", "vit": "#e8853d"}
SETS = {"near_ood": "Near-OOD (unseen diseases)", "external_plant_pathology": "Plant Pathology (field)",
        "far_ood_cassava": "Cassava", "far_ood_digigreen": "Digital Green", "far_ood_coco": "COCO (no plants)"}
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def short(c: str) -> str:
    crop, cond = c.split("___")
    crop = crop.split("_(")[0].split(",")[0].replace("_", " ")
    cond = cond.replace("_", " ").replace("(including sour)", "").strip()
    cond = {"Cercospora leaf spot Gray leaf spot": "Gray leaf spot", "Leaf blight (Isariopsis Leaf Spot)": "Leaf blight",
            "Haunglongbing (Citrus greening)": "Citrus greening", "Spider mites Two-spotted spider mite": "Spider mites",
            "Tomato Yellow Leaf Curl Virus": "Yellow leaf curl", "Tomato mosaic virus": "Mosaic virus"}.get(cond, cond)
    return f"{crop} – {cond}"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def fig_confusion(out: Path, ev: Path, archs):
    for a in archs:
        C = pd.read_csv(ev / a / "confusion_test.csv", index_col=0)
        lab = [short(c) for c in C.index]
        C = C.to_numpy()
        n = len(lab)
        R = C / C.sum(1, keepdims=True) * 100
        fig, ax = plt.subplots(figsize=(11, 10), dpi=200)
        im = ax.imshow(R, cmap=BLUES, vmin=0, vmax=100)
        for i in range(n):
            for j in range(n):
                if C[i, j]:
                    ax.text(j, i, str(C[i, j]), ha="center", va="center", fontsize=5,
                            color="white" if R[i, j] > 55 else "#1a1a1a")
        ax.set_xticks(range(n), lab, rotation=90, fontsize=6.5)
        ax.set_yticks(range(n), lab, fontsize=6.5)
        ax.set_xlabel("Predicted condition")
        ax.set_ylabel("True condition")
        acc = np.trace(C) / C.sum()
        ax.set_title(f"{NAMES[a]}: PlantVillage test, {C.sum():,} images, accuracy {acc*100:.2f}%, "
                     f"{C.sum()-np.trace(C)} errors", loc="left", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01).set_label("% of true class")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{a}.png")
        plt.close(fig)


def fig_per_class_f1(out: Path, ev: Path, archs):
    dfs = {a: pd.read_csv(ev / a / "per_class_test.csv") for a in archs}
    lab = [short(c) for c in dfs[archs[0]]["class"]]
    y = np.arange(len(lab))
    fig, ax = plt.subplots(figsize=(7, 9), dpi=200)
    h = 0.38
    for k, a in enumerate(archs):
        ax.barh(y + (k - 0.5) * h, dfs[a]["f1"], height=h - 0.04, color=COL[a], label=NAMES[a])
    ax.set_yticks(y, lab, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0.80, 1.0)
    ax.set_xlabel("F1 score (PlantVillage test)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    ax.set_title("Per-class F1 on PlantVillage test (x-axis starts at 0.80)", loc="left", fontsize=10, pad=22)
    fig.tight_layout()
    fig.savefig(out / "per_class_f1.png")
    plt.close(fig)


def _reliability(p, y, bins=15):
    conf, correct = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    xs, accs, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.sum():
            xs.append(conf[m].mean()); accs.append(correct[m].mean()); ns.append(m.sum())
    return np.array(xs), np.array(accs), np.array(ns)


def fig_reliability(out: Path, data):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=200, sharey=True)
    for ax, (setname, title) in zip(axes, [("test", "PlantVillage test"), ("pp", "Plant Pathology field photos")]):
        ax.plot([0, 1], [0, 1], color="#9a9a9a", lw=1, ls="--", label="Perfect calibration")
        for a, d in data.items():
            L, y, T = d[setname]
            for t, ls, tag in [(1.0, ":", "before"), (T, "-", "after")]:
                x, acc, n = _reliability(softmax(L, t), y)
                keep = n >= 20  # bins with a handful of images are noise
                x, acc = x[keep], acc[keep]
                ax.plot(x, acc, ls, color=COL[a], lw=2 if ls == "-" else 1.4, marker="o", ms=3,
                        label=f"{NAMES[a]}, {tag} T")
        ax.set_title(f"{title} (bins with at least 20 images)", loc="left", fontsize=9)
        ax.set_xlabel("Confidence")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        _style(ax)
    axes[0].set_ylabel("Accuracy")
    axes[1].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "reliability.png")
    plt.close(fig)


def fig_risk_coverage(out: Path, data):
    fig, ax = plt.subplots(figsize=(5.5, 4), dpi=200)
    for a, d in data.items():
        L, y, T = d["test"]
        p = softmax(L, T)
        order = np.argsort(-p.max(1))
        err = (p.argmax(1) != y)[order]
        cov = np.arange(1, len(err) + 1) / len(err)
        ax.plot(cov * 100, np.cumsum(err) / np.arange(1, len(err) + 1) * 100, color=COL[a], lw=2, label=NAMES[a])
    ax.set_xlabel("Coverage: share of test images answered (%)")
    ax.set_ylabel("Error rate among answered (%)")
    ax.set_title("Risk-coverage on PlantVillage test (ranked by calibrated MSP)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "risk_coverage.png")
    plt.close(fig)


def fig_answer_rate(out: Path, ev: Path, archs):
    order = ["id_test"] + list(SETS)
    labels = ["Familiar test"] + [SETS[s].split(" (")[0] for s in SETS]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    w = 0.38
    for k, a in enumerate(archs):
        t = pd.read_csv(ev / a / "trust_outcomes.csv").set_index("set").loc[order]
        v = t["answer_rate"].to_numpy() * 100
        bars = ax.bar(x + (k - 0.5) * w, v, width=w - 0.04, color=COL[a], label=NAMES[a])
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Answered (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Certified two-step rule: share of images answered per set (only the first should be high)",
                 loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "answer_rate.png")
    plt.close(fig)


def pct(v, d=2):
    return "--" if v is None else f"{v*100:.{d}f}%"


def write_report(ev: Path, archs, phase9: Path) -> str:
    M = {a: json.loads((ev / a / "metrics.json").read_text()) for a in archs}
    hdr = "| Metric | " + " | ".join(NAMES[a] for a in archs) + " |\n|---|" + "---|" * len(archs) + "\n"
    row = lambda name, f: f"| {name} | " + " | ".join(f(M[a]) for a in archs) + " |\n"
    L = ["# Final evaluation\n",
         "All numbers recomputed in one pass by `croptrust.final_evaluation` from the cached features and logits "
         "(Phase 3 cache) and the Phase 4 temperature; the certified rule is re-fitted exactly as in Phase 5. "
         "Farm-level numbers are from Phase 9 (`reports/phase9/`).\n",
         "## 1. Classification, PlantVillage test (4,962 images, 34 classes, no abstention)\n", hdr]
    c = lambda m, k: m["classification"]["plantvillage_test"][k]
    for name, k in [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"), ("Top-3 accuracy", "top3_accuracy"),
                    ("Top-5 accuracy", "top5_accuracy"), ("Macro precision", "macro_precision"), ("Macro recall", "macro_recall"),
                    ("Macro F1", "macro_f1"), ("Weighted precision", "weighted_precision"), ("Weighted recall", "weighted_recall"),
                    ("Weighted F1", "weighted_f1")]:
        L.append(row(name, lambda m, k=k: pct(c(m, k))))
    L.append(row("Cohen's kappa", lambda m: f"{c(m,'cohen_kappa'):.4f}"))
    L.append(row("Matthews corr. coef. (MCC)", lambda m: f"{c(m,'mcc'):.4f}"))
    L.append(row("Macro one-vs-rest AUROC", lambda m: f"{c(m,'macro_ovr_auroc'):.5f}"))
    L.append(row("Errors", lambda m: str(c(m, "errors"))))
    for a in archs:
        pc = pd.read_csv(ev / a / "per_class_test.csv").sort_values("f1").head(3)
        worst = "; ".join(f"{short(r['class'])} F1 {r['f1']:.3f} (P {r['precision']:.3f}, R {r['recall']:.3f})"
                          for _, r in pc.iterrows())
        L.append(f"\n{NAMES[a]} lowest per-class F1: {worst}.")
    L.append("\nPer-class precision/recall/F1: `per_class_test.csv`; confusion matrix: `confusion_test.csv`, "
             "`confusion_<arch>.png`.\n")

    L += ["\n## 2. Classification, Plant Pathology field photos (1,214 apple scab / cedar rust, trained classes)\n", hdr]
    f = lambda m, k: m["classification"]["plant_pathology_field"][k]
    for name, k in [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"), ("Top-3 accuracy", "top3_accuracy"),
                    ("Macro precision", "macro_precision"), ("Macro recall", "macro_recall"), ("Macro F1", "macro_f1")]:
        L.append(row(name, lambda m, k=k: pct(f(m, k))))
    L.append(row("Cohen's kappa", lambda m: f"{f(m,'cohen_kappa'):.3f}"))
    L.append(row("MCC", lambda m: f"{f(m,'mcc'):.3f}"))
    L.append("\nPrecision and F1 are averaged over the two true classes only; predictions into the other 32 classes "
             "count as misses (lower recall), not as false positives of scab or rust, which is why precision is high "
             "while recall is about 47%.\n")

    L += ["\n## 3. Calibration (before -> after temperature scaling)\n", hdr]
    for setn, lbl in [("plantvillage_test", "PV test"), ("plant_pathology_field", "Plant Path.")]:
        for k, nm in [("ece", "ECE (15 bins)"), ("adaptive_ece", "Adaptive ECE"), ("mce", "MCE"), ("nll", "NLL"), ("brier", "Brier")]:
            L.append(row(f"{lbl}: {nm}", lambda m, k=k, s=setn:
                         f"{m['calibration'][s+'_before'][k]:.4f} -> {m['calibration'][s+'_after'][k]:.4f}"))
    L.append(row("Temperature T", lambda m: f"{m['temperature']:.4f}"))

    L += ["\n## 4. Error detection (correct vs. wrong predictions, PlantVillage test)\n",
          "| Score | " + " | ".join(f"{NAMES[a]} AUROC | {NAMES[a]} AURC" for a in archs) + " |\n|---|" + "---|---|" * len(archs) + "\n"]
    for s in ["msp", "energy", "knn", "mahalanobis"]:
        L.append(f"| {s} | " + " | ".join(
            f"{M[a]['error_detection']['plantvillage_test'][s]['auroc_correct_vs_wrong']:.4f} | "
            f"{M[a]['error_detection']['plantvillage_test'][s]['aurc']*1000:.3f}e-3" for a in archs) + " |\n")

    L.append("\n## 5. Familiarity detection: familiar test vs. each unfamiliar set\n")
    for a in archs:
        L += [f"\n**{NAMES[a]}** (AUROC / AUPR-in / AUPR-out / FPR@95)\n\n",
              "| Score | " + " | ".join(SETS.values()) + " |\n|---|" + "---|" * len(SETS) + "\n"]
        for s in ["msp", "energy", "knn", "mahalanobis"]:
            cells = []
            for g in SETS:
                d = M[a]["familiarity_detection"][g][s]
                cells.append(f"{d['auroc']:.3f} / {d['aupr_in']:.3f} / {d['aupr_out']:.3f} / {d['fpr_at_95tpr']*100:.1f}%")
            L.append(f"| {s} | " + " | ".join(cells) + " |\n")

    L += ["\n## 6. Certified two-step rule (k-NN gate + 95% conformal singleton)\n", hdr]
    ce = lambda m, k: m["certification"][k]
    L.append(row("k-NN threshold", lambda m: f"{ce(m,'knn_threshold'):.4f}"))
    L.append(row("Conformal q-hat", lambda m: f"{ce(m,'qhat'):.4f}"))
    L.append(row("Certification half: answered / errors", lambda m: f"{ce(m,'answered'):,} of {ce(m,'n_certification'):,} / {ce(m,'errors')}"))
    L.append(row("Clopper-Pearson risk bound (target 5%)", lambda m: pct(ce(m, "risk_upper_bound"))))
    L.append(row("Certified", lambda m: "yes" if ce(m, "certified") else "no"))
    st = lambda m, k: m["selective_test"][k]
    L.append(row("Test: answered", lambda m: f"{pct(st(m,'answer_rate'))} ({st(m,'answered'):,})"))
    L.append(row("Test: accuracy when answered", lambda m: pct(st(m, "selective_accuracy"))))
    L.append(row("Test: macro F1 when answered", lambda m: pct(st(m, "selective_macro_f1"))))
    L.append(row("Test: errors without rule -> caught by rule", lambda m: f"{st(m,'errors_without_rule')} -> {st(m,'errors_caught')}"))
    L.append(row("Test: withheld as unrecognised / not confident", lambda m: f"{st(m,'withheld_unfamiliar')} / {st(m,'withheld_not_confident')}"))
    wd = lambda m, k: m["withhold_decision"][k]
    L.append(row("Withhold decision (all sets): precision / recall / F1",
                 lambda m: f"{pct(wd(m,'precision'),1)} / {pct(wd(m,'recall'),1)} / {pct(wd(m,'f1'),1)}"))
    L.append(row("Withhold decision: specificity (familiar answered)", lambda m: pct(wd(m, "specificity"), 1)))
    wn = lambda m, k: m["withhold_decision_near_ood"][k]
    L.append(row("Withhold decision, test vs near-OOD only: P / R / F1",
                 lambda m: f"{pct(wn(m,'precision'),1)} / {pct(wn(m,'recall'),1)} / {pct(wn(m,'f1'),1)}"))
    L.append("\nThe withhold decision is scored as a binary classifier: positive = the image is unfamiliar "
             "(near-OOD, Plant Pathology, Cassava, Digital Green, COCO), predicted positive = the rule withheld it.\n")
    L.append("\nAnswer rate per set (`trust_outcomes.csv`):\n\n| Set | " + " | ".join(NAMES[a] for a in archs) + " |\n|---|" + "---|" * len(archs) + "\n")
    T = {a: pd.read_csv(ev / a / "trust_outcomes.csv").set_index("set") for a in archs}
    for s in ["id_test"] + list(SETS):
        L.append(f"| {SETS.get(s, 'PlantVillage test (familiar)')} | " + " | ".join(
            f"{T[a].loc[s,'answer_rate']*100:.2f}% ({int(T[a].loc[s,'answered_correct']+T[a].loc[s,'answered_wrong']):,} of {int(T[a].loc[s,'n']):,})"
            for a in archs) + " |\n")

    L += ["\n## 7. Conformal prediction on PlantVillage test\n", hdr]
    for k, nm in [("lac_alpha0.1", "LAC, alpha 0.10"), ("lac_alpha0.05", "LAC, alpha 0.05"),
                  ("aps_alpha0.1", "APS (deterministic), alpha 0.10"), ("aps_alpha0.05", "APS (deterministic), alpha 0.05"),
                  ("aps_rand_alpha0.1", "APS (randomised), alpha 0.10"), ("aps_rand_alpha0.05", "APS (randomised), alpha 0.05")]:
        L.append(row(f"{nm}: coverage / mean size / singletons", lambda m, k=k:
                     f"{m['conformal_test'][k]['coverage']:.3f} / {m['conformal_test'][k]['mean_size']:.2f} / "
                     f"{m['conformal_test'][k]['singleton_rate']*100:.1f}%"))

    L.append("\n## 8. Unseen farms (Phase 9, 4,204 corn field photos, 14 farms/sites)\n\n")
    S = {a: json.loads((phase9 / a / "summary.json").read_text()) for a in archs if (phase9 / a / "summary.json").exists()}
    if S:
        L.append("See `reports/phase9/<arch>/report.md` for the full tables. Headline (from that report):\n\n")
        L.append(hdr)
        rows9 = [("Deployed rule: trained conditions answered", "1.4%", "5.6%"),
                 ("Deployed rule: accuracy when answered", "90.5%", "53.8%"),
                 ("Deployed rule: untrained conditions answered", "0.1%", "0.2%"),
                 ("LOFO adapted: trained conditions answered", "82.8%", "83.7%"),
                 ("LOFO adapted: accuracy when answered", "92.6%", "88.7%"),
                 ("LOFO adapted: untrained conditions answered", "75.2%", "72.3%"),
                 ("LOFO folds certified (all / field only)", "14/14 / 14/14", "14/14 / 3/14")]
        for r in rows9:
            L.append(f"| {r[0]} | " + " | ".join(r[1 + i] for i, _ in enumerate(archs)) + " |\n")
        L.append("\nWith the Cameroon blight treated as untrained (`reports/phase9_m2_novel/`), ConvNeXt's adapted "
                 "accuracy when answered is 98.0% at an 81.2% answer rate.\n")
    return _tidy("".join(L))


def _tidy(md: str) -> str:
    """Blank line after headings and around tables, so every renderer shows the tables."""
    out = []
    for line in md.split("\n"):
        prev = out[-1] if out else ""
        table, prev_table = line.startswith("|"), prev.startswith("|")
        if out and prev.strip() and (prev.startswith("#") or line.startswith("#") or table != prev_table):
            out.append("")
        out.append(line)
    return "\n".join(out).replace("\n\n\n", "\n\n").strip() + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", action="append", required=True, help="arch=<phase3 cache dir>")
    ap.add_argument("--eval-dir", type=Path, default=Path("reports/final_eval"))
    ap.add_argument("--phase4-dir", type=Path, default=Path("reports/phase4"))
    ap.add_argument("--phase9-dir", type=Path, default=Path("reports/phase9"))
    a = ap.parse_args(argv)
    caches = dict(c.split("=", 1) for c in a.cache)
    archs = list(caches)
    figs = a.eval_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    data = {}
    for arch, d in caches.items():
        d = Path(d)
        rows = pd.read_csv(d / "rows.csv", usecols=["label", "ood_group"], keep_default_na=False)
        logits = np.load(d / "logits.npy")
        classes = sorted(rows.loc[rows.ood_group == "fit_train", "label"].unique())
        c2i = {c: i for i, c in enumerate(classes)}
        c2i.update({"scab": c2i["Apple___Apple_scab"], "rust": c2i["Apple___Cedar_apple_rust"]})
        T = json.loads((a.phase4_dir / arch / "temperature.json").read_text())["temperature"]
        t = (rows.ood_group == "id_test").to_numpy()
        p = (rows.ood_group == "external_plant_pathology").to_numpy()
        data[arch] = {"test": (logits[t], rows.label[t].map(c2i).to_numpy(), T),
                      "pp": (logits[p], rows.label[p].map(c2i).to_numpy(), T)}
    fig_confusion(figs, a.eval_dir, archs)
    fig_per_class_f1(figs, a.eval_dir, archs)
    fig_reliability(figs, data)
    fig_risk_coverage(figs, data)
    fig_answer_rate(figs, a.eval_dir, archs)
    (a.eval_dir / "README.md").write_text(write_report(a.eval_dir, archs, a.phase9_dir))
    print(f"wrote {a.eval_dir / 'README.md'} and {figs}")


if __name__ == "__main__":
    main()
