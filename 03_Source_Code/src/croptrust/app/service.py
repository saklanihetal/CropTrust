"""Phase 7: the CropTrust inference service used by the web app.

One image goes through the same layers that were evaluated in Phases 3-5, using the values
measured there (nothing is re-fitted here):

1. Backbone (ConvNeXt-Tiny or ViT-Small checkpoint from Phase 2): logits and penultimate
   features, exactly as croptrust.extract_features computes them.
2. Familiarity gate: k-NN distance (k = 10, L2-normalised features, croptrust.ood_scores)
   to the training-split features, compared with the certified k-NN threshold (the 5th
   percentile of familiar-image scores; croptrust.phase5_fixed_rule). Fails -> "unfamiliar".
3. Certified confidence: a label is only returned if the 95% LAC conformal prediction set
   (temperature-scaled probabilities, Phase 4 T; q-hat from croptrust.phase5_fixed_rule) has
   exactly one class. More than one class in the set -> "unsure" (no label is returned).
4. Otherwise "predicted": that one class, with its temperature-scaled confidence (Phase 4 T).

This replaces an earlier version of this gate (single-score MSP threshold from
reports/phase5/all_method_certification.csv): that threshold's 5% target risk never bound on
in-distribution data, so it degenerated to "accept everything" and barely rejected real-world
far-OOD input (e.g. ~64-97% of Cassava images were still accepted, architecture-dependent). The
two-step rule here is what's actually certified in reports/phase5/fixed_rule_certification_
<arch>.json, and what this service runs. See configs/decisions.md for the dated record.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from croptrust.calibration import softmax
from croptrust.conformal import lac_sets
from croptrust.ood_scores import KNNDistanceScorer

ARCH_MODEL_NAMES = {
    "convnext": "convnext_tiny.fb_in22k_ft_in1k",
    "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}


def pretty_label(raw: str) -> tuple[str, str]:
    """'Corn_(maize)___Northern_Leaf_Blight' -> ('Corn (maize)', 'Northern leaf blight')."""
    crop, _, cond = raw.partition("___")
    crop = crop.replace("_", " ").replace(",", "").strip()
    cond = cond.replace("_", " ").strip().rstrip(" ")
    cond = " ".join(cond.split())
    cond = cond[:1].upper() + cond[1:].lower() if cond else ""
    return crop, cond


@dataclass
class Thresholds:
    temperature: float
    knn: float      # certified k-NN familiarity floor (accept if score >= knn)
    qhat: float      # certified LAC conformal quantile (singleton set required to answer)

    @classmethod
    def from_reports(cls, arch: str, reports_dir: Path) -> "Thresholds":
        cert = json.loads(
            (reports_dir / "phase5" / f"fixed_rule_certification_{arch}.json").read_text(encoding="utf-8"))
        return cls(temperature=float(cert["temperature"]), knn=float(cert["knn_threshold"]),
                   qhat=float(cert["conformal_qhat"]))


def load_feature_bank(path: Path) -> np.ndarray:
    """Training-split features for the k-NN gate: either a .npy array, or a Phase 3 feature
    cache folder (rows.csv + features.npy), from which the fit_train rows are taken."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    rows = []
    with open(path / "rows.csv", newline="", encoding="utf-8") as f:
        rows = [r["ood_group"] for r in csv.DictReader(f)]
    feats = np.load(path / "features.npy", mmap_mode="r")
    idx = np.flatnonzero(np.array(rows) == "fit_train")
    if len(idx) == 0:
        raise ValueError(f"{path} has no fit_train rows; pass the Phase 3 cache that includes them")
    return np.asarray(feats[idx], dtype=np.float32)


class CropTrustService:
    def __init__(self, arch: str, checkpoint: Path | None, feature_bank: Path | None,
                 reports_dir: Path = Path("reports"), device: str | None = None, demo: bool = False,
                 adapted: Path | None = None):
        import timm
        import torch

        from croptrust.dataset import build_transforms

        self.arch, self.demo = arch, demo
        self.reports_dir = Path(reports_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.thresholds = Thresholds.from_reports(arch, Path(reports_dir))
        if demo:
            # Untrained stand-in so the app can be exercised without the Kaggle checkpoint.
            classes = sorted(_demo_classes())
            self.class_to_idx = {c: i for i, c in enumerate(classes)}
            self.model = timm.create_model(ARCH_MODEL_NAMES[arch], pretrained=False, num_classes=len(classes))
        else:
            if checkpoint is None or feature_bank is None:
                raise ValueError("--checkpoint and --feature-bank are required (or use --demo)")
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.class_to_idx = ck["class_to_idx"]
            self.model = timm.create_model(ARCH_MODEL_NAMES[arch], pretrained=False,
                                           num_classes=len(self.class_to_idx))
            self.model.load_state_dict(ck["model_state_dict"])
        self.model = self.model.to(self.device).eval()
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.transform = build_transforms(224, train=False)
        bank = self._demo_bank() if demo else load_feature_bank(feature_bank)
        # Phase 9 farm-adapted rule (optional): re-fitted head, field photos added to the k-NN
        # bank, and the re-certified thresholds. The backbone is unchanged.
        self.adapted = None
        if adapted is not None:
            z = np.load(adapted, allow_pickle=False)
            if list(z["classes"]) != [self.idx_to_class[i] for i in range(len(self.idx_to_class))]:
                raise ValueError(f"{adapted} was fitted for different classes than this checkpoint")
            self.adapted = {"W": z["W"], "b": z["b"]}
            bank = np.vstack([bank, z["field_bank"]])
            self.thresholds = Thresholds(temperature=float(z["temperature"]), knn=float(z["knn_threshold"]),
                                         qhat=float(z["qhat"]))
        self.knn = KNNDistanceScorer(k=10).fit(bank)
        self.bank_size = len(bank)

    def _demo_bank(self) -> np.ndarray:
        rng = np.random.default_rng(0)
        return rng.normal(size=(500, self.model.num_features)).astype(np.float32)

    def _forward(self, image):
        import torch

        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            f = self.model.forward_features(x)
            logits = self.model.forward_head(f).float().cpu().numpy()[0]
            pooled = self.model.forward_head(f, pre_logits=True).float().cpu().numpy()
        return logits, pooled

    def classify(self, image) -> dict:
        logits, feats = self._forward(image)
        if self.adapted is not None:
            logits = (feats @ self.adapted["W"].T + self.adapted["b"])[0]
        th = self.thresholds
        knn_score = float(self.knn.score(feats)[0])
        p = softmax(logits[None, :], th.temperature)[0]
        pred_set = lac_sets(p[None, :], th.qhat)[0]
        set_size = int(pred_set.sum())
        k = int(p.argmax())
        familiar = knn_score >= th.knn
        # The checks behind the answer, for the page's "why" panel.
        checks = {
            "familiar": familiar,
            "knn_distance": -knn_score,          # distance to the 10th-nearest training image
            "knn_limit": -th.knn,                # certified limit (95% of familiar images are within it)
            "conformal_set_size": set_size,      # classes in the 95% prediction set
            "confident": familiar and set_size == 1,
        }
        out = {"arch": self.arch, "demo": self.demo, "adapted": self.adapted is not None, "checks": checks,
               "layers": self._layers(logits, p, pred_set, familiar, -knn_score, -th.knn),
               "scores": {"knn_distance": -knn_score, "knn_limit": -th.knn,
                          "conformal_set_size": set_size, "temperature": th.temperature}}
        if not familiar:
            return {**out, "status": "unfamiliar"}
        if set_size != 1:
            # No label is returned, but the classes still in the 95% set are useful to an expert.
            members = np.flatnonzero(pred_set)
            members = members[np.argsort(-p[members])][:3] if len(members) else np.argsort(-p)[:2]
            cands = [dict(zip(("crop", "condition"), pretty_label(self.idx_to_class[int(i)])),
                          probability=float(p[int(i)])) for i in members]
            return {**out, "status": "unsure", "candidates": cands, "candidates_in_set": bool(set_size)}
        crop, cond = pretty_label(self.idx_to_class[k])
        return {**out, "status": "predicted", "class": self.idx_to_class[k], "crop": crop,
                "condition": cond, "confidence": float(p[k])}


    def _top(self, probs: np.ndarray, idx) -> list[dict]:
        out = []
        for i in idx:
            crop, cond = pretty_label(self.idx_to_class[int(i)])
            out.append({"class": self.idx_to_class[int(i)], "crop": crop, "condition": cond,
                        "probability": float(probs[int(i)])})
        return out

    def _layers(self, logits, p_cal, pred_set, familiar, distance, limit, top: int = 3) -> dict:
        """What each stage of the pipeline saw, for the page's layer-by-layer view. Uses the same
        numbers as the decision above; nothing is re-computed differently.
          backbone:     softmax of the raw logits (no temperature), top classes
          familiarity:  k-NN distance vs the certified limit
          calibrated:   temperature-scaled probabilities, top classes
          conformal:    every class in the 95% LAC prediction set, most probable first
        Stages after a failed familiarity check are marked reached=False: the rule stops there."""
        p_raw = softmax(np.asarray(logits)[None, :], 1.0)[0]
        members = np.flatnonzero(pred_set)
        members = members[np.argsort(-p_cal[members])]
        return {
            "backbone": {"reached": True, "top": self._top(p_raw, np.argsort(-p_raw)[:top])},
            "familiarity": {"reached": True, "passed": bool(familiar), "distance": float(distance),
                            "limit": float(limit)},
            "calibrated": {"reached": bool(familiar), "top": self._top(p_cal, np.argsort(-p_cal)[:top])},
            "conformal": {"reached": bool(familiar), "passed": bool(familiar and len(members) == 1),
                          "set": self._top(p_cal, members)},
        }


def _demo_classes() -> list[str]:
    import pandas as pd

    repo_root = Path(__file__).resolve().parents[3]
    s = pd.read_csv(repo_root / "reports" / "splits" / "plantvillage_indist_splits.csv", usecols=["label"])
    return list(s["label"].unique())
