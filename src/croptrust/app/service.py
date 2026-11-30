"""Phase 7: the CropTrust inference service used by the web app.

One image goes through the same layers that were evaluated in Phases 3-5, using the values
measured there (nothing is re-fitted here):

1. Backbone (ConvNeXt-Tiny or ViT-Small checkpoint from Phase 2): logits and penultimate
   features, exactly as croptrust.extract_features computes them.
2. Familiarity gate: k-NN distance (k = 10, L2-normalised features, croptrust.ood_scores)
   to the training-split features, compared with the Phase 5 certified k-NN threshold.
   Fails -> "unfamiliar" (no label is returned).
3. Certified confidence threshold: maximum softmax probability compared with the Phase 5
   certified MSP threshold (5% target risk). Fails -> "unsure" (no label is returned).
4. Otherwise "predicted": the class, with its temperature-scaled confidence (Phase 4 T).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
    knn: float   # certified threshold on the k-NN score (score = -distance; accept if score >= knn)
    msp: float   # certified threshold on the maximum softmax probability (accept if msp >= msp)

    @classmethod
    def from_reports(cls, arch: str, reports_dir: Path) -> "Thresholds":
        t = json.loads((reports_dir / "phase4" / arch / "temperature.json").read_text(encoding="utf-8"))
        cert = {}
        with open(reports_dir / "phase5" / "all_method_certification.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["architecture"] == arch:
                    cert[row["method"].lower()] = float(row["threshold"])
        missing = {"msp", "knn"} - set(cert)
        if missing:
            raise ValueError(f"no Phase 5 threshold for {arch}: {sorted(missing)}")
        return cls(temperature=float(t["temperature"]), knn=cert["knn"], msp=cert["msp"])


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
                 reports_dir: Path = Path("reports"), device: str | None = None, demo: bool = False):
        import timm
        import torch

        from croptrust.dataset import build_transforms

        self.arch, self.demo = arch, demo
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

    @staticmethod
    def _softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
        z = z.astype(np.float64) / t
        z -= z.max()
        e = np.exp(z)
        return e / e.sum()

    def classify(self, image) -> dict:
        logits, feats = self._forward(image)
        th = self.thresholds
        knn_score = float(self.knn.score(feats)[0])
        msp = float(self._softmax(logits).max())
        p = self._softmax(logits, th.temperature)
        k = int(p.argmax())
        out = {"arch": self.arch, "demo": self.demo,
               "scores": {"knn_distance": -knn_score, "knn_limit": -th.knn, "msp": msp,
                          "msp_threshold": th.msp, "temperature": th.temperature}}
        if knn_score < th.knn:
            return {**out, "status": "unfamiliar"}
        if msp < th.msp:
            return {**out, "status": "unsure"}
        crop, cond = pretty_label(self.idx_to_class[k])
        return {**out, "status": "predicted", "class": self.idx_to_class[k], "crop": crop,
                "condition": cond, "confidence": float(p[k])}


def _demo_classes() -> list[str]:
    import pandas as pd

    repo_root = Path(__file__).resolve().parents[3]
    s = pd.read_csv(repo_root / "reports" / "splits" / "plantvillage_indist_splits.csv", usecols=["label"])
    return list(s["label"].unique())
