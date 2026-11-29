"""Phase 3/4: run a trained Phase 2 checkpoint once over every evaluation set and cache
logits + penultimate features. Everything in Phase 3 (OOD scores) and Phase 4 (temperature
scaling, conformal prediction) is computed from this cache on CPU, so the GPU is needed only
here.

Works for both Phase 2 models:
    --arch convnext   convnext_tiny.fb_in22k_ft_in1k   (croptrust.model / croptrust.train)
    --arch vit        vit_small_patch16_224.augreg_in21k_ft_in1k (croptrust.vit / croptrust.train_vit)

The architecture is rebuilt with pretrained=False and then the checkpoint's own weights are
loaded with strict=True, so nothing is downloaded and a mismatched checkpoint fails loudly.

Usage (Kaggle, GPU):
    python -m croptrust.features --arch convnext --checkpoint /kaggle/working/ckpt/best.pt \\
        --eval-csv reports/phase3/eval_sets.csv \\
        --root plantvillage=/kaggle/input/plantvillage/raw/color \\
        --root plant_pathology_2020=/kaggle/input/plant-pathology-2020-fgvc7 \\
        --root cassava=/kaggle/input/cassava-leaf-disease-classification \\
        --root digigreen=/kaggle/input/digigreen --root coco_val2017=/kaggle/input/coco-val2017 \\
        --out-dir artifacts/features/convnext

Output: <out-dir>/<set>.npz (logits, features, labels, rel_path) and <out-dir>/meta.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ARCHS = {
    "convnext": "convnext_tiny.fb_in22k_ft_in1k",
    "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}


def _norm(name: str) -> str:
    """Whitespace-insensitive key (Kaggle's uploader drops spaces before extensions;
    see the Phase 2 note in the convnext-model branch dataset.py)."""
    return "".join(str(name).split())


class PathResolver:
    """Find an image under a dataset root by its recorded relative path.

    1. exact `root / rel_path`
    2. whitespace-normalised '<parent folder>/<file name>' (survives a different folder
       layout above the class folder, e.g. raw/color/<class>/ vs train/<class>/)
    3. whitespace-normalised file name alone, only if it is unique under the root
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"dataset root does not exist: {self.root}")
        self._by_parent: dict[str, Path] = {}
        by_name: dict[str, list[Path]] = {}
        for f in self.root.rglob("*"):
            if f.is_file():
                self._by_parent.setdefault(f"{_norm(f.parent.name)}/{_norm(f.name)}", f)
                by_name.setdefault(_norm(f.name), []).append(f)
        self._by_name = {k: v[0] for k, v in by_name.items() if len(v) == 1}

    def resolve(self, rel_path: str) -> Path | None:
        exact = self.root / rel_path
        if exact.is_file():
            return exact
        parts = str(rel_path).replace("\\", "/").split("/")
        if len(parts) >= 2:
            hit = self._by_parent.get(f"{_norm(parts[-2])}/{_norm(parts[-1])}")
            if hit is not None:
                return hit
        return self._by_name.get(_norm(parts[-1]))


def build_model(arch: str, num_classes: int):
    import timm

    return timm.create_model(ARCHS[arch], pretrained=False, num_classes=num_classes)


def load_trained(arch: str, checkpoint: Path, device: str):
    import torch

    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    class_to_idx = ck["class_to_idx"]
    model = build_model(arch, len(class_to_idx))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    return model.to(device).eval(), class_to_idx, ck


def forward_logits_features(model, x):
    """Penultimate features (input of the final linear layer) and logits, via timm's API.
    For ConvNeXt that is after head.norm; for ViT after the class-token pooling + fc_norm."""
    feats = model.forward_head(model.forward_features(x), pre_logits=True)
    logits = model.get_classifier()(feats)
    return logits, feats


class _ImageList:
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), i


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(model, paths, transform, device, batch_size=128, workers=4):
    import torch

    loader = torch.utils.data.DataLoader(_ImageList(paths, transform), batch_size=batch_size,
                                         shuffle=False, num_workers=workers,
                                         pin_memory=device == "cuda")
    L, F = [], []
    with torch.inference_mode():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                lo, fe = forward_logits_features(model, x)
            L.append(lo.float().cpu().numpy())
            F.append(fe.float().cpu().numpy())
    return np.concatenate(L), np.concatenate(F)


def load_cache(feature_dir: Path | str) -> tuple[dict[str, dict], dict]:
    """Read every <set>.npz written by `main` plus meta.json (CPU only, no torch needed)."""
    d = Path(feature_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    sets = {}
    for s in meta["sets"]:
        z = np.load(d / f"{s}.npz", allow_pickle=False)
        sets[s] = {k: z[k] for k in z.files}
    return sets, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCHS), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--eval-csv", type=Path, default=Path("reports/phase3/eval_sets.csv"))
    ap.add_argument("--root", action="append", default=[], metavar="DATASET=DIR",
                    help="image root per dataset; repeat for every dataset you have")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sets", nargs="*", help="only these sets (default: every set with a root)")
    ap.add_argument("--max-per-set", type=int, default=0,
                    help="deterministic random subsample per set (0 = all). Never applied to pv_* sets.")
    ap.add_argument("--allow-missing", action="store_true",
                    help="record unresolved images in meta.json instead of stopping")
    ap.add_argument("--allow-cpu", action="store_true", help="inference only; slow but valid")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    import torch

    from croptrust.dataset import build_transforms

    if torch.cuda.is_available():
        device = "cuda"
    elif a.allow_cpu:
        device = "cpu"
    else:
        raise RuntimeError("No GPU. Run on Kaggle with a GPU, or pass --allow-cpu (inference only).")

    roots = dict(r.split("=", 1) for r in a.root)
    ev = pd.read_csv(a.eval_csv, keep_default_na=False)
    sets = a.sets or [s for s in ev["set"].unique() if ev.loc[ev["set"] == s, "dataset"].iloc[0] in roots]
    skipped = sorted(set(ev["set"]) - set(sets))

    model, class_to_idx, ck = load_trained(a.arch, a.checkpoint, device)
    img_size = int((ck.get("config") or {}).get("img_size", 224))
    tf = build_transforms(img_size, train=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    resolvers: dict[str, PathResolver] = {}
    meta = {"arch": a.arch, "model_name": ARCHS[a.arch], "checkpoint": str(a.checkpoint),
            "checkpoint_sha256": _sha256(a.checkpoint), "checkpoint_epoch": ck.get("epoch"),
            "class_to_idx": class_to_idx, "img_size": img_size, "device": device,
            "eval_csv_sha256": _sha256(a.eval_csv), "max_per_set": a.max_per_set,
            "sets": {}, "skipped_sets_no_root": skipped}

    for s in sets:
        df = ev[ev["set"] == s].reset_index(drop=True)
        if a.max_per_set and not s.startswith("pv_") and len(df) > a.max_per_set:
            df = df.sample(a.max_per_set, random_state=0).reset_index(drop=True)
        ds = df["dataset"].iloc[0]
        if ds not in roots:
            raise SystemExit(f"set {s} needs --root {ds}=DIR")
        if ds not in resolvers:
            print(f"indexing {ds} at {roots[ds]} ...", flush=True)
            resolvers[ds] = PathResolver(roots[ds])
        paths = [resolvers[ds].resolve(r) for r in df["rel_path"]]
        missing = [r for r, p in zip(df["rel_path"], paths) if p is None]
        if missing and not a.allow_missing:
            raise FileNotFoundError(f"{len(missing)} images of set {s} not found under {roots[ds]}. "
                                    f"Examples: {missing[:5]}. Fix the root or pass --allow-missing.")
        keep = [p is not None for p in paths]
        df, paths = df[keep].reset_index(drop=True), [p for p in paths if p is not None]

        unknown = set(df["pv_label"]) - set(class_to_idx) - {""}
        if unknown and s != "near_ood":
            raise ValueError(f"set {s}: labels not in the checkpoint's classes: {sorted(unknown)[:5]}")
        labels = np.array([class_to_idx.get(l, -1) for l in df["pv_label"]], dtype=np.int64)

        t = time.time()
        logits, feats = extract(model, paths, tf, device, a.batch_size, a.workers)
        np.savez_compressed(a.out_dir / f"{s}.npz", logits=logits, features=feats, labels=labels,
                            rel_path=df["rel_path"].to_numpy(dtype=str),
                            source_label=df["source_label"].to_numpy(dtype=str))
        meta["sets"][s] = {"dataset": ds, "n": int(len(df)), "n_missing": len(missing),
                           "missing_examples": missing[:20], "seconds": round(time.time() - t, 1)}
        print(f"{s}: {len(df):,} images, {len(missing)} missing, {time.time() - t:.0f}s", flush=True)
        (a.out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Done. Features in {a.out_dir}. Sets skipped (no root given): {skipped or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
