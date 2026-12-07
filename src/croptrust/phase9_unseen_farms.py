"""Phase 9: performance on unseen farms.

Two measurements on field photos whose farm/site is known (croptrust.field_data):

A. Zero-shot (nothing re-fitted). The deployed model and the certified Phase 5 rule, exactly as
   the app runs them, on every farm: answer rate, accuracy when answering, and how often images
   of untrained conditions are (wrongly) answered.

B. Leave-one-farm-out adaptation. For each farm F in turn, farm F is held out completely and
   the model is adapted using field photos from the OTHER farms only:
     - the classifier head is re-fitted on frozen backbone features: PlantVillage fit_train plus
       other-farm photos of trained classes, starting from (and anchored to) the original head;
     - the trust layer is re-fitted the same way as Phase 5, on held-out data from both domains:
       temperature (PlantVillage fit_val + other-farm photos), k-NN bank (PlantVillage fit_train
       + other-farm photos), k-NN threshold = the lower of the two domains' 5th percentiles (so
       95% of familiar images from EACH domain pass), LAC q-hat = the larger of the two domains'
       95% quantiles (per-domain coverage);
     - the rule is certified (Clopper-Pearson, 95%) on a disjoint split of both domains;
     - then farm F is scored. Images of conditions that were never trained (pests, held-out and
       novel diseases) are never used for fitting anything, so their answer rate on farm F
       still measures whether the system withholds.
   The same folds also re-score PlantVillage test / near-OOD / external sets with the adapted
   rule, to check that adapting to farms did not break familiar accuracy or abstention.

Nothing here touches the Phase 2 checkpoint or the Phase 3-5 reports. A final adapted rule,
fitted on all farms, is saved for the app (`python -m croptrust.app ... --adapted <npz>`).

Usage (CPU is fine; ~2-5 minutes for both corn datasets):
    python -m croptrust.phase9_unseen_farms --arch convnext \\
        --checkpoint path/to/best.pt --phase3-cache path/to/phase3/features/convnext \\
        --field cm_corn=path/to/cameroon_corn --field bd_corn=path/to/seasonal_corn
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from croptrust.calibration import fit_temperature, softmax
from croptrust.conformal import conformal_quantile, lac_scores, lac_sets
from croptrust.field_data import build_field_manifest, inventory
from croptrust.ood_scores import KNNDistanceScorer
from croptrust.phase5_fixed_rule import _clopper_pearson_upper, _stratified_half_split

SEED = 42
ALPHA = 0.05
KNN_Q = 5
MIN_TRAIN_PER_CLASS = 4      # field photos of a class needed to split it head/selection/cert
PV_EVAL_GROUPS = ("id_test", "near_ood", "external_plant_pathology", "far_ood_cassava",
                  "far_ood_digigreen", "far_ood_coco")


# ----------------------------------------------------------------------------- data
@dataclass
class Cache:
    rows: pd.DataFrame
    feats: np.ndarray
    logits: np.ndarray

    def mask(self, col: str, value) -> np.ndarray:
        return (self.rows[col] == value).to_numpy()


def load_cache(d: Path) -> Cache:
    d = Path(d)
    missing = [f for f in ("rows.csv", "features.npy", "logits.npy") if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"{d} is missing {', '.join(missing)}. Pass the Phase 3 feature cache folder "
                                "made by croptrust.extract_features (it has all three files).")
    rows = pd.read_csv(d / "rows.csv", keep_default_na=False, low_memory=False)
    feats = np.load(d / "features.npy").astype(np.float32)
    logits = np.load(d / "logits.npy").astype(np.float32)
    if not (len(rows) == len(feats) == len(logits)):
        raise ValueError(f"{d}: rows.csv / features.npy / logits.npy have different lengths")
    return Cache(rows, feats, logits)


def extract_field(arch: str, checkpoint: Path, manifest: pd.DataFrame, out_dir: Path,
                  batch_size: int = 32, device: str | None = None) -> Cache:
    """Logits + penultimate features for every field image (same calls as Phase 3). Re-uses
    an existing cache in out_dir if it lists exactly the same images."""
    out_dir = Path(out_dir)
    if (out_dir / "rows.csv").exists():
        old = pd.read_csv(out_dir / "rows.csv", keep_default_na=False)
        skipped = pd.read_csv(out_dir / "unreadable_images.csv") if (out_dir / "unreadable_images.csv").exists() \
            else pd.DataFrame({"path": []})
        if set(old["path"]) | set(skipped["path"]) == set(manifest["path"]):
            print(f"  re-using field features in {out_dir}")
            c = load_cache(out_dir)
            # Only the features are re-used. Labels, roles and sites always come from the current
            # manifest (e.g. --m2-as-novel changes roles without changing any image).
            rows = manifest.set_index("path").loc[old["path"]].reset_index()
            return Cache(rows, c.feats, c.logits)
    import timm
    import torch

    from croptrust.dataset import build_transforms
    from croptrust.extract_features import ARCH_MODEL_NAMES

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = timm.create_model(ARCH_MODEL_NAMES[arch], pretrained=False, num_classes=len(ck["class_to_idx"]))
    model.load_state_dict(ck["model_state_dict"])
    model = model.to(device).eval()
    tf = build_transforms(224, train=False)
    feats, logits, ok, bad = [], [], [], []
    paths = list(manifest["path"])
    with torch.inference_mode():
        for i in range(0, len(paths), batch_size):
            batch = []
            for j, p in enumerate(paths[i:i + batch_size], start=i):
                try:
                    batch.append(tf(_open(p)))
                    ok.append(j)
                except Exception as e:  # damaged / truncated file: left out and listed, never repaired
                    bad.append({"path": p, "error": f"{type(e).__name__}: {e}"})
            if not batch:
                continue
            x = torch.stack(batch).to(device)
            f = model.forward_features(x)
            logits.append(model.forward_head(f).float().cpu().numpy())
            feats.append(model.forward_head(f, pre_logits=True).float().cpu().numpy())
            print(f"\r  extracting field features ({device}): {min(i + batch_size, len(paths)):,}/{len(paths):,}",
                  end="", flush=True)
    print()
    if bad:
        print(f"  left out {len(bad)} unreadable image(s): " + "; ".join(b["path"].split("/")[-1] for b in bad[:10]))
    out_dir.mkdir(parents=True, exist_ok=True)
    c = Cache(manifest.iloc[ok].reset_index(drop=True), np.concatenate(feats), np.concatenate(logits))
    np.save(out_dir / "features.npy", c.feats)
    np.save(out_dir / "logits.npy", c.logits)
    c.rows.to_csv(out_dir / "rows.csv", index=False)
    pd.DataFrame(bad, columns=["path", "error"]).to_csv(out_dir / "unreadable_images.csv", index=False)
    (out_dir / "class_to_idx.json").write_text(json.dumps(ck["class_to_idx"], indent=2), encoding="utf-8")
    return c


def _open(path: str):
    """Open an image as RGB; large JPEGs are decoded at reduced size (still >= 448 px, the
    eval transform resizes to 224 anyway), which makes CPU extraction several times faster."""
    from PIL import Image

    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (448, 448))
    return im.convert("RGB")


# ----------------------------------------------------------------------------- the rule
def recover_head(feats: np.ndarray, logits: np.ndarray, n: int = 6000) -> tuple[np.ndarray, np.ndarray]:
    """The classifier is linear on the cached penultimate features, so its weights are recovered
    exactly (up to float error) by least squares from cached (features, logits) pairs."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(feats), size=min(n, len(feats)), replace=False)
    X = np.hstack([feats[idx], np.ones((len(idx), 1), np.float32)]).astype(np.float64)
    sol, *_ = np.linalg.lstsq(X, logits[idx].astype(np.float64), rcond=None)
    W, b = sol[:-1].T.astype(np.float32), sol[-1].astype(np.float32)
    err = float(np.abs(feats[idx] @ W.T + b - logits[idx]).max())
    if err > 1e-2 * max(1.0, float(np.abs(logits[idx]).max())):
        raise ValueError(f"cached features do not reproduce the cached logits linearly (max error {err:.3g}); "
                         "was the cache made with forward_head(pre_logits=True)?")
    return W, b


def _device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def topk_distances(queries: np.ndarray, bank_unit: np.ndarray, k: int, batch: int = 4096) -> np.ndarray:
    """(n_query, k) smallest L2 distances from unit-normalised queries to a unit-normalised bank,
    ascending. Same distance as croptrust.ood_scores.KNNDistanceScorer (sqrt(2 - 2 cos))."""
    q = _unit(queries.astype(np.float32))
    k = min(k, len(bank_unit))
    out = np.empty((len(q), k), np.float32)
    dev = _device()
    if dev == "cuda":
        import torch
        B = torch.from_numpy(bank_unit).to(dev)
        for i in range(0, len(q), batch):
            sims = torch.from_numpy(q[i:i + batch]).to(dev) @ B.T
            top = torch.topk(sims, k, dim=1).values                      # largest cos = smallest dist
            out[i:i + batch] = torch.sqrt(torch.clamp(2 - 2 * top, min=0)).cpu().numpy()
        return out
    for i in range(0, len(q), batch):
        d = np.sqrt(np.clip(2 - 2 * (q[i:i + batch] @ bank_unit.T), 0, None))
        part = np.partition(d, k - 1, axis=1)[:, :k]
        out[i:i + batch] = np.sort(part, axis=1)
    return out


class MergedKNN:
    """k-NN familiarity score against PlantVillage fit_train + (optionally) field photos.
    The PlantVillage part never changes between folds, so each query set's top-k distances to
    it are computed once and cached; per fold only the distances to the small field bank are
    added. The k-th smallest of (PlantVillage top-k U field distances) is exactly the k-th
    nearest neighbour in the combined bank, i.e. the same score as KNNDistanceScorer fitted on
    the concatenation."""

    _pv_cache: dict = {}

    def __init__(self, pv_bank: np.ndarray, field_bank: np.ndarray | None = None, k: int = 10):
        self.k = k
        self.pv_unit = _unit(pv_bank.astype(np.float32))
        self.pv_key = (pv_bank.shape, float(pv_bank[:50].sum()), float(pv_bank[-50:].sum()))
        self.field_unit = None if field_bank is None or not len(field_bank) else _unit(field_bank.astype(np.float32))

    def _pv_topk(self, X: np.ndarray) -> np.ndarray:
        import hashlib
        key = (self.pv_key, X.shape, hashlib.blake2b(np.ascontiguousarray(X).tobytes(), digest_size=16).hexdigest())
        if key not in MergedKNN._pv_cache:
            MergedKNN._pv_cache[key] = topk_distances(X, self.pv_unit, self.k)
        return MergedKNN._pv_cache[key]

    def score(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.zeros(0)
        d = self._pv_topk(X)
        if self.field_unit is not None:
            d = np.concatenate([d, topk_distances(X, self.field_unit, self.k)], axis=1)
        k = min(self.k, d.shape[1])
        return -np.partition(d, k - 1, axis=1)[:, k - 1].astype(np.float64)


@dataclass
class Rule:
    W: np.ndarray
    b: np.ndarray
    temperature: float
    knn: "MergedKNN | KNNDistanceScorer"
    knn_threshold: float
    qhat: float

    def apply(self, feats: np.ndarray):
        p = softmax(feats @ self.W.T + self.b, self.temperature)
        sets = lac_sets(p, self.qhat)
        familiar = self.knn.score(feats) >= self.knn_threshold
        answered = familiar & (sets.sum(axis=1) == 1)
        return answered, p.argmax(axis=1), familiar


def fit_head(W0, b0, X_pv, y_pv, X_f, y_f, steps: int = 300, lr: float = 1e-3,
             anchor: float = 1e-3, field_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Re-fit the linear head: mean CE on PlantVillage + field_weight * mean CE on field photos
    + anchor * ||[W,b] - [W0,b0]||^2, starting from the original head (Adam, full batch)."""
    import torch

    torch.manual_seed(SEED)
    dev = _device()
    W = torch.tensor(W0, device=dev, requires_grad=True)
    b = torch.tensor(b0, device=dev, requires_grad=True)
    W0t, b0t = torch.tensor(W0, device=dev), torch.tensor(b0, device=dev)
    Xp, yp = torch.tensor(X_pv, device=dev), torch.tensor(y_pv, dtype=torch.long, device=dev)
    Xf, yf = torch.tensor(X_f, device=dev), torch.tensor(y_f, dtype=torch.long, device=dev)
    opt = torch.optim.Adam([W, b], lr=lr)
    ce = torch.nn.functional.cross_entropy
    for _ in range(steps):
        opt.zero_grad()
        loss = ce(Xp @ W.T + b, yp) + field_weight * ce(Xf @ W.T + b, yf) \
            + anchor * (((W - W0t) ** 2).sum() + ((b - b0t) ** 2).sum())
        loss.backward()
        opt.step()
    return W.detach().cpu().numpy(), b.detach().cpu().numpy()


def _split_field(labels: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per class: 50% head + k-NN bank, 25% selection, 25% certification (positional indices)."""
    rng = np.random.default_rng(seed)
    a, s, c = [], [], []
    for k in np.unique(labels):
        idx = np.flatnonzero(labels == k)
        rng.shuffle(idx)
        n = len(idx)
        if n < MIN_TRAIN_PER_CLASS:
            a.extend(idx)
            continue
        n_s = n_c = max(1, n // 4)
        a.extend(idx[: n - n_s - n_c]); s.extend(idx[n - n_s - n_c: n - n_c]); c.extend(idx[n - n_c:])
    return np.array(sorted(a), int), np.array(sorted(s), int), np.array(sorted(c), int)


class PVData:
    """PlantVillage parts of the Phase 3 cache needed to fit and check a rule."""

    def __init__(self, pv: Cache):
        self.c = pv
        self.classes = sorted(pv.rows.loc[pv.mask("ood_group", "fit_train"), "label"].unique())
        self.cls = {c: i for i, c in enumerate(self.classes)}
        self.tr = np.flatnonzero(pv.mask("ood_group", "fit_train"))
        cal = np.flatnonzero(pv.mask("ood_group", "fit_calib"))
        if len(self.tr) == 0 or len(cal) == 0:
            raise ValueError("the Phase 3 cache needs fit_train and fit_calib rows")
        s, c = _stratified_half_split(pv.rows.loc[cal, "label"].to_numpy(), seed=SEED)
        self.sel, self.cert = cal[s], cal[c]
        # Temperature data: fit_val if the cache has it (Phase 4 protocol). Phase 3 caches made
        # before fit_val was added have none; then T is fitted on the selection half, the same
        # held-out data the threshold and q-hat are fitted on. Certification stays on the
        # disjoint certification half either way.
        self.val = np.flatnonzero(pv.mask("ood_group", "fit_val"))
        self.temperature_data = "fit_val"
        if len(self.val) == 0:
            self.val, self.temperature_data = self.sel, "fit_calib selection half (cache has no fit_val)"

    def y(self, idx):
        return self.c.rows.loc[idx, "label"].map(self.cls).to_numpy()


def fit_rule(pv: PVData, W0, b0, Xf_head=None, yf_head=None, Xf_sel=None, yf_sel=None) -> Rule:
    """Phase 5 procedure on PlantVillage, optionally extended with field photos (see module doc)."""
    F = pv.c.feats
    if Xf_head is not None and len(Xf_head):
        W, b = fit_head(W0, b0, F[pv.tr], pv.y(pv.tr), Xf_head, yf_head)
        knn = MergedKNN(F[pv.tr], Xf_head)
    else:
        W, b, knn = W0, b0, MergedKNN(F[pv.tr])
    lg = lambda X: X @ W.T + b  # noqa: E731
    has_sel = Xf_sel is not None and len(Xf_sel)
    t_logits = np.vstack([lg(F[pv.val])] + ([lg(Xf_sel)] if has_sel else []))
    t_y = np.concatenate([pv.y(pv.val)] + ([yf_sel] if has_sel else []))
    T = float(fit_temperature(t_logits, t_y))
    tau = float(np.percentile(knn.score(F[pv.sel]), KNN_Q))
    qhat = float(conformal_quantile(lac_scores(softmax(lg(F[pv.sel]), T), pv.y(pv.sel)), ALPHA))
    if has_sel:
        tau = min(tau, float(np.percentile(knn.score(Xf_sel), KNN_Q)))
        qhat = max(qhat, float(conformal_quantile(lac_scores(softmax(lg(Xf_sel), T), yf_sel), ALPHA)))
    return Rule(W, b, T, knn, tau, qhat)


def certify(rule: Rule, X: np.ndarray, y: np.ndarray) -> dict:
    ans, pred, _ = rule.apply(X)
    m, e = int(ans.sum()), int((pred[ans] != y[ans]).sum())
    ub = _clopper_pearson_upper(e, m)
    return {"n": int(len(y)), "answered": m, "errors": e, "risk_upper_bound": ub, "certified": bool(ub <= 0.05)}


def score_field(rule: Rule, X: np.ndarray, rows: pd.DataFrame, cls: dict) -> list[dict]:
    """Per role: n, answered, answer rate; for trained images also accuracy (answered and raw)."""
    ans, pred, _ = rule.apply(X) if len(X) else (np.zeros(0, bool),) * 3
    out = []
    for role in ("trained", "heldout", "novel"):
        m = (rows["role"] == role).to_numpy()
        if not m.any():
            continue
        r = {"role": role, "n": int(m.sum()), "answered": int(ans[m].sum()), "answer_rate": float(ans[m].mean())}
        if role == "trained":
            y = rows.loc[m, "pv_label"].map(cls).to_numpy()
            r["accuracy_raw"] = float((pred[m] == y).mean())
            r["correct_answered"] = int((ans[m] & (pred[m] == y)).sum())
            r["accuracy_answered"] = float((pred[m][ans[m]] == y[ans[m]]).mean()) if ans[m].any() else None
        out.append(r)
    return out


def score_pv(rule: Rule, pv: PVData) -> dict:
    out = {}
    for g in PV_EVAL_GROUPS:
        idx = np.flatnonzero(pv.c.mask("ood_group", g))
        if not len(idx):
            continue
        ans, pred, _ = rule.apply(pv.c.feats[idx])
        out[f"{g}_answer_rate"] = float(ans.mean())
        if g == "id_test":
            y = pv.y(idx)
            out["id_test_accuracy_answered"] = float((pred[ans] == y[ans]).mean()) if ans.any() else None
    return out


# ----------------------------------------------------------------------------- run
def checkpoint_head(checkpoint: Path, dim: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The classifier's exact weights from the checkpoint (ConvNeXt head.fc, ViT head)."""
    import torch

    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    for wk in ("head.fc.weight", "head.weight"):
        if wk in sd and tuple(sd[wk].shape)[1:] == (dim,):
            return sd[wk].float().numpy(), sd[wk.replace("weight", "bias")].float().numpy()
    return None


def run(arch: str, pv_cache: Cache, field: Cache, cert: dict, out_dir: Path,
        head: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pv = PVData(pv_cache)
    W0, b0 = recover_head(pv_cache.feats[pv.tr], pv_cache.logits[pv.tr])  # also checks the cache
    if head is not None:
        W0, b0 = head
    rows, Xf = field.rows.reset_index(drop=True), field.feats
    bad = sorted(set(rows.loc[rows["role"] == "trained", "pv_label"]) - set(pv.cls))
    if bad:
        raise ValueError(f"field labels not among the model's classes: {bad}")

    inv = rows.groupby(["dataset", "site", "site_source", "label_raw", "role"]).size().reset_index(name="n")
    inv.to_csv(out_dir / "field_inventory.csv", index=False)

    # A. zero-shot: the deployed rule (Phase 5 values, original head and bank)
    zs = Rule(W0, b0, float(cert["temperature"]), MergedKNN(pv_cache.feats[pv.tr]),
              float(cert["knn_threshold"]), float(cert["conformal_qhat"]))
    zrows = []
    for site, idx in rows.groupby("site").groups.items():
        idx = np.asarray(list(idx))
        for r in score_field(zs, Xf[idx], rows.loc[idx], pv.cls):
            zrows.append({"dataset": rows.loc[idx[0], "dataset"], "site": site, **r})
    zero = pd.DataFrame(zrows)
    zero.to_csv(out_dir / "zero_shot_by_site.csv", index=False)

    # B. leave-one-farm-out adaptation
    known_site = ~rows["site"].str.endswith((":unknown", ":all")).to_numpy()
    trained = (rows["role"] == "trained").to_numpy()
    yf_all = rows["pv_label"].map(pv.cls).fillna(-1).astype(int).to_numpy()
    sites = sorted(rows.loc[known_site, "site"].unique())
    lrows, regs, certs = [], [], []
    if len(sites) < 2:
        print("  fewer than 2 identified farms: leave-one-farm-out adaptation skipped")
    for i, site in enumerate(sites):
        test = (rows["site"] == site).to_numpy()
        pool = np.flatnonzero(trained & known_site & ~test)
        if len(pool) < 2 * MIN_TRAIN_PER_CLASS:
            continue
        a, s, c = _split_field(yf_all[pool])
        a, s, c = pool[a], pool[s], pool[c]
        rule = fit_rule(pv, W0, b0, Xf[a], yf_all[a], Xf[s], yf_all[s])
        cpv = certify(rule, pv_cache.feats[pv.cert], pv.y(pv.cert))
        cf = certify(rule, Xf[c], yf_all[c]) if len(c) else {"n": 0, "answered": 0, "errors": 0,
                                                              "risk_upper_bound": 1.0, "certified": False}
        both = certify(rule, np.vstack([pv_cache.feats[pv.cert], Xf[c]]),
                       np.concatenate([pv.y(pv.cert), yf_all[c]]))
        certs.append({"held_out_site": site, "n_field_train_sites": int(rows.loc[pool, "site"].nunique()),
                      "n_field_head": len(a), "n_field_selection": len(s), "n_field_cert": len(c),
                      "temperature": rule.temperature, "knn_threshold": rule.knn_threshold, "qhat": rule.qhat,
                      **{f"cert_{k}": v for k, v in both.items()},
                      **{f"cert_pv_{k}": v for k, v in cpv.items()},
                      **{f"cert_field_{k}": v for k, v in cf.items()}})
        tidx = np.flatnonzero(test)
        zs_site = {r["role"]: r for r in score_field(zs, Xf[tidx], rows.loc[tidx], pv.cls)}
        for r in score_field(rule, Xf[tidx], rows.loc[tidx], pv.cls):
            z = zs_site.get(r["role"], {})
            lrows.append({"dataset": rows.loc[tidx[0], "dataset"], "held_out_site": site, **r,
                          **{f"zero_shot_{k}": z.get(k) for k in ("answered", "answer_rate", "accuracy_answered",
                                                                  "accuracy_raw", "correct_answered")}})
        regs.append({"held_out_site": site, **score_pv(rule, pv)})
        print(f"\r  leave-one-farm-out: {i + 1}/{len(sites)} farms", end="", flush=True)
    print()
    lofo = pd.DataFrame(lrows)
    lofo.to_csv(out_dir / "lofo_by_site.csv", index=False)
    pd.DataFrame(certs).to_csv(out_dir / "lofo_certification.csv", index=False)
    pd.DataFrame(regs).to_csv(out_dir / "lofo_plantvillage_check.csv", index=False)

    # final adapted rule on all identified farms, for the app
    pool = np.flatnonzero(trained)
    deploy = None
    if len(pool) >= 2 * MIN_TRAIN_PER_CLASS:
        a, s, c = _split_field(yf_all[pool])
        a, s, c = pool[a], pool[s], pool[c]
        rule = fit_rule(pv, W0, b0, Xf[a], yf_all[a], Xf[s], yf_all[s])
        both = certify(rule, np.vstack([pv_cache.feats[pv.cert], Xf[c]]), np.concatenate([pv.y(pv.cert), yf_all[c]]))
        np.savez_compressed(out_dir / "adapted_rule.npz", W=rule.W, b=rule.b, temperature=rule.temperature,
                            knn_threshold=rule.knn_threshold, qhat=rule.qhat, field_bank=Xf[a],
                            classes=np.array(pv.classes))
        deploy = {"file": "adapted_rule.npz", "n_field_photos_used": int(len(a) + len(s)),
                  "temperature": rule.temperature, "knn_threshold": rule.knn_threshold, "qhat": rule.qhat,
                  **{f"cert_{k}": v for k, v in both.items()}, **score_pv(rule, pv)}

    summary = _summarise(arch, rows, zero, lofo, pd.DataFrame(certs), pd.DataFrame(regs), cert, pv, deploy)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_markdown(summary, zero, lofo), encoding="utf-8")
    return summary


def _pool(df: pd.DataFrame, role: str, prefix: str = "") -> dict:
    d = df[df["role"] == role] if len(df) else df
    if not len(d):
        return {}
    n, ans = int(d["n"].sum()), int(d[f"{prefix}answered"].sum())
    out = {"n": n, "answered": ans, "answer_rate": ans / n if n else None}
    if role == "trained":
        corr = int(d[f"{prefix}correct_answered"].sum())
        out["accuracy_answered"] = corr / ans if ans else None
        out["accuracy_raw"] = float((d[f"{prefix}accuracy_raw"] * d["n"]).sum() / n)
        out["correct_answered"] = corr
    return out


def _summarise(arch, rows, zero, lofo, certs, regs, cert, pv, deploy) -> dict:
    s = {"arch": arch, "n_images": int(len(rows)),
         "datasets": {ds: {"images": int(len(d)), "sites": int(d["site"].nunique()),
                           "site_source": sorted(d["site_source"].unique())}
                      for ds, d in rows.groupby("dataset")},
         "zero_shot": {r: _pool(zero, r) for r in ("trained", "heldout", "novel") if _pool(zero, r)},
         "lofo": None, "deployed_rule": deploy,
         "phase5_rule": {k: cert[k] for k in ("temperature", "knn_threshold", "conformal_qhat")},
         "temperature_fitted_on": pv.temperature_data}
    if len(lofo):
        s["lofo"] = {
            "n_folds": int(lofo["held_out_site"].nunique()),
            "adapted": {r: _pool(lofo, r) for r in ("trained", "heldout", "novel") if _pool(lofo, r)},
            "zero_shot_same_farms": {r: _pool(lofo, r, "zero_shot_") for r in ("trained", "heldout", "novel")
                                     if _pool(lofo, r, "zero_shot_")},
            "folds_certified": int(certs["cert_certified"].sum()),
            "max_risk_upper_bound": float(certs["cert_risk_upper_bound"].max()),
            "plantvillage_check_mean": {k: (None if pd.isna(regs[k].mean()) else float(regs[k].mean()))
                                        for k in regs.columns if k != "held_out_site"},
        }
    return s


def _markdown(s: dict, zero: pd.DataFrame, lofo: pd.DataFrame) -> str:
    f = lambda x: "--" if x is None or x != x else f"{x:.1%}"  # noqa: E731  (None or NaN)
    L = [f"# Phase 9: performance on unseen farms ({s['arch']})", ""]
    for ds, d in s["datasets"].items():
        L.append(f"- **{ds}**: {d['images']:,} images from {d['sites']} sites (site from: {', '.join(d['site_source'])})")
    L += ["", "## A. Zero-shot: the deployed model and certified rule, unchanged", "",
          "| Images | n | Answered | Accuracy when answered | Accuracy, model alone |", "|---|---|---|---|---|"]
    names = {"trained": "Trained conditions", "heldout": "Held-out PlantVillage condition", "novel": "Never-seen conditions (should be withheld)"}
    for r, v in s["zero_shot"].items():
        L.append(f"| {names[r]} | {v['n']:,} | {f(v['answer_rate'])} ({v['answered']:,}) | "
                 f"{f(v.get('accuracy_answered'))} | {f(v.get('accuracy_raw'))} |")
    if s["lofo"]:
        lo = s["lofo"]
        L += ["", f"## B. Leave-one-farm-out adaptation ({lo['n_folds']} folds: each farm scored only by a model "
              "adapted on the other farms)", "",
              "| Images on the held-out farm | n | Zero-shot answered | Adapted answered | Zero-shot accuracy (answered) | Adapted accuracy (answered) | Adapted accuracy, model alone |",
              "|---|---|---|---|---|---|---|"]
        for r, v in lo["adapted"].items():
            z = lo["zero_shot_same_farms"].get(r, {})
            L.append(f"| {names[r]} | {v['n']:,} | {f(z.get('answer_rate'))} | {f(v['answer_rate'])} | "
                     f"{f(z.get('accuracy_answered'))} | {f(v.get('accuracy_answered'))} | {f(v.get('accuracy_raw'))} |")
        pc = lo["plantvillage_check_mean"]
        L += ["", f"- Folds whose re-fitted rule certified (5% target, PlantVillage + field certification split): "
              f"**{lo['folds_certified']} / {lo['n_folds']}**, worst risk bound {lo['max_risk_upper_bound']:.2%}",
              f"- PlantVillage check (mean over folds): test answered {f(pc.get('id_test_answer_rate'))}, "
              f"accuracy when answered {f(pc.get('id_test_accuracy_answered'))}; near-OOD answered "
              f"{f(pc.get('near_ood_answer_rate'))}; Cassava {f(pc.get('far_ood_cassava_answer_rate'))}; "
              f"COCO {f(pc.get('far_ood_coco_answer_rate'))}"]
    L += ["", "Per-farm rows: `zero_shot_by_site.csv`, `lofo_by_site.csv`; certification per fold: "
          "`lofo_certification.csv`; PlantVillage re-check per fold: `lofo_plantvillage_check.csv`.",
          "Never-seen conditions are never used for fitting, so their answer rate on a held-out farm is a "
          "genuine test of withholding."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m croptrust.phase9_unseen_farms")
    ap.add_argument("--arch", choices=("convnext", "vit"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Phase 2 best.pt for --arch")
    ap.add_argument("--phase3-cache", "--feature-cache", dest="phase3_cache", type=Path, required=True,
                    help="Phase 3 feature cache for --arch (rows.csv, features.npy, logits.npy)")
    ap.add_argument("--field", action="append", required=True, metavar="PRESET=FOLDER",
                    help="field dataset: cm_corn=<folder> and/or bd_corn=<folder> (repeat the flag)")
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--m2-as-novel", action="store_true",
                    help="treat Cameroon 'Helminthosporium leaf blight' as unmapped instead of Northern Leaf Blight")
    ap.add_argument("--keep-derived", action="store_true", help="also use segmented/augmented copies (not advised)")
    ap.add_argument("--inventory-only", action="store_true", help="index the datasets, print what was found, stop")
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args(argv)

    specs = dict(s.split("=", 1) for s in a.field)
    manifest = build_field_manifest({k: Path(v) for k, v in specs.items()}, a.keep_derived, a.m2_as_novel)
    print(inventory(manifest))
    if a.inventory_only:
        return 0
    out = a.reports / "phase9" / a.arch
    cert = json.loads((a.reports / "phase5" / f"fixed_rule_certification_{a.arch}.json").read_text())
    field = extract_field(a.arch, a.checkpoint, manifest, out / "field_features", a.batch_size)
    print("  loading Phase 3 cache ...")
    pvc = load_cache(a.phase3_cache)
    s = run(a.arch, pvc, field, cert, out, head=checkpoint_head(a.checkpoint, pvc.feats.shape[1]))
    bad = out / "field_features" / "unreadable_images.csv"
    if bad.exists():
        n_bad = len(pd.read_csv(bad))
        (out / "unreadable_images.csv").write_text(bad.read_text(encoding="utf-8"), encoding="utf-8")
        s["unreadable_images_left_out"] = n_bad
        (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        if n_bad:
            with open(out / "report.md", "a", encoding="utf-8") as fh:
                fh.write(f"\n{n_bad} damaged image file(s) could not be read and were left out "
                         "(listed in `unreadable_images.csv`).\n")
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"Wrote {out}")
    return 0 if s else 1


if __name__ == "__main__":
    raise SystemExit(main())
