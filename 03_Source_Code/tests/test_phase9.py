"""Phase 9 (unseen farms): dataset indexing and the leave-one-farm-out procedure, on synthetic
features with a known linear head and a farm-level domain shift."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("torch")

from croptrust.field_data import build_field_manifest, parse_cm_name  # noqa: E402
from croptrust.phase9_unseen_farms import Cache, recover_head, run  # noqa: E402

CORN_H, CORN_NLB, CORN_GLS = ("Corn_(maize)___healthy", "Corn_(maize)___Northern_Leaf_Blight",
                              "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot")


def _img(path, exif_dt=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (8, 8), (40, 120, 40))
    if exif_dt:
        ex = Image.Exif(); ex[306] = exif_dt
        im.save(path, exif=ex)
    else:
        im.save(path)


def test_real_dataset_layouts(tmp_path):
    """File and folder names exactly as listed from the real downloads on Kaggle."""
    cm = tmp_path / "cm" / "A Dataset for Early Detection of Corn Leaf Pests in Precision Agriculture" / "Data" / "Data"
    for d, names in {"Directory 1": ["C1M1S5-5_03_24-203.jpg", "C3M2S7-1_06_24-770.JPG", "C6SS9-18_04_21-1123.jpg",
                                     "C6M3S9-18_04_21-9855.jpg"],
                     "Directory 2": ["C1M1S5-5_03_24-89.png"], "Directory 4": ["C8M1S8-24_04_21-10896.jpg"],
                     "Directory 7": ["C4M1S8-27_05_24-923.jpg"], "Directory 8": ["C3M2S7-1_06_24-6773.jpg"]}.items():
        for n in names:
            _img(cm / d / n)
    bd = tmp_path / "bd" / "Seasonal Corn Leaf Disease Dataset A Multi-Year Collection for Robust Analysis" / \
        "Corn leaf disease dataset" / "Final corn dataset"
    _img(bd / "Healthy" / "IMG_20240210_161831.jpg")
    _img(bd / "Gray_leaf_spot" / "DSC_1366.JPG", "2023:01:03 09:00:00")
    _img(bd / "Gray_leaf_spot" / "image_256.JPG")
    _img(bd / "Common_rust" / "IMG_20230429_181806.png")
    _img(bd / "Maize Chlorotic Mottle Virus" / "DSC_1740.JPG")
    _img(bd / "Bacterial Leaf Streak" / "DSC_1146.JPG")
    m = build_field_manifest({"cm_corn": tmp_path / "cm", "bd_corn": tmp_path / "bd"})
    c = m[m.dataset == "cm_corn"].set_index(m[m.dataset == "cm_corn"]["path"].map(lambda p: p.split("/")[-1]))
    assert len(c) == 4                                     # only Directory 1 (originals)
    assert c.loc["C1M1S5-5_03_24-203.jpg", ["site", "label_raw", "role"]].tolist() == ["cm:C1", "pest_spodoptera_frugiperda", "novel"]
    assert c.loc["C3M2S7-1_06_24-770.JPG", "pv_label"] == CORN_NLB
    assert c.loc["C6SS9-18_04_21-1123.jpg", ["site", "pv_label"]].tolist() == ["cm:C6", CORN_H]
    b = m[m.dataset == "bd_corn"].set_index(m[m.dataset == "bd_corn"]["path"].map(lambda p: p.split("/")[-1]))
    assert len(b) == 6
    assert b.loc["IMG_20240210_161831.jpg", ["site", "site_source"]].tolist() == ["bd:2024-02", "file_name_capture_month"]
    assert b.loc["DSC_1366.JPG", ["site", "site_source"]].tolist() == ["bd:2023-01", "exif_capture_month"]
    assert b.loc["image_256.JPG", "site"] == "bd:all"
    assert b.loc["IMG_20230429_181806.png", "role"] == "heldout"
    assert set(b.loc[["DSC_1740.JPG", "DSC_1146.JPG"], "role"]) == {"novel"}


def test_parse_cm_name():
    assert parse_cm_name("F3-M2-V8-2023.05.12-017.jpg") == ("F3", "m2")
    assert parse_cm_name("field12_S_stage2_20230101_4.png") == ("field12", "s")
    assert parse_cm_name("IMG_1234.jpg") == (None, None)
    assert parse_cm_name("C1M1S5-5_03_24-203.jpg") == ("C1", "m1")
    assert parse_cm_name("C6SS9-18_04_21-1123.png") == ("C6", "s")
    assert parse_cm_name("C12M2S10-1_06_24-7.jpg") == ("C12", "m2")


def test_index_presets(tmp_path):
    cm = tmp_path / "cm"
    for f, c in [("F1", "S"), ("F1", "M2"), ("F2", "M1"), ("F2", "M3")]:
        _img(cm / "Dataset 1" / f"{f}-{c}-V4-2023.01.01-1.jpg")
    _img(cm / "Dataset 5 augmented" / "F1-S-V4-2023.01.01-1_aug.jpg")   # derived: skipped
    bd = tmp_path / "bd"
    _img(bd / "Healthy" / "a.jpg", "2023:02:10 10:00:00")
    _img(bd / "Gray_leaf_spot" / "b.jpg", "2024:03:01 09:00:00")
    _img(bd / "Common_rust" / "c.jpg")
    _img(bd / "Bacterial Leaf Streak" / "d.jpg")
    pd.DataFrame({"file": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], "Field site": ["X", "Y", "X", "Y"]}).to_csv(bd / "meta.csv", index=False)
    m = build_field_manifest({"cm_corn": cm, "bd_corn": bd})
    assert len(m) == 8                                                    # augmented copy skipped
    cmr = m[m.dataset == "cm_corn"].set_index("label_raw")
    assert cmr.loc["healthy", "pv_label"] == CORN_H and cmr.loc["helminthosporium_leaf_blight", "role"] == "trained"
    assert set(cmr["site"]) == {"cm:F1", "cm:F2"} and (cmr["site_source"] == "file_name").all()
    assert (cmr.loc[["pest_spodoptera_frugiperda", "pest_zonocerus_variegatus"], "role"] == "novel").all()
    bdr = m[m.dataset == "bd_corn"].set_index("label_raw")
    assert bdr.loc["grayleafspot", "pv_label"] == CORN_GLS and bdr.loc["commonrust", "role"] == "heldout"
    assert bdr.loc["bacterialleafstreak", "role"] == "novel"
    assert set(bdr["site"]) == {"bd:X", "bd:Y"} and (bdr["site_source"] == "metadata").all()
    # without metadata: capture month from EXIF
    (bd / "meta.csv").unlink()
    m2 = build_field_manifest({"bd_corn": bd}).set_index("label_raw")
    assert m2.loc["healthy", "site"] == "bd:2023-02" and m2.loc["healthy", "site_source"] == "exif_capture_month"
    assert m2.loc["commonrust", "site"] == "bd:all"
    assert build_field_manifest({"cm_corn": cm}, m2_as_novel=True).set_index("label_raw").loc[
        "helminthosporium_leaf_blight", "role"] == "novel"


def _synthetic(tmp_path):
    """34-class 'PlantVillage' features with a linear head; 4 farms whose photos are shifted
    away from PlantVillage, with trained classes (healthy, NLB) and a never-seen pest."""
    rng = np.random.default_rng(0)
    d = 24
    classes = [f"C{i:02d}" for i in range(31)] + [CORN_GLS, CORN_H, CORN_NLB]
    classes = sorted(classes)
    centers = rng.normal(size=(34, d)) * 3
    W, b = rng.normal(size=(34, d)).astype(np.float32), rng.normal(size=34).astype(np.float32)
    W = (centers / 3).astype(np.float32)  # head aligned with the clusters
    rows, feats = [], []
    for group, n in [("fit_train", 40), ("fit_val", 8), ("fit_calib", 12), ("id_test", 8)]:
        for k, c in enumerate(classes):
            feats.append(centers[k] + rng.normal(size=(n, d)) * 0.6)
            rows += [{"ood_group": group, "label": c}] * n
    for g in ("near_ood", "far_ood_cassava", "far_ood_coco"):
        feats.append(rng.normal(size=(50, d)) * 0.6 + rng.normal(size=d) * 6)
        rows += [{"ood_group": g, "label": ""}] * 50
    F = np.vstack(feats).astype(np.float32)
    pv = Cache(pd.DataFrame(rows), F, (F @ W.T + b).astype(np.float32))

    shift = rng.normal(size=d) * 2.5            # field photos look different from the lab
    frows, ff = [], []
    for farm in range(4):
        fshift = shift + rng.normal(size=d) * 0.4
        for raw, pvl, n in [("healthy", CORN_H, 30), ("blight", CORN_NLB, 30), ("pest", "", 15)]:
            if pvl:
                ctr = centers[classes.index(pvl)]
            else:
                ctr = rng.normal(size=d) * 3
            ff.append(ctr + fshift + rng.normal(size=(n, d)) * 0.6)
            frows += [{"path": f"f{farm}_{raw}_{i}.jpg", "dataset": "cm_corn", "label_raw": raw,
                       "role": "trained" if pvl else "novel", "pv_label": pvl, "site": f"cm:F{farm}",
                       "site_source": "file_name"} for i in range(n)]
    Ff = np.vstack(ff).astype(np.float32)
    field = Cache(pd.DataFrame(frows), Ff, (Ff @ W.T + b).astype(np.float32))
    return pv, field, W, b


def test_recover_head_is_exact(tmp_path):
    pv, _, W, b = _synthetic(tmp_path)
    W2, b2 = recover_head(pv.feats, pv.logits)
    assert np.allclose(W2, W, atol=1e-3) and np.allclose(b2, b, atol=1e-3)


def test_leave_one_farm_out(tmp_path):
    pv, field, W, b = _synthetic(tmp_path)
    from croptrust.phase9_unseen_farms import PVData, fit_rule
    base = fit_rule(PVData(pv), W, b)          # Phase 5 procedure on PlantVillage only
    cert = {"temperature": base.temperature, "knn_threshold": base.knn_threshold, "conformal_qhat": base.qhat}
    s = run("convnext", pv, field, cert, tmp_path / "out")
    zs, lo = s["zero_shot"], s["lofo"]
    assert lo["n_folds"] == 4
    # zero-shot: shifted field photos are mostly refused
    assert zs["trained"]["answer_rate"] < 0.3
    # adaptation on OTHER farms makes the held-out farm answerable and accurate...
    ad = lo["adapted"]["trained"]
    assert ad["answer_rate"] > zs["trained"]["answer_rate"] + 0.3 and ad["accuracy_answered"] > 0.9
    # ...while never-seen pests on the held-out farm are still mostly withheld
    assert lo["adapted"]["novel"]["answer_rate"] < 0.2
    # PlantVillage behaviour preserved
    pc = lo["plantvillage_check_mean"]
    assert pc["id_test_answer_rate"] > 0.85 and pc["id_test_accuracy_answered"] > 0.95
    assert pc["far_ood_coco_answer_rate"] < 0.05
    # files
    out = tmp_path / "out"
    for f in ("zero_shot_by_site.csv", "lofo_by_site.csv", "lofo_certification.csv",
              "lofo_plantvillage_check.csv", "summary.json", "report.md", "adapted_rule.npz", "field_inventory.csv"):
        assert (out / f).exists(), f
    lofo = pd.read_csv(out / "lofo_by_site.csv")
    assert set(lofo["held_out_site"]) == {f"cm:F{i}" for i in range(4)}
    certs = pd.read_csv(out / "lofo_certification.csv")
    assert (certs["n_field_train_sites"] == 3).all()    # the held-out farm never used for fitting
    assert json.loads((out / "summary.json").read_text())["deployed_rule"]["file"] == "adapted_rule.npz"


def test_held_out_farm_never_in_fit(tmp_path, monkeypatch):
    """Every photo passed to fit_rule in a fold comes from a farm other than the held-out one."""
    pv, field, W, b = _synthetic(tmp_path)
    import croptrust.phase9_unseen_farms as p9
    seen = []
    real = p9.fit_rule

    def spy(pvd, W0, b0, Xh=None, yh=None, Xs=None, ys=None):
        seen.append((Xh, Xs))
        return real(pvd, W0, b0, Xh, yh, Xs, ys)

    monkeypatch.setattr(p9, "fit_rule", spy)
    base = real(p9.PVData(pv), W, b)
    p9.run("convnext", pv, field, {"temperature": base.temperature, "knn_threshold": base.knn_threshold,
                                   "conformal_qhat": base.qhat}, tmp_path / "o")
    farms = field.rows["site"].to_numpy()
    for fold, (Xh, Xs) in zip(sorted(set(farms)), seen):
        used = np.vstack([Xh, Xs])
        held = field.feats[farms == fold]
        assert not (used[:, None, :] == held[None, :, :]).all(-1).any()


def test_cache_without_fit_val(tmp_path):
    """Phase 3 caches made before fit_val existed: T falls back to the selection half."""
    pv, field, W, b = _synthetic(tmp_path)
    keep = (pv.rows["ood_group"] != "fit_val").to_numpy()
    pv2 = Cache(pv.rows[keep].reset_index(drop=True), pv.feats[keep], pv.logits[keep])
    from croptrust.phase9_unseen_farms import PVData, fit_rule
    d = PVData(pv2)
    assert "selection" in d.temperature_data and (d.val == d.sel).all()
    base = fit_rule(d, W, b)
    s = run("convnext", pv2, field, {"temperature": base.temperature, "knn_threshold": base.knn_threshold,
                                     "conformal_qhat": base.qhat}, tmp_path / "o")
    assert "selection" in s["temperature_fitted_on"] and s["lofo"]["adapted"]["trained"]["accuracy_answered"] > 0.9


def test_extract_leaves_out_damaged_images(tmp_path):
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    from croptrust.phase9_unseen_farms import extract_field
    m = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=3)
    torch.save({"model_state_dict": m.state_dict(), "class_to_idx": {"a": 0, "b": 1, "c": 2}}, tmp_path / "ck.pt")
    paths = []
    for i in range(3):
        p = tmp_path / f"C1SS5-1_01_24-{i}.jpg"
        Image.fromarray((np.random.default_rng(i).random((300, 300, 3)) * 255).astype("uint8")).save(p, quality=90)
        paths.append(str(p))
    data = open(paths[1], "rb").read()
    open(paths[1], "wb").write(data[: len(data) - 40])          # truncated, like the real damaged file
    man = pd.DataFrame({"path": paths, "dataset": "cm_corn", "label_raw": "healthy", "role": "trained",
                        "pv_label": CORN_H, "site": "cm:C1", "site_source": "file_name"})
    c = extract_field("convnext", tmp_path / "ck.pt", man, tmp_path / "ff", batch_size=2, device="cpu")
    assert list(c.rows["path"]) == [paths[0], paths[2]] and c.feats.shape == (2, 768)
    bad = pd.read_csv(tmp_path / "ff" / "unreadable_images.csv")
    assert list(bad["path"]) == [paths[1]] and "truncated" in bad["error"][0]
    again = extract_field("convnext", tmp_path / "ck.pt", man, tmp_path / "ff", batch_size=2, device="cpu")
    assert list(again.rows["path"]) == [paths[0], paths[2]]   # cache re-used, damaged file still left out
    # re-using the cache must take roles from the CURRENT manifest (bug: --m2-as-novel was ignored)
    man2 = man.assign(role="novel", pv_label="")
    third = extract_field("convnext", tmp_path / "ck.pt", man2, tmp_path / "ff", batch_size=2, device="cpu")
    assert (third.rows["role"] == "novel").all() and np.allclose(third.feats, again.feats)


def test_merged_knn_equals_full_bank():
    from croptrust.ood_scores import KNNDistanceScorer
    from croptrust.phase9_unseen_farms import MergedKNN
    rng = np.random.default_rng(3)
    pv, fb = rng.normal(size=(500, 16)).astype(np.float32), rng.normal(size=(40, 16)).astype(np.float32) + 1
    q = np.vstack([rng.normal(size=(60, 16)), fb[:10] + 0.01]).astype(np.float32)   # some queries sit on field photos
    ref = KNNDistanceScorer(k=10).fit(np.vstack([pv, fb])).score(q)
    assert np.allclose(MergedKNN(pv, fb).score(q), ref, atol=1e-5)
    assert np.allclose(MergedKNN(pv).score(q), KNNDistanceScorer(k=10).fit(pv).score(q), atol=1e-5)
    assert np.allclose(MergedKNN(pv, fb).score(q), ref, atol=1e-5)                    # second call: cached PV part
