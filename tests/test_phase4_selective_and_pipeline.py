"""Phase 4: selective classification, val manifest, and the evaluate_calibration pipeline run
end to end on a small synthetic cache in the exact croptrust.extract_features format."""
import json

import numpy as np
import pandas as pd
import pytest

from croptrust.calibration import softmax
from croptrust.conformal import aps_scores, conformal_quantile
from croptrust.evaluate_calibration import calib_halves, compare, label_indices, run
from croptrust.selective import (accuracy_at_coverage, aurc, coverage_at_risk, eaurc, oracle_aurc,
                                 risk_coverage)
from croptrust.val_manifest import build_val_manifest


# --------------------------------------------------------------------------- selective
def test_risk_coverage_by_hand():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 0, 1, 1])
    cov, risk = risk_coverage(conf, correct)
    assert np.allclose(cov, [0.25, 0.5, 0.75, 1.0])
    assert np.allclose(risk, [0, 1 / 2, 1 / 3, 1 / 4])
    assert aurc(conf, correct) == pytest.approx(np.mean([0, 1 / 2, 1 / 3, 1 / 4]))
    assert accuracy_at_coverage(conf, correct, 0.5) == 0.5
    assert coverage_at_risk(conf, correct, 0.0) == 0.25


def test_oracle_and_eaurc():
    correct = np.array([1, 1, 0, 1, 0])
    assert eaurc(correct.astype(float), correct) == pytest.approx(0.0)
    bad = eaurc(-correct.astype(float), correct)        # worst ranking
    assert bad > 0 and oracle_aurc(correct) < aurc(-correct.astype(float), correct)


def test_aps_inclusive_score_definition():
    p = np.array([[0.5, 0.3, 0.2]])
    assert aps_scores(p, np.array([1]), randomised=False)[0] == pytest.approx(0.8)  # 0.5 + 0.3 incl. true
    assert aps_scores(p, np.array([0]), randomised=False)[0] == pytest.approx(0.5)


# --------------------------------------------------------------------------- val manifest
def test_build_val_manifest(tmp_path):
    pd.DataFrame({"uid": ["a", "b", "c"], "image_id": ["Tomato___healthy/x 1.JPG", "Apple___Apple_scab/y.jpg", "Z/z.jpg"],
                  "label": ["Tomato___healthy", "Apple___Apple_scab", "Z"], "split_group": ["g1", "g2", "g3"],
                  "split": ["val", "val", "train"]}).to_csv(tmp_path / "s.csv", index=False)
    v = build_val_manifest(tmp_path / "s.csv")
    assert list(v["rel_path"]) == ["plantvillage/raw/color/Tomato___healthy/x 1.JPG",
                                   "plantvillage/raw/color/Apple___Apple_scab/y.jpg"]
    assert set(v["ood_group"]) == {"fit_val"} and list(v["crop"]) == ["tomato", "apple"]


# --------------------------------------------------------------------------- pipeline
CLASSES = ["Apple___Apple_scab", "Apple___Cedar_apple_rust", "Tomato___healthy", "Tomato___Late_blight"]


def _cache(d, groups, seed, T_true=2.0, d_feat=8):
    """Write logits.npy / features.npy / rows.csv / class_to_idx.json like extract_features."""
    rng = np.random.default_rng(seed)
    c2i = {c: i for i, c in enumerate(CLASSES)}
    rows, L, F = [], [], []
    for g, n in groups.items():
        for i in range(n):
            if g == "external_plant_pathology":
                src = ["scab", "rust"][i % 2]
                y = c2i[{"scab": CLASSES[0], "rust": CLASSES[1]}[src]]
                label = src
            elif g.startswith(("near_ood", "far_ood")):
                y, label = None, ("" if g == "far_ood_coco" else "x")
            else:
                y = i % len(CLASSES)
                label = CLASSES[y]
            z = rng.normal(size=len(CLASSES)) * 2.5
            if y is not None:
                z[y] += 4.0
                # labels drawn from softmax(z / T_true): the model is over-confident by T_true
                y_draw = rng.choice(len(CLASSES), p=softmax(z[None], T_true)[0])
                if not g.startswith("external"):
                    label = CLASSES[y_draw]
            L.append(z)
            F.append(rng.normal(size=d_feat) + (0 if y is None else y))
            rows.append({"dataset": "plantvillage", "image_id": f"{label}/{g}_{i}.jpg",
                         "rel_path": f"plantvillage/raw/color/{label}/{g}_{i}.jpg", "label": label,
                         "crop": "", "ood_group": g, "ood_label": 0 if g.startswith(("near", "far")) else 1})
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "logits.npy", np.array(L, np.float32))
    np.save(d / "features.npy", np.array(F, np.float32))
    pd.DataFrame(rows).to_csv(d / "rows.csv", index=False)
    (d / "class_to_idx.json").write_text(json.dumps(c2i))
    return pd.DataFrame(rows)


@pytest.fixture
def corr(tmp_path):
    p = tmp_path / "corr.csv"
    pd.DataFrame({"source_dataset": ["plant_pathology_2020"] * 3, "source_label": ["scab", "rust", "healthy"],
                  "target_dataset": ["plantvillage"] * 3,
                  "target_label": [CLASSES[0], CLASSES[1], "Apple___healthy"],
                  "status": ["APPROVED 2026-11-25", "APPROVED 2026-11-25", "NOT APPROVED"]}).to_csv(p, index=False)
    return p


def test_label_indices_translates_only_approved(corr):
    from croptrust.evaluate_calibration import approved_pairs
    rows = pd.DataFrame({"label": ["scab", CLASSES[2], ""], "ood_group": ["external_plant_pathology", "id_test", "far_ood_coco"]})
    c2i = {c: i for i, c in enumerate(CLASSES)}
    assert list(label_indices(rows, c2i, approved_pairs(corr))) == [0, 2, -1]
    with pytest.raises(ValueError):
        label_indices(pd.DataFrame({"label": ["healthy"], "ood_group": ["external_plant_pathology"]}),
                      c2i, approved_pairs(corr))


def test_pipeline_end_to_end_val_protocol(tmp_path, corr):
    main = _cache(tmp_path / "main", {"fit_train": 400, "fit_calib": 3000, "id_test": 3000,
                                      "external_plant_pathology": 300, "near_ood": 200, "far_ood_coco": 100}, 0)
    _cache(tmp_path / "val", {"fit_val": 3000}, 1)
    out = tmp_path / "out"
    s = run("convnext", tmp_path / "main", tmp_path / "val", out, corr, tmp_path / "unused.csv")
    assert s["temperature"] == pytest.approx(2.0, rel=0.15)          # recovers the planted over-confidence
    c = s["calibration"]
    assert c["id_test/temperature_scaled"]["ece_15_width"] < c["id_test/uncalibrated"]["ece_15_width"]
    assert s["conformal"]["lac@0.1/id_test"]["coverage"] >= 0.9 - 0.02
    assert s["conformal"]["aps@0.1/id_test"]["coverage"] >= 0.9 - 0.02
    assert {"id_test/mahalanobis", "id_test/knn_distance", "external_plant_pathology/softmax_T"} <= set(s["selective"])
    for f in ("calibration_metrics.csv", "conformal_metrics.csv", "selective_metrics.csv", "temperature.json",
              "conformal_qhat.json", "fig_reliability.png", "fig_risk_coverage.png", "phase4_report_convnext.md"):
        assert (out / f).exists(), f
    # nothing about OOD groups has a coverage number (they have no label)
    conf = pd.read_csv(out / "conformal_metrics.csv")
    assert conf.loc[conf["group"].isin(["near_ood", "far_ood_coco"]), "coverage"].isna().all()

    _cache(tmp_path / "main2", {"fit_train": 400, "fit_calib": 1000, "id_test": 1000}, 2)
    run("vit", tmp_path / "main2", tmp_path / "val", tmp_path / "out2", corr, tmp_path / "x.csv",
        feature_scores=False)
    text = compare([out, tmp_path / "out2"], tmp_path / "cmp.md")
    assert "| Temperature T |" in text and "n/a" in text  # vit run has no external group


def test_pipeline_calib_half_fallback(tmp_path, corr):
    rows = _cache(tmp_path / "main", {"fit_train": 200, "fit_calib": 2000, "id_test": 1000}, 3)
    cal = rows[rows["ood_group"] == "fit_calib"]
    pd.DataFrame({"image_id": cal["image_id"], "split_group": [f"g{i // 3}" for i in range(len(cal))]}
                 ).to_csv(tmp_path / "split.csv", index=False)
    h = calib_halves(cal.reset_index(drop=True), tmp_path / "split.csv")
    groups = np.array([f"g{i // 3}" for i in range(len(cal))])
    for g in np.unique(groups):                              # a split_group never straddles halves
        assert len(set(h[groups == g])) == 1
    assert 0.35 < h.mean() < 0.65
    s = run("convnext", tmp_path / "main", None, tmp_path / "out", corr, tmp_path / "split.csv",
            temperature_on="calib_half", feature_scores=False)
    assert "Fallback" in s["protocol"]
    with pytest.raises(SystemExit):
        run("convnext", tmp_path / "main", None, tmp_path / "o2", corr, tmp_path / "split.csv")


def test_conformal_quantile_is_order_statistic():
    s = np.random.default_rng(0).uniform(size=99)
    assert conformal_quantile(s, 0.1) == np.sort(s)[89]      # ceil(100 * 0.9) = 90th smallest
