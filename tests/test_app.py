"""Phase 7 app: the real (non-demo) path with a checkpoint in the Phase 2 format and a feature
cache in the Phase 3 format, built from an untrained network so no download is needed.
Thresholds and temperature are the measured ones in reports/."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from croptrust.app.server import create_app  # noqa: E402
from croptrust.app.service import ARCH_MODEL_NAMES, CropTrustService, Thresholds, pretty_label  # noqa: E402

REPORTS = Path(__file__).resolve().parents[1] / "reports"
CLASSES = ["Apple___Apple_scab", "Corn_(maize)___Northern_Leaf_Blight", "Tomato___Late_blight", "Tomato___healthy"]


def _img(seed):
    return Image.fromarray((np.random.default_rng(seed).random((240, 320, 3)) * 255).astype("uint8"))


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("app")
    torch.manual_seed(0)
    model = timm.create_model(ARCH_MODEL_NAMES["convnext"], pretrained=False, num_classes=len(CLASSES))
    with torch.no_grad():  # make class 2 dominant so the confidence check can pass
        model.head.fc.bias.zero_(); model.head.fc.bias[2] = 50.0
    torch.save({"model_state_dict": model.state_dict(), "class_to_idx": {c: i for i, c in enumerate(CLASSES)}, "epoch": 6},
               d / "best.pt")
    # Phase 3 cache whose fit_train rows are the features of images 0..7
    model.eval()
    from croptrust.dataset import build_transforms
    tf = build_transforms(224, train=False)
    with torch.no_grad():
        feats = [model.forward_head(model.forward_features(tf(_img(s)).unsqueeze(0)), pre_logits=True).numpy()[0] for s in range(8)]
    cache = d / "cache"; cache.mkdir()
    np.save(cache / "features.npy", np.stack(feats + [np.zeros_like(feats[0])]).astype(np.float32))
    pd.DataFrame({"ood_group": ["fit_train"] * 8 + ["id_test"]}).to_csv(cache / "rows.csv", index=False)
    return d, cache


def test_thresholds_are_the_measured_ones():
    t = Thresholds.from_reports("convnext", REPORTS)
    assert t.temperature == pytest.approx(1.15448, rel=1e-4)
    assert t.knn == pytest.approx(-0.656529, rel=1e-5) and t.qhat == pytest.approx(0.0062925, rel=1e-4)


def test_pretty_label():
    assert pretty_label("Corn_(maize)___Northern_Leaf_Blight") == ("Corn (maize)", "Northern leaf blight")
    assert pretty_label("Pepper,_bell___healthy") == ("Pepper bell", "Healthy")


def test_three_outcomes(setup):
    d, cache = setup
    svc = CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu")
    assert svc.bank_size == 8                                   # only fit_train rows are used
    r = svc.classify(_img(3))                                   # a "training" image, dominant class
    assert r["status"] == "predicted" and r["class"] == "Tomato___Late_blight"
    assert (r["crop"], r["condition"]) == ("Tomato", "Late blight") and 0 < r["confidence"] <= 1
    # unsure: same familiar image, but the model is not confident
    with torch.no_grad():
        svc.model.head.fc.bias.zero_()
    assert svc.classify(_img(3))["status"] == "unsure"
    # unfamiliar: the feature bank holds nothing like the image
    svc.knn.fit(-np.ones((8, svc.model.num_features), dtype=np.float32))
    assert svc.classify(_img(3))["status"] == "unfamiliar"


def test_http_api(setup):
    d, cache = setup
    client = TestClient(create_app(CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu")))
    assert client.get("/").status_code == 200 and "Classify leaves" in client.get("/").text
    assert client.get("/api/health").json()["feature_bank"] == 8
    b = io.BytesIO(); _img(5).save(b, "PNG")
    r = client.post("/api/classify", files={"file": ("leaf.png", b.getvalue(), "image/png")})
    assert r.status_code == 200 and r.json()["status"] == "predicted" and r.json()["demo"] is False
    bad = client.post("/api/classify", files={"file": ("a.txt", b"not an image", "text/plain")})
    assert bad.status_code == 400


def test_checks_explain_each_outcome(setup):
    d, cache = setup
    svc = CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu")
    r = svc.classify(_img(3))
    assert r["checks"]["familiar"] and r["checks"]["conformal_set_size"] == 1 and r["checks"]["confident"]
    assert r["checks"]["knn_limit"] == pytest.approx(0.656529, rel=1e-5)
    with torch.no_grad():
        svc.model.head.fc.bias.zero_()
    u = svc.classify(_img(3))
    assert u["status"] == "unsure" and not u["checks"]["confident"]
    assert 1 <= len(u["candidates"]) <= 3 and all({"crop", "condition", "probability"} <= set(c) for c in u["candidates"])
    svc.knn.fit(-np.ones((8, svc.model.num_features), dtype=np.float32))
    f = svc.classify(_img(3))
    assert f["status"] == "unfamiliar" and not f["checks"]["familiar"] and "candidates" not in f


@pytest.mark.parametrize("arch", ["convnext", "vit"])
def test_report_matches_measured_results(arch):
    from croptrust.app.report import build_report

    r = build_report(arch, REPORTS)
    assert [c["key"] for c in r["criteria"]] == ["accuracy", "errors", "calibration", "farms"]
    farms_measured = (REPORTS / "phase9" / arch / "summary.json").exists()
    assert [c["status"] for c in r["criteria"]] == ["met", "met", "met", "met" if farms_measured else "substitute"]
    s = json.loads((REPORTS / "phase4" / arch / "summary.json").read_text())
    cert = json.loads((REPORTS / "phase5" / f"fixed_rule_certification_{arch}.json").read_text())
    assert r["criteria"][0]["headline"] == s["accuracy"]["id_test"]
    assert r["criteria"][1]["headline"] == cert["risk_upper_bound"]
    if farms_measured:
        p9 = json.loads((REPORTS / "phase9" / arch / "summary.json").read_text())
        assert r["criteria"][3]["headline"] == p9["lofo"]["adapted"]["trained"]["accuracy_answered"]
    else:
        assert r["criteria"][3]["headline"] == s["accuracy"]["external_plant_pathology"]
    ev = pd.read_csv(REPORTS / "phase5" / f"fixed_rule_evaluation_{arch}.csv").set_index("ood_group")
    for g in r["groups"]:
        assert g["answered"] == ev.loc[g["group"], "n_answered"]
    assert len(r["groups"]) == 6 and r["groups"][0]["familiar"]


def test_report_endpoint(setup):
    d, cache = setup
    client = TestClient(create_app(CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu")))
    rep = client.get("/api/report").json()
    assert rep["arch"] == "convnext" and rep["criteria"][1]["facts"][2][1] == "0 of 25,757"
    assert "Model report" in client.get("/").text


def test_adapted_rule_is_used(setup, tmp_path):
    d, cache = setup
    base = CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu")
    W = np.zeros((len(CLASSES), base.model.num_features), np.float32)
    b = np.zeros(len(CLASSES), np.float32); b[1] = 50.0      # adapted head always says class 1
    np.savez(tmp_path / "a.npz", W=W, b=b, temperature=1.0, knn_threshold=-10.0, qhat=0.05,
             field_bank=np.ones((3, base.model.num_features), np.float32), classes=np.array(CLASSES))
    svc = CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu", adapted=tmp_path / "a.npz")
    assert svc.bank_size == 8 + 3 and svc.thresholds.knn == -10.0
    r = svc.classify(_img(3))
    assert r["adapted"] and r["status"] == "predicted" and r["class"] == CLASSES[1]
    np.savez(tmp_path / "bad.npz", W=W, b=b, temperature=1.0, knn_threshold=-10.0, qhat=0.05,
             field_bank=np.ones((3, base.model.num_features), np.float32), classes=np.array(CLASSES[::-1]))
    with pytest.raises(ValueError):
        CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu", adapted=tmp_path / "bad.npz")


def test_report_uses_phase9_when_present(tmp_path):
    import shutil

    from croptrust.app.report import build_report

    rep = tmp_path / "reports"
    shutil.copytree(REPORTS / "phase3", rep / "phase3"); shutil.copytree(REPORTS / "phase4", rep / "phase4")
    shutil.copytree(REPORTS / "phase5", rep / "phase5")
    (rep / "phase9" / "convnext").mkdir(parents=True)
    (rep / "phase9" / "convnext" / "summary.json").write_text(json.dumps({
        "n_images": 1300, "datasets": {"cm_corn": {"images": 1300, "sites": 6, "site_source": ["file_name"]}},
        "zero_shot": {"trained": {"n": 700, "answered": 7, "answer_rate": 0.01, "accuracy_answered": 0.57}},
        "lofo": {"n_folds": 6, "folds_certified": 6, "max_risk_upper_bound": 0.01,
                 "adapted": {"trained": {"n": 700, "answered": 560, "answer_rate": 0.8, "accuracy_answered": 0.95},
                             "novel": {"n": 600, "answered": 30, "answer_rate": 0.05}},
                 "zero_shot_same_farms": {}, "plantvillage_check_mean": {}}}))
    farms = build_report("convnext", rep)["criteria"][3]
    assert farms["status"] == "met" and farms["headline"] == 0.95
    assert dict(farms["facts"])["Folds certified"] == "6 / 6"
    assert build_report("vit", rep)["criteria"][3]["status"] == "substitute"   # no ViT run yet


def test_layers_explain_each_outcome(setup):
    """The page's layer-by-layer view: every stage reported, consistent with the decision."""
    d, cache = setup
    svc = CropTrustService("convnext", d / "best.pt", cache, REPORTS, device="cpu")
    r = svc.classify(_img(3))
    L = r["layers"]
    assert r["status"] == "predicted"
    assert L["backbone"]["top"][0]["class"] == r["class"] and len(L["backbone"]["top"]) == 3
    assert L["familiarity"]["passed"] and L["familiarity"]["distance"] <= L["familiarity"]["limit"]
    assert L["calibrated"]["reached"] and L["calibrated"]["top"][0]["probability"] == pytest.approx(r["confidence"])
    assert L["conformal"]["passed"] and [c["class"] for c in L["conformal"]["set"]] == [r["class"]]
    probs = [c["probability"] for c in L["backbone"]["top"]]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
    with torch.no_grad():
        svc.model.head.fc.bias.zero_()
    u = svc.classify(_img(3))
    assert u["status"] == "unsure" and u["layers"]["calibrated"]["reached"] and not u["layers"]["conformal"]["passed"]
    assert len(u["layers"]["conformal"]["set"]) != 1
    svc.knn.fit(-np.ones((8, svc.model.num_features), dtype=np.float32))
    f = svc.classify(_img(3))
    assert f["status"] == "unfamiliar" and not f["layers"]["familiarity"]["passed"]
    assert not f["layers"]["calibrated"]["reached"] and not f["layers"]["conformal"]["reached"]
    assert len(f["layers"]["backbone"]["top"]) == 3                     # the backbone always runs
