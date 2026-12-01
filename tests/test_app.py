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
    assert client.get("/").status_code == 200 and "Classify a leaf" in client.get("/").text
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
    assert [c["status"] for c in r["criteria"]] == ["met", "met", "met", "substitute"]
    s = json.loads((REPORTS / "phase4" / arch / "summary.json").read_text())
    cert = json.loads((REPORTS / "phase5" / f"fixed_rule_certification_{arch}.json").read_text())
    assert r["criteria"][0]["headline"] == s["accuracy"]["id_test"]
    assert r["criteria"][1]["headline"] == cert["risk_upper_bound"]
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
