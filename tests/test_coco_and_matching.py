"""Tests for the COCO plant filter and the Digital Green match proposer.

The fixtures are tiny files written to pytest's temporary directory in the official COCO JSON
layout. They check code behaviour only. They are not COCO data and never reach data/ or any report.
"""
import json

import pandas as pd
import pytest
from PIL import Image

from croptrust.config import COCO_PLANT_STUFF_NAMES, COCO_PLANT_THING_NAMES
from croptrust.data.manifests import coco_manifest
from croptrust.data.unified import _norm_disease, propose_digigreen_matches


def _coco_fixture(root, with_stuff=True):
    (root / "val2017").mkdir(parents=True)
    (root / "annotations").mkdir()
    things = [{"id": i + 1, "name": n, "supercategory": "x"} for i, n in
              enumerate(["person", "car", *COCO_PLANT_THING_NAMES])]
    tid = {c["name"]: c["id"] for c in things}
    imgs = [{"id": i, "file_name": f"{i:012d}.jpg", "width": 10, "height": 10, "license": 4,
             "flickr_url": f"http://f/{i}", "coco_url": f"http://c/{i}"} for i in (1, 2, 3, 4)]
    for im in imgs:
        Image.new("RGB", (10, 10)).save(root / "val2017" / im["file_name"])
    anns = [{"image_id": 1, "category_id": tid["person"], "area": 5},
            {"image_id": 2, "category_id": tid["potted plant"], "area": 5},
            {"image_id": 3, "category_id": tid["car"], "area": 5}]
    inst = {"images": imgs, "annotations": anns, "categories": things,
            "licenses": [{"id": 4, "name": "Attribution License", "url": "http://cc/by"}]}
    (root / "annotations" / "instances_val2017.json").write_text(json.dumps(inst))
    if with_stuff:
        scats = [{"id": 100 + i, "name": n, "supercategory": "s"} for i, n in
                 enumerate(["sky-other", "road", *COCO_PLANT_STUFF_NAMES])]
        sid = {c["name"]: c["id"] for c in scats}
        sanns = [{"image_id": 3, "category_id": sid["tree"], "area": 2},
                 {"image_id": 1, "category_id": sid["sky-other"], "area": 50},
                 {"image_id": 4, "category_id": sid["road"], "area": 100}]
        (root / "annotations" / "stuff_val2017.json").write_text(
            json.dumps({"images": imgs, "annotations": sanns, "categories": scats}))


def test_coco_plant_filter(tmp_path):
    _coco_fixture(tmp_path)
    m = coco_manifest(tmp_path).set_index("coco_id")
    assert bool(m.loc[1, "non_plant_selected"]) and bool(m.loc[4, "non_plant_selected"])
    assert m.loc[2, "exclusion_reason"] == "thing:potted plant" and not m.loc[2, "non_plant_selected"]
    assert m.loc[3, "exclusion_reason"] == "stuff:tree" and m.loc[3, "plant_stuff_area_frac"] == pytest.approx(0.02)
    assert m.loc[1, "license_name"] == "Attribution License" and m.loc[1, "flickr_url"] == "http://f/1"
    assert not m["labelled"].any() and m["label"].isna().all()      # never a crop-condition label


def test_coco_without_stuff_selects_nothing(tmp_path):
    _coco_fixture(tmp_path, with_stuff=False)
    m = coco_manifest(tmp_path)
    assert not m["non_plant_selected"].any()                         # cannot certify non-plant without stuff
    assert m["exclusion_reason"].str.contains("stuff annotations missing").sum() == 3


def test_disease_name_normalisation():
    assert _norm_disease("Late_blight") == _norm_disease("Late Blight") == "late blight"
    assert _norm_disease("Haunglongbing_(Citrus_greening)") == "haunglongbing"


def test_digigreen_matches_require_same_crop_and_disease():
    u = pd.DataFrame({
        "source_dataset": ["plantvillage", "plantvillage", "digigreen", "digigreen", "digigreen", "digigreen"],
        "label": ["Potato___Late_blight", "Tomato___Late_blight", "Late Blight", "Late Blight", "Thrips", "Late Blight"],
        "condition": ["Late_blight", "Late_blight", "Late Blight", "Late Blight", "Thrips", "Late Blight"],
        "crop_norm": ["potato", "tomato", "potato", "chilli", "potato", "potato"],
        "experts_agree": [None, None, True, True, True, False]})
    c = propose_digigreen_matches(u)
    assert len(c) == 1 and c.iloc[0]["plantvillage_label"] == "Potato___Late_blight" and c.iloc[0]["n_images"] == 1
    assert c.iloc[0]["status"].startswith("PROPOSED")
