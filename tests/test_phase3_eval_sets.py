"""Evaluation-set builder and path resolver tests on tiny fixture tables (no real data)."""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from croptrust.eval_sets import build_eval_sets, rel_to_dataset
from croptrust.features import PathResolver


def test_rel_to_dataset_windows_and_posix():
    assert rel_to_dataset(r"C:\Users\x\croptrust\data\cassava\train_images\a.jpg", "cassava") == "train_images/a.jpg"
    assert rel_to_dataset("/home/x/data/coco_val2017/val2017/1.jpg", "coco_val2017") == "val2017/1.jpg"
    with pytest.raises(ValueError):
        rel_to_dataset("/elsewhere/a.jpg", "cassava")


def test_build_eval_sets_roles_and_exclusions(tmp_path):
    split = pd.DataFrame({"uid": ["u1", "u2"], "image_id": ["Apple___Apple_scab/a.jpg", "Tomato___healthy/b.jpg"],
                          "label": ["Apple___Apple_scab", "Tomato___healthy"], "split_group": ["g1", "g2"],
                          "split": ["train", "test"]})
    split.to_csv(tmp_path / "split.csv", index=False)
    D = "/r/data"
    man = pd.DataFrame([
        ("plantvillage", "Apple___Black_rot/h.jpg", f"{D}/plantvillage/raw/color/Apple___Black_rot/h.jpg", "Apple___Black_rot", None, None, True),
        ("plant_pathology_2020", "Train_0", f"{D}/plant_pathology_2020/images/Train_0.jpg", "scab", None, None, True),
        ("plant_pathology_2020", "Train_1", f"{D}/plant_pathology_2020/images/Train_1.jpg", "healthy", None, None, True),
        ("plant_pathology_2020", "Train_2", f"{D}/plant_pathology_2020/images/Train_2.jpg", "multiple_diseases", None, None, True),
        ("cassava", "c.jpg", f"{D}/cassava/train_images/c.jpg", "Healthy", None, None, True),
        ("cassava", "bad.jpg", f"{D}/cassava/train_images/bad.jpg", "Healthy", None, None, False),
        ("digigreen", "1.jpg", f"{D}/digigreen/images/1.jpg", None, "Mango", None, True),
        ("digigreen", "2.jpg", f"{D}/digigreen/images/2.jpg", "Healthy", "Potato", None, True),
        ("coco_val2017", "9.jpg", f"{D}/coco_val2017/val2017/9.jpg", None, None, True, True),
        ("coco_val2017", "8.jpg", f"{D}/coco_val2017/val2017/8.jpg", None, None, False, True),
    ], columns=["dataset", "image_id", "path", "label", "crop", "non_plant_selected", "decode_ok"])
    man.to_csv(tmp_path / "man.csv", index=False)
    corr = pd.DataFrame({"source_dataset": ["plant_pathology_2020"] * 2, "source_label": ["scab", "healthy"],
                         "target_dataset": ["plantvillage"] * 2, "target_label": ["Apple___Apple_scab", "Apple___healthy"],
                         "status": ["APPROVED 2026-11-25", "NOT APPROVED"]})
    corr.to_csv(tmp_path / "corr.csv", index=False)
    (tmp_path / "summary.json").write_text(json.dumps({"roles": {"digigreen": {
        "unseen_crops_vs_primary": ["mango"], "shared_crops_with_primary": ["potato"]}}}))

    df, rep = build_eval_sets(tmp_path / "split.csv", tmp_path / "man.csv", tmp_path / "corr.csv", tmp_path / "summary.json")
    by = {s: g for s, g in df.groupby("set")}
    assert list(by["pv_train"]["rel_path"]) == ["Apple___Apple_scab/a.jpg"]
    assert list(by["near_ood_pv_heldout"]["rel_path"]) == ["Apple___Black_rot/h.jpg"]
    ext = by["ext_pp_apple"]
    assert list(ext["pv_label"]) == ["Apple___Apple_scab"] and list(ext["rel_path"]) == ["images/Train_0.jpg"]
    assert "healthy" not in set(df["source_label"])                     # unapproved mapping excluded
    assert list(by["far_plant_pp_multiple"]["source_label"]) == ["multiple_diseases"]
    assert list(by["far_plant_cassava"]["rel_path"]) == ["train_images/c.jpg"]  # decode failure excluded
    assert list(by["far_plant_digigreen"]["source_label"]) == ["Mango"]  # shared crop excluded
    assert list(by["far_nonplant_coco"]["rel_path"]) == ["val2017/9.jpg"]
    assert rep["excluded"]["digigreen crop shared with PlantVillage (pairs not approved)"] == 1
    assert rep["sets"]["pv_test"] == 1


def test_build_without_manifest_keeps_id_sets_and_reports_missing(tmp_path):
    pd.DataFrame({"uid": ["u"], "image_id": ["A/a.jpg"], "label": ["A"], "split_group": ["g"], "split": ["val"]}
                 ).to_csv(tmp_path / "s.csv", index=False)
    df, rep = build_eval_sets(tmp_path / "s.csv", tmp_path / "none.csv", tmp_path / "c.csv", tmp_path / "x.json")
    assert set(df["set"]) == {"pv_val"} and rep["missing_sources"]


def test_path_resolver_layouts(tmp_path):
    for p in ["train/Apple___x/a b .jpg", "raw/color/Tomato___y/c.jpg", "images/Train_0.jpg"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(tmp_path / p.replace(" .jpg", ".jpg") if p.endswith(" .jpg") else tmp_path / p)
    r = PathResolver(tmp_path)
    assert r.resolve("raw/color/Tomato___y/c.jpg") == tmp_path / "raw/color/Tomato___y/c.jpg"   # exact
    assert r.resolve("Tomato___y/c.jpg") == tmp_path / "raw/color/Tomato___y/c.jpg"             # other layout
    assert r.resolve("Apple___x/a b .jpg") == tmp_path / "train/Apple___x/a b.jpg"              # whitespace drift
    assert r.resolve("Train_0.jpg") == tmp_path / "images/Train_0.jpg"                          # unique name
    assert r.resolve("Nope/z.jpg") is None
