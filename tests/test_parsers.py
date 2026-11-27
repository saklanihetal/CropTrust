"""Parser and manifest tests for the three datasets that could not be downloaded yet.

These tests write tiny fixture folders in pytest's temporary directory that follow each
publisher's documented FILE LAYOUT (column names, folder names). They check that the parsing
code reads such a layout correctly. They contain no real or invented dataset statistics, are
never written to data/, and nothing in the audit report comes from them. The real files are
audited only after you download them.
"""
import json
import zipfile

import pandas as pd
from PIL import Image

from croptrust.data import manifests as M
from croptrust.data.unified import build_unified, norm_crop
from croptrust.data.verify import verify_zip


def _img(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (10, 120, 30)).save(p)


def test_cassava_layout(tmp_path):
    (tmp_path / "train_images").mkdir()
    pd.DataFrame({"image_id": ["a.jpg", "b.jpg"], "label": [3, 4]}).to_csv(tmp_path / "train.csv", index=False)
    (tmp_path / "label_num_to_disease_map.json").write_text(json.dumps({"3": "Disease X", "4": "Healthy"}))
    _img(tmp_path / "train_images" / "a.jpg")  # b.jpg deliberately absent
    _img(tmp_path / "test_images" / "t.jpg")
    m = M.cassava_manifest(tmp_path)
    assert list(m["label"][:2]) == ["Disease X", "Healthy"] and pd.isna(m["label"].iloc[2])
    assert list(m["label_raw"][:2]) == ["3", "4"]
    assert list(m["exists"]) == [True, False, True]           # missing file is reported, not dropped
    assert list(m["labelled"]) == [True, True, False]          # hidden test set stays unlabelled


def test_plant_pathology_onehot(tmp_path):
    pd.DataFrame({"image_id": ["Train_0", "Train_1", "Train_2"], "healthy": [0, 1, 1],
                  "multiple_diseases": [0, 0, 0], "rust": [0, 0, 1], "scab": [1, 0, 0]}
                 ).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"image_id": ["Test_0"]}).to_csv(tmp_path / "test.csv", index=False)
    m = M.plant_pathology_manifest(tmp_path)
    assert list(m["label"][:2]) == ["scab", "healthy"]
    assert pd.isna(m["label"].iloc[2])                          # an invalid two-hot row is not guessed
    assert m["n_labels"].iloc[2] == 2
    assert m["label_raw"].iloc[0] == "healthy=0,multiple_diseases=0,rust=0,scab=1"
    assert not m["labelled"].iloc[3]


def test_digigreen_multi_expert_and_multilabel(tmp_path):
    rows = [("00001.jpg", "Potato", "Late Blight", "", "India", "Bihar"),
            ("00001.jpg", "Potato", "Early Blight", "", "India", "Bihar"),      # experts disagree
            ("00002.jpg", "Chilli", "Thrips; Aphids", "", "India", "Bihar"),    # multi-label
            ("00003.jpg", "Maize", "Healthy", "", "India", "Odisha")]
    pd.DataFrame(rows, columns=["image_file", "crop", "diagnosis", "details", "country", "state"]
                 ).to_csv(tmp_path / "annotations.csv", index=False)
    m = M.digigreen_manifest(tmp_path)
    r = m.set_index("image_id")
    assert r.loc["00001.jpg", "n_annotations"] == 2 and not r.loc["00001.jpg", "experts_agree"]
    assert pd.isna(r.loc["00001.jpg", "label"])
    assert r.loc["00002.jpg", "n_labels"] == 2 and pd.isna(r.loc["00002.jpg", "label"])
    assert r.loc["00003.jpg", "label"] == "Healthy" and r.loc["00003.jpg", "site"] == "India/Odisha"
    assert r.loc["00001.jpg", "label_raw"] == "Late Blight || Early Blight"


def test_unified_manifest_keeps_labels_separate(tmp_path):
    a = pd.DataFrame({"dataset": ["d1", "d2"], "image_id": ["x", "y"], "path": [str(tmp_path / "d1/x"), str(tmp_path / "d2/y")],
                      "labelled": [True, True], "label": ["Healthy", "Healthy"], "label_raw": ["4", "Healthy"],
                      "crop": ["corn_(maize)", "maize"], "condition": ["Healthy", "Healthy"], "n_labels": [1, 1],
                      "group_id": [None, None], "split_group": ["d1:0", "d2:1"], "site": [None, None],
                      "decode_ok": [True, True], "width": [1, 1], "height": [1, 1], "sha256": ["s1", "s2"],
                      "phash": ["0", "0"], "dhash": ["0", "0"], "exact_dup_group": [None, None], "near_dup_group": [None, None]})
    u = build_unified(a, data_root=tmp_path)
    assert list(u["label_key"]) == ["d1::Healthy", "d2::Healthy"]   # same string, different classes
    assert list(u["label_raw"]) == ["4", "Healthy"]
    assert list(u["rel_path"]) == ["d1/x", "d2/y"]
    assert norm_crop("corn_(maize)") == norm_crop("maize") == "maize"


def test_zip_crc_detects_corruption(tmp_path):
    z = tmp_path / "c.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("a.txt", "hello world" * 100)
    assert verify_zip(z)["status"] == "PASS"
    data = bytearray(z.read_bytes())
    i = data.find(b"hello")
    data[i] ^= 0xFF
    z.write_bytes(bytes(data))
    assert verify_zip(z)["status"] == "FAIL"
    assert verify_zip(tmp_path / "missing.zip")["status"] == "NOT_RUN"
