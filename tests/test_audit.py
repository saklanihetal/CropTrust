"""Unit tests for the audit logic.

The images created here are tiny test fixtures that exist only inside pytest's temporary
directory to check that the code behaves correctly (e.g. a truncated JPEG is reported as
corrupt). They are never written to data/, never enter any manifest, and no reported dataset
statistic is derived from them.
"""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from croptrust.audit import duplicates as dup
from croptrust.audit.integrity import inspect_image
from croptrust.data.manifests import _pv_image_identifier, _pv_leaf_id


def _gradient(seed: int, size=(64, 48)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = (rng.random((size[1] // 8, size[0] // 8, 3)) * 255).astype("uint8")
    return Image.fromarray(arr).resize(size, Image.BILINEAR)


def test_valid_image_is_decoded(tmp_path):
    p = tmp_path / "a.jpg"
    _gradient(1).save(p, quality=95)
    r = inspect_image(str(p))
    assert r["decode_ok"] and r["width"] == 64 and r["height"] == 48 and r["format"] == "JPEG"
    assert len(r["phash"]) == 16 and len(r["sha256"]) == 64


def test_truncated_jpeg_is_flagged(tmp_path):
    p = tmp_path / "t.jpg"
    _gradient(2, (256, 256)).save(p, quality=95)
    p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])
    r = inspect_image(str(p))
    assert not r["decode_ok"] and r["error"]


def test_non_image_and_missing_files(tmp_path):
    p = tmp_path / "x.jpg"
    p.write_text("not an image")
    assert not inspect_image(str(p))["decode_ok"]
    r = inspect_image(str(tmp_path / "nope.jpg"))
    assert not r["decode_ok"] and r["error"].startswith("read")


def test_recompressed_copy_is_near_duplicate_but_not_exact(tmp_path):
    a, b, c = tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"
    img = _gradient(3, (256, 256))
    img.save(a, quality=95)
    img.resize((200, 200)).save(b, quality=60)  # resized + recompressed copy
    _gradient(99, (256, 256)).save(c, quality=95)  # unrelated
    ra, rb, rc = (inspect_image(str(x)) for x in (a, b, c))
    assert ra["sha256"] != rb["sha256"]
    h = dup.hex_to_uint64(pd.Series([ra["phash"], rb["phash"], rc["phash"]]))
    pairs = dup.near_duplicate_pairs(h, max_dist=6)
    assert [tuple(p[:2]) for p in pairs] == [(0, 1)]


def test_blocked_pair_search_matches_brute_force():
    rng = np.random.default_rng(0)
    h = rng.integers(0, 2**63, size=300, dtype=np.uint64)
    h[50] = h[10] ^ np.uint64(0b101)          # distance 2
    h[299] = h[0] ^ np.uint64(1 << 40)        # distance 1, crosses block boundary
    got = {(int(i), int(j), int(d)) for i, j, d in dup.near_duplicate_pairs(h, 3, block=64)}
    brute = {(i, j, bin(int(h[i]) ^ int(h[j])).count("1")) for i in range(300) for j in range(i + 1, 300)
             if bin(int(h[i]) ^ int(h[j])).count("1") <= 3}
    assert got == brute and (10, 50, 2) in got and (0, 299, 1) in got


def test_union_find_groups_transitively():
    labels = dup.group_pairs(5, np.array([[0, 1, 0], [1, 2, 0], [3, 4, 1]]))
    assert labels[0] == labels[1] == labels[2] and labels[3] == labels[4] and labels[0] != labels[3]


def test_exact_group_summary_counts_conflicts():
    df = pd.DataFrame({"sha256": ["a", "a", "b", "c", "c"], "labelled": True,
                       "label": ["x", "y", "x", "z", "z"], "dataset": ["d1", "d1", "d1", "d1", "d2"],
                       "group_id": [None] * 5})
    df["g"] = dup.exact_duplicate_groups(df)
    s = dup.summarise_groups(df, "g")
    assert s == {"n_groups": 2, "n_images_in_groups": 4, "redundant_copies": 2,
                 "groups_with_conflicting_labels": 1, "groups_spanning_datasets": 1,
                 "groups_spanning_leaf_ids": 0}


@pytest.mark.parametrize("fname,expected", [
    ("0a1b2c___RS_HL 7557.JPG", "RS_HL 7557"),
    ("abc___UF.Citrus_HLB_Lab 1658 copy.jpg", "UF.Citrus_HLB_Lab 1658"),
    ("image (1).JPG", "image (1)"),
])
def test_plantvillage_identifier_matches_author_loader(fname, expected):
    assert _pv_image_identifier(fname) == expected


def test_plantvillage_leaf_lookup():
    leaf_map = {"rs_hl 7557": ["Potato___healthy:::12.0"],
                "x 1": ["Apple___scab:::1.0", "Tomato___healthy:::3.0"]}
    assert _pv_leaf_id("q___RS_HL 7557.JPG", "Potato___healthy", leaf_map) == ("Potato___healthy:::12.0", True)
    assert _pv_leaf_id("q___X 1.JPG", "Tomato___healthy", leaf_map) == ("Tomato___healthy:::3.0", True)
    lid, ok = _pv_leaf_id("q___Y 2.JPG", "Tomato___healthy", leaf_map)
    assert not ok and lid.startswith("fallback_")
