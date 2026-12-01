"""Phase 9 download helper: only original photos are fetched/extracted (no network used)."""
import io
import json
import zipfile

from croptrust.mendeley_fetch import extract_zip, fetch_via_api, is_derived


def _zip(members: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return b.getvalue()


def test_is_derived():
    assert is_derived("Dataset 5 augmented/F1-S-x.jpg") and is_derived("Segmented images/a.jpg")
    assert is_derived("Augmented.zip") and is_derived("data/Dataset 3/F1-S.jpg")
    assert not is_derived("Dataset 1/F1-S-V4-2023-1.jpg") and not is_derived("Healthy/IMG_1.jpg")
    assert not is_derived("Original images.zip")


def test_extract_skips_derived_and_opens_nested_zips(tmp_path):
    inner = _zip({"Healthy/a.jpg": b"x", "Healthy/b.jpg": b"x"})
    inner_aug = _zip({"Healthy/a_aug1.jpg": b"x"})
    outer = _zip({"Corn/Original.zip": inner, "Corn/Augmented data.zip": inner_aug,
                  "Corn/metadata.csv": b"file,site\na.jpg,X\n", "Corn/readme.txt": b"hi",
                  "../evil.jpg": b"x"})
    n = extract_zip(zipfile.ZipFile(io.BytesIO(outer)), tmp_path)
    got = sorted(str(p.relative_to(tmp_path)).replace("\\", "/") for p in tmp_path.rglob("*") if p.is_file())
    assert n == 2
    assert got == ["Corn/Original/Healthy/a.jpg", "Corn/Original/Healthy/b.jpg", "Corn/metadata.csv"]


def test_fetch_via_api_downloads_only_originals(tmp_path):
    files = {"https://x/orig": _zip({"Dataset 1/F1-S-1.jpg": b"x", "Dataset 1/F2-M1-1.jpg": b"x"}),
             "https://x/aug": b"never fetched"}
    meta = {"files": [
        {"filename": "Dataset 1.zip", "content_details": {"download_url": "https://x/orig", "size": 10}},
        {"filename": "Dataset 5 (augmented).zip", "content_details": {"download_url": "https://x/aug", "size": 9}},
    ]}
    fetched = []

    def get(url, timeout=0):
        fetched.append(url)
        return json.dumps(meta).encode() if "public-api" in url else files[url]

    assert fetch_via_api("abc", 1, tmp_path, get=get) == 2
    assert "https://x/aug" not in fetched
    assert sorted(p.name for p in tmp_path.rglob("*.jpg")) == ["F1-S-1.jpg", "F2-M1-1.jpg"]
