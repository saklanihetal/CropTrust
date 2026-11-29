"""Check that downloaded files are genuine copies of what the publisher serves.

Hugging Face (digigreen, plantvillage-hf)
    The Hub stores a content hash for every file: SHA-256 for LFS/Xet files, and a git blob id
    (SHA-1 of "blob <size>\\0" + bytes) for small files. We hash every local file and compare.
    A match proves the local file is byte-identical to the published file.

Kaggle (cassava, plant_pathology_2020)
    1. The competition archive is tested with zipfile.testzip(), which checks the CRC-32 of every
       member. This catches corrupted or truncated downloads.
    2. The official API lists each data file with its size (competition_list_files). We compare
       the names and sizes with what was downloaded.

PlantVillage (GitHub)
    git verifies every object hash during clone; we record the commit id that was checked out.

Every check returns a status: PASS, FAIL or NOT_RUN (with the reason). "Not run" is never
reported as a pass.
"""
from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

from croptrust.config import DATASETS

HF_REPOS = {"digigreen": "DigiGreen/Crop_Disease_Images", "plantvillage": "mohanty/PlantVillage"}
KAGGLE_SLUGS = {"cassava": "cassava-leaf-disease-classification",
                "plant_pathology_2020": "plant-pathology-2020-fgvc7"}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_blob_sha1(p: Path) -> str:
    data = p.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify_hf(key: str, root: Path | None = None) -> dict:
    root = Path(root or DATASETS[key].local_dir)
    if not root.is_dir():
        return {"status": "NOT_RUN", "reason": f"{root} does not exist"}
    try:
        from huggingface_hub import HfApi
        remote = [f for f in HfApi().list_repo_tree(HF_REPOS[key], repo_type="dataset",
                                                     recursive=True, expand=True) if hasattr(f, "blob_id")]
    except Exception as e:  # noqa: BLE001
        return {"status": "NOT_RUN", "reason": f"cannot list Hub files: {type(e).__name__}: {e}"[:300]}
    missing, mismatched, checked = [], [], 0
    for f in remote:
        local = root / f.path
        if not local.exists():
            missing.append(f.path)
            continue
        if f.lfs is not None:
            ok = _sha256(local) == f.lfs.sha256
        else:
            ok = _git_blob_sha1(local) == f.blob_id
        checked += 1
        if not ok:
            mismatched.append(f.path)
    status = "PASS" if not missing and not mismatched else "FAIL"
    return {"status": status, "remote_files": len(remote), "checked": checked,
            "missing_locally": len(missing), "hash_mismatch": len(mismatched),
            "examples_missing": missing[:10], "examples_mismatch": mismatched[:10]}


def verify_zip(zip_path: Path) -> dict:
    if not zip_path.exists():
        return {"status": "NOT_RUN", "reason": f"{zip_path.name} not found (archive deleted after extraction?)"}
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        n = len(zf.infolist())
    return {"status": "PASS" if bad is None else "FAIL", "members": n, "first_bad_member": bad}


def kaggle_listing(slug: str) -> tuple[list[tuple[str, int]] | None, str | None]:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        out, token = [], None
        while True:
            resp = api.competition_list_files(slug, page_token=token, page_size=200)
            out += [(f.name, int(f.total_bytes or 0)) for f in resp.files]
            token = resp.next_page_token
            if not token:
                return out, None
    except BaseException as e:  # kaggle may call sys.exit() when credentials are missing
        return None, f"{type(e).__name__}: {e}"[:300]


def verify_kaggle(key: str, root: Path | None = None) -> dict:
    root = Path(root or DATASETS[key].local_dir)
    slug = KAGGLE_SLUGS[key]
    res = {"zip_crc": verify_zip(root / f"{slug}.zip")}
    listing, err = kaggle_listing(slug)
    if listing is None:
        res["listing"] = {"status": "NOT_RUN", "reason": err}
    else:
        # Kaggle lists top-level files individually; image folders may be listed per file or not at all.
        absent, size_diff = [], []
        for name, size in listing:
            p = root / name
            if not p.exists():
                absent.append(name)
            elif size and p.is_file() and p.stat().st_size != size:
                size_diff.append(name)
        res["listing"] = {"status": "PASS" if not absent and not size_diff else "FAIL",
                          "listed_files": len(listing), "absent_locally": len(absent),
                          "size_mismatch": len(size_diff), "examples_absent": absent[:10],
                          "examples_size_mismatch": size_diff[:10]}
    statuses = [v["status"] for v in res.values()]
    if "FAIL" in statuses:
        res["status"] = "FAIL"
    elif all(x == "PASS" for x in statuses):
        res["status"] = "PASS"
    elif all(x == "NOT_RUN" for x in statuses):
        res["status"] = "NOT_RUN"
    else:
        res["status"] = "PARTIAL"
    return res


def verify_coco(root: Path | None = None) -> dict:
    """COCO publishes no checksums. We test every zip's CRC-32 and check that every image listed in
    the official annotation file exists and that no extra files are present."""
    import json

    from croptrust.config import COCO_URLS
    root = Path(root or DATASETS["coco_val2017"].local_dir)
    res = {"publisher_checksums": "none published by cocodataset.org"}
    for name in COCO_URLS:
        res[f"zip_crc:{name}"] = verify_zip(root / name)
    ann = root / "annotations" / "instances_val2017.json"
    if not ann.exists():
        res["listing"] = {"status": "NOT_RUN", "reason": "instances_val2017.json missing"}
    else:
        listed = {im["file_name"] for im in json.loads(ann.read_text())["images"]}
        on_disk = {p.name for p in (root / "val2017").glob("*.jpg")}
        res["listing"] = {"status": "PASS" if listed == on_disk else "FAIL", "images_in_annotations": len(listed),
                          "images_on_disk": len(on_disk), "listed_but_missing": len(listed - on_disk),
                          "on_disk_but_unlisted": len(on_disk - listed)}
    st = [v["status"] for v in res.values() if isinstance(v, dict)]
    res["status"] = ("FAIL" if "FAIL" in st else "PASS" if all(x == "PASS" for x in st)
                     else "NOT_RUN" if all(x == "NOT_RUN" for x in st) else "PARTIAL")
    return res


def verify_git(root: Path | None = None) -> dict:
    root = Path(root or DATASETS["plantvillage"].local_dir)
    if not (root / ".git").exists():
        return {"status": "NOT_RUN", "reason": "not a git clone"}
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        remote = subprocess.run(["git", "-C", str(root), "remote", "get-url", "origin"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "raw/color"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return {"status": "NOT_RUN", "reason": str(e)[:300]}
    return {"status": "PASS" if not dirty else "FAIL", "origin": remote, "commit": commit,
            "local_modifications_in_raw_color": len(dirty.splitlines()) if dirty else 0,
            "note": "git checks every object's SHA-1 during clone/checkout"}


def verify_all(keys: list[str]) -> dict:
    out = {}
    for k in keys:
        root = DATASETS[k].local_dir
        if not Path(root).exists() or not any(Path(root).iterdir()):
            out[k] = {"status": "NOT_RUN", "reason": "dataset folder missing or empty (download failed or not run)"}
        elif k == "coco_val2017":
            out[k] = verify_coco()
        elif k in KAGGLE_SLUGS:
            out[k] = verify_kaggle(k)
        elif k == "plantvillage" and (Path(root) / ".git").exists():
            out[k] = verify_git()
        else:
            out[k] = verify_hf(k)
        print(f"[verify] {k}: {out[k]['status']}")
    return out
