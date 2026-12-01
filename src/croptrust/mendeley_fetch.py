"""Phase 9: fetch a Mendeley Data dataset's ORIGINAL photos only (needs Internet, e.g. Kaggle with
Settings -> Internet on).

Field datasets on Mendeley often ship several copies of every photo (segmented, augmented ...),
which is where most of their size comes from. Phase 9 only uses the originals, so this module
never downloads a file, folder or archive member whose name marks it as derived
(croptrust.field_data.SKIP_PART). Two routes, tried in order:

1. The Mendeley public API lists the dataset's files with direct download URLs; files are
   downloaded one by one, skipping derived ones, and any zip among them is extracted (again
   skipping derived members and nested derived zips).
2. If the API route fails, the dataset's "Download All" zip is read remotely with HTTP range
   requests (the `remotezip` package), extracting only original image members.

Usage:
    python -m croptrust.mendeley_fetch ymvghfcww7 1 data/field/cm_corn
"""
from __future__ import annotations

import io
import json
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath

from croptrust.field_data import IMG_EXT, SKIP_PART

API = "https://data.mendeley.com/public-api/datasets/{id}?version={v}"
ZIP_URLS = ("https://prod-dcd-datasets-cache-zipfiles.s3.eu-west-1.amazonaws.com/{id}-{v}.zip",
            "https://data.mendeley.com/public-api/zip/{id}/download/{v}")
DERIVED_NAME = re.compile(r"(aug|segment|mask|highlight)", re.I)


def is_derived(path: str) -> bool:
    """True if any folder in the path, or the archive/file stem itself, marks a derived copy."""
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if any(SKIP_PART.search(p) for p in parts[:-1]):
        return True
    return bool(DERIVED_NAME.search(PurePosixPath(parts[-1]).stem)) if parts else False


def _get(url: str, timeout: int = 120) -> bytes:
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "croptrust-phase9"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def extract_zip(zf: zipfile.ZipFile, dest: Path, prefix: str = "") -> int:
    """Extract original images (and nested non-derived zips, recursively). Returns #images."""
    n = 0
    for info in zf.infolist():
        name = info.filename
        if info.is_dir() or is_derived(prefix + name):
            continue
        suffix = PurePosixPath(name).suffix.lower()
        if suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(zf.read(info))) as inner:
                n += extract_zip(inner, dest, prefix + str(PurePosixPath(name).with_suffix("")) + "/")
        elif suffix in IMG_EXT or suffix in (".csv", ".xlsx", ".xls"):
            out = dest / (prefix + name)
            if ".." in out.parts:
                continue                      # never write outside dest
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(info))
            n += suffix in IMG_EXT
    return n


def _api_files(meta: dict) -> list[dict]:
    files = meta.get("files") or []
    out = []
    for f in files:
        url = (f.get("content_details") or {}).get("download_url") or f.get("download_url")
        name = f.get("filename") or f.get("name") or ""
        if url and name:
            out.append({"name": name, "url": url, "size": int((f.get("content_details") or {}).get("size")
                                                               or f.get("size") or 0)})
    return out


def fetch_via_api(dataset_id: str, version: int, dest: Path, get=_get) -> int:
    meta = json.loads(get(API.format(id=dataset_id, v=version)))
    files = _api_files(meta)
    if not files:
        raise RuntimeError("API returned no downloadable files")
    keep = [f for f in files if not is_derived(f["name"])]
    print(f"  API: {len(files)} files, downloading {len(keep)} "
          f"({sum(f['size'] for f in keep) / 1e9:.2f} GB; skipped derived: "
          f"{', '.join(f['name'] for f in files if f not in keep) or 'none'})")
    n = 0
    for f in keep:
        data = get(f["url"], timeout=3600)
        suffix = PurePosixPath(f["name"]).suffix.lower()
        if suffix == ".zip":
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                n += extract_zip(zf, dest)
        elif suffix in IMG_EXT or suffix in (".csv", ".xlsx", ".xls"):
            (dest / f["name"]).parent.mkdir(parents=True, exist_ok=True)
            (dest / f["name"]).write_bytes(data)
            n += suffix in IMG_EXT
    return n


def fetch_via_remote_zip(dataset_id: str, version: int, dest: Path) -> int:
    from remotezip import RemoteZip  # pip install remotezip

    last = None
    for tmpl in ZIP_URLS:
        url = tmpl.format(id=dataset_id, v=version)
        try:
            with RemoteZip(url) as rz:
                print(f"  remote zip: {url} ({len(rz.infolist())} members)")
                return extract_zip(rz, dest)
        except Exception as e:  # try the next URL
            last = e
    raise RuntimeError(f"remote zip failed: {last}")


def fetch(dataset_id: str, version: int, dest: Path) -> int:
    dest = Path(dest)
    have = [p for p in dest.rglob("*") if p.suffix.lower() in IMG_EXT] if dest.exists() else []
    if have:
        print(f"  {dest}: {len(have):,} images already present, not downloading again")
        return len(have)
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    for route in (fetch_via_api, fetch_via_remote_zip):
        try:
            n = route(dataset_id, version, dest)
            if n:
                print(f"  {dataset_id}: {n:,} original images -> {dest}")
                return n
            errors.append(f"{route.__name__}: no images")
        except Exception as e:  # report and try the next route
            errors.append(f"{route.__name__}: {e}")
            print(f"  {route.__name__} failed: {e}")
    raise RuntimeError(f"could not download {dataset_id} v{version}:\n  " + "\n  ".join(errors) +
                       "\nCheck Settings -> Internet is On, or attach the dataset as a Kaggle input instead.")


if __name__ == "__main__":
    ds, v, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    fetch(ds, v, out)
