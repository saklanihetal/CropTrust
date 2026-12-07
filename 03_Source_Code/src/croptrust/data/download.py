"""Download the four real datasets into DATA_ROOT.

Nothing here fabricates or substitutes data. If a download fails, the error is raised and the
failure must be reported; the audit will then mark the dataset as MISSING.

Prerequisites
-------------
* Kaggle (cassava, plant_pathology_2020):
    1. Sign in on kaggle.com, open each competition, and click "I Understand and Accept" on its
       Rules tab (downloads return 403 until you do).
    2. In your own terminal run `kaggle auth login` (browser sign-in, no token file to manage).
       Alternatives: see README section "Kaggle authentication". Never paste a token into chat,
       code, notebooks or git.
* Hugging Face (digigreen, plantvillage): public datasets, no token needed.
* PlantVillage alternative: the author's own GitHub repo (same images, raw JPGs + leaf map).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

from croptrust.config import DATASETS


def _unzip_all(folder: Path) -> None:
    for z in sorted(folder.glob("*.zip")):
        print(f"  extracting {z.name} ...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(folder)


def kaggle_preflight(slug: str) -> None:
    """Fail early with a clear message. Never prints or reads the token itself."""
    from croptrust.data.verify import kaggle_listing

    files, err = kaggle_listing(slug)
    if files is None:
        hint = ""
        if err and ("403" in err or "Forbidden" in err):
            hint = (f" -> open https://www.kaggle.com/competitions/{slug}/rules while signed in and "
                    "click 'I Understand and Accept', then retry.")
        elif err and ("401" in err or "uthentic" in err or "SystemExit" in err):
            hint = " -> run `kaggle auth login` in your own terminal (see README, 'Kaggle authentication')."
        raise RuntimeError(f"Kaggle pre-check failed for {slug}: {err}{hint}")
    print(f"  Kaggle access OK: {len(files)} files listed for {slug}")


def download_kaggle_competition(slug: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    kaggle_preflight(slug)
    # kaggle CLI >= 2.0: competition is positional (the old -c flag was removed).
    # We do not pass --unzip, so the archive is kept for the CRC check in verify.py.
    cmd = ["kaggle", "competitions", "download", slug, "-p", str(dest)]
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)
    _unzip_all(dest)


def download_hf_dataset(repo_id: str, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    print(f"snapshot_download({repo_id!r}) -> {dest}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest))


def download_plantvillage_github(dest: Path) -> None:
    """Sparse clone of the original repository: raw/color images + leaf_grouping metadata."""
    if (dest / ".git").exists():
        print(f"{dest} already cloned")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/spMohanty/PlantVillage-Dataset"
    for cmd in (
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)],
        ["git", "-C", str(dest), "sparse-checkout", "set", "raw/color", "leaf_grouping"],
    ):
        print("$", " ".join(cmd))
        subprocess.run(cmd, check=True)


def _fetch(url: str, dest: Path) -> None:
    """Stream a file to disk via a .part file (a partial download never looks complete)."""
    import urllib.request

    if dest.exists():
        print(f"  {dest.name} already downloaded")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  GET {url}")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            done += len(chunk)
            if total and done % (100 << 20) < (1 << 20):
                print(f"    {done / 1e6:,.0f} / {total / 1e6:,.0f} MB")
    if total and part.stat().st_size != total:
        raise IOError(f"{dest.name}: got {part.stat().st_size} bytes, server announced {total}")
    part.rename(dest)


def download_coco_val2017(dest: Path) -> None:
    """Official COCO 2017 val images + thing and stuff annotations (cocodataset.org)."""
    from croptrust.config import COCO_URLS

    dest.mkdir(parents=True, exist_ok=True)
    for name, url in COCO_URLS.items():
        _fetch(url, dest / name)
    with zipfile.ZipFile(dest / "val2017.zip") as zf:
        if not (dest / "val2017").is_dir():
            print("  extracting val2017.zip ...")
            zf.extractall(dest)
    with zipfile.ZipFile(dest / "annotations_trainval2017.zip") as zf:
        zf.extract("annotations/instances_val2017.json", dest)
    with zipfile.ZipFile(dest / "stuff_annotations_trainval2017.zip") as zf:
        member = next(n for n in zf.namelist() if n.endswith("stuff_val2017.json"))
        zf.extract(member, dest)
        target = dest / "annotations" / "stuff_val2017.json"
        if (dest / member) != target:
            target.parent.mkdir(exist_ok=True)
            (dest / member).replace(target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--plantvillage-source", choices=["github", "huggingface"], default="github",
                    help="github gives raw JPG files + leaf map (recommended for the audit)")
    args = ap.parse_args(argv)

    failures = {}
    for key in args.datasets:
        info = DATASETS[key]
        print(f"\n=== {info.name} ===")
        try:
            if key == "cassava":
                download_kaggle_competition("cassava-leaf-disease-classification", info.local_dir)
            elif key == "plant_pathology_2020":
                download_kaggle_competition("plant-pathology-2020-fgvc7", info.local_dir)
            elif key == "digigreen":
                download_hf_dataset("DigiGreen/Crop_Disease_Images", info.local_dir)
            elif key == "coco_val2017":
                download_coco_val2017(info.local_dir)
            elif key == "plantvillage":
                if args.plantvillage_source == "github":
                    download_plantvillage_github(info.local_dir)
                else:
                    download_hf_dataset("mohanty/PlantVillage", info.local_dir)
        except Exception as exc:  # report, never substitute
            failures[key] = f"{type(exc).__name__}: {exc}"
            print(f"  FAILED: {failures[key]}", file=sys.stderr)

    if failures:
        print("\nDownloads that FAILED (no substitute data was created):", file=sys.stderr)
        for k, v in failures.items():
            print(f"  - {k}: {v}", file=sys.stderr)
        return 1
    print("\nAll requested downloads finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
