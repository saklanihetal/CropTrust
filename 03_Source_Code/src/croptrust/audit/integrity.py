"""Per-image integrity check and fingerprints.

For every file we record:
* bytes, sha256 of the raw bytes            -> exact (byte-identical) duplicates
* decode status (PIL verify + full load)    -> corrupted / truncated files
* width, height, mode, format               -> resolution & colour-mode statistics
* pHash and dHash (64-bit)                  -> near-duplicates (re-encoded, resized copies)

Why both verify() and load(): PIL's verify() only checks the file structure and does not decode
pixel data, so a truncated JPEG can pass verify() and fail on load(). We do both.

Perceptual hashes (Zauner 2010; Krawetz 2011):
* pHash: grayscale 32x32 -> 2-D DCT -> keep top-left 8x8 low frequencies -> bit = coeff > median.
* dHash: grayscale 9x8 -> bit = pixel brighter than its right neighbour.
Robust to resizing/re-compression, not to crops/rotations. Cost: O(1) per image after decoding.
"""
from __future__ import annotations

import hashlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False  # truncated files must FAIL, not be silently padded
Image.MAX_IMAGE_PIXELS = None


def inspect_image(path: str) -> dict:
    rec = {"path": path, "bytes": None, "sha256": None, "decode_ok": False, "error": None,
           "width": None, "height": None, "mode": None, "format": None, "phash": None, "dhash": None}
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as e:
        rec["error"] = f"read: {e}"
        return rec
    rec["bytes"] = len(data)
    rec["sha256"] = hashlib.sha256(data).hexdigest()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # e.g. "Corrupt EXIF data" becomes visible
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()
                rec.update(width=im.width, height=im.height, mode=im.mode, format=im.format)
                rgb = im.convert("RGB")
        rec["phash"] = str(imagehash.phash(rgb))
        rec["dhash"] = str(imagehash.dhash(rgb))
        rec["decode_ok"] = True
    except Exception as e:  # noqa: BLE001 - every failure is recorded, nothing is dropped silently
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        # a warning (not an error) still lets us decode: retry without escalating warnings
        if isinstance(e, Warning):
            try:
                with Image.open(p) as im:
                    im.load()
                    rec.update(width=im.width, height=im.height, mode=im.mode, format=im.format)
                    rgb = im.convert("RGB")
                rec["phash"] = str(imagehash.phash(rgb))
                rec["dhash"] = str(imagehash.dhash(rgb))
                rec["decode_ok"] = True
                rec["error"] = f"warning: {rec['error']}"
            except Exception as e2:  # noqa: BLE001
                rec["error"] = f"{type(e2).__name__}: {e2}"[:300]
    return rec


def inspect_many(paths: list[str], workers: int = 2, chunksize: int = 64) -> pd.DataFrame:
    if workers <= 1:
        recs = [inspect_image(p) for p in paths]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            recs = list(ex.map(inspect_image, paths, chunksize=chunksize))
    return pd.DataFrame(recs)
