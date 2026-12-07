"""Phase 9: index field (farm) photo datasets for the unseen-farm evaluation.

Each image gets a farm/site id, its published label, and a role relative to the 34 classes the
models were trained on:

    trained  -> the label is one of the 34 trained PlantVillage classes (pv_label is set)
    heldout  -> one of the 4 PlantVillage classes held out as near-OOD (never trained)
    novel    -> a condition absent from PlantVillage entirely

Only "trained" images can be scored for accuracy; "heldout" and "novel" images should be
withheld, so for them only the answer rate is reported.

Presets (the label mapping is recorded in the output, nothing is guessed silently):

  cm_corn   Corn leaf pests, Cameroon (Mendeley ymvghfcww7, CC BY 4.0). File names follow
            field_code - condition - growth_stage - date - sequence, so the farm id comes
            straight from the file name. S = healthy, M2 = Helminthosporium leaf blight,
            M1/M3 = insect pests (novel). M2 is mapped to PlantVillage Northern Leaf Blight
            (Exserohilum turcicum, formerly Helminthosporium turcicum); pass
            m2_as_novel=True to treat it as unmapped instead.
  bd_corn   Seasonal Corn Leaf Disease, Natore, Bangladesh (Mendeley vy629dngm8, CC BY 4.0).
            Class from the folder name. Site from a metadata table if one names a site/field
            column, else from photo GPS (EXIF, rounded to ~1 km), else from capture month
            (EXIF, or an IMG_YYYYMMDD_hhmmss file name), else one group ("bd:all", never held
            out). The source used is recorded per image. A capture month is a collection
            session, a weaker proxy for a farm than a field code or GPS.

Segmented / augmented copies (folder names containing aug, segment, mask, highlight, or
"Dataset 2".."Dataset 8" / "Directory 2".."Directory 8"; the Cameroon archive ships the
originals as "Directory 1") are skipped by default: they are derived from the originals and
would leak the held-out farm into training.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SKIP_PART = re.compile(r"(aug|segment|mask|highlight|^(dataset|directory)[ _-]?[2-8]$)", re.I)

PV_CORN = {
    "healthy": "Corn_(maize)___healthy",
    "gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "northern_leaf_blight": "Corn_(maize)___Northern_Leaf_Blight",
    "common_rust": "Corn_(maize)___Common_rust_",  # held out as near-OOD in this project
}
HELDOUT = {"Apple___Black_rot", "Corn_(maize)___Common_rust_", "Grape___Esca_(Black_Measles)",
           "Tomato___Target_Spot"}

COLUMNS = ["path", "dataset", "label_raw", "role", "pv_label", "site", "site_source"]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _images(root: Path, keep_derived: bool) -> list[Path]:
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if not keep_derived and any(SKIP_PART.search(part) for part in rel_parts):
            continue
        out.append(p)
    return out


def _role(pv_label: str) -> str:
    if not pv_label:
        return "novel"
    return "heldout" if pv_label in HELDOUT else "trained"


# ---------------------------------------------------------------- Cameroon (field code in name)
CM_CONDITIONS = {"s": "healthy", "m1": "pest_spodoptera_frugiperda",
                 "m2": "helminthosporium_leaf_blight", "m3": "pest_zonocerus_variegatus"}


CM_COMPACT = re.compile(r"^(C\d+)(M[123]|S)(S\d+)[-_]", re.I)


def parse_cm_name(name: str) -> tuple[str | None, str | None]:
    """'C1M1S5-5_03_24-203.jpg' -> ('C1', 'm1') (field C1, condition M1, growth stage S5, date,
    sequence); 'C6SS9-18_04_21-1123.png' -> ('C6', 's'). Also accepts the separated form
    'F3-M2-V8-2023.05.12-017.jpg' -> ('F3', 'm2'). (None, None) if no condition is found."""
    m = CM_COMPACT.match(Path(name).name)
    if m:
        return m.group(1).upper(), m.group(2).lower()
    toks = [t for t in re.split(r"[\s_\-–—]+", Path(name).stem) if t]
    for i, t in enumerate(toks):
        if t.lower() in CM_CONDITIONS:
            field = toks[0] if i > 0 else None
            return field, t.lower()
    return None, None


def index_cm_corn(root: Path, keep_derived: bool = False, m2_as_novel: bool = False) -> pd.DataFrame:
    rows, unparsed = [], 0
    for p in _images(root, keep_derived):
        field, cond = parse_cm_name(p.name)
        if cond is None:  # fall back to a folder named like the condition
            for part in reversed(p.relative_to(root).parts[:-1]):
                if part.lower() in CM_CONDITIONS:
                    cond = part.lower()
                    break
        if cond is None:
            unparsed += 1
            continue
        pv = {"s": PV_CORN["healthy"], "m2": "" if m2_as_novel else PV_CORN["northern_leaf_blight"]}.get(cond, "")
        rows.append({"path": str(p), "dataset": "cm_corn", "label_raw": CM_CONDITIONS[cond],
                     "role": _role(pv), "pv_label": pv,
                     "site": f"cm:{field}" if field else "cm:unknown",
                     "site_source": "file_name" if field else "none"})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.attrs["unparsed"] = unparsed
    return df


# ---------------------------------------------------------------- Bangladesh (folder classes)
BD_CLASSES = {
    "healthy": PV_CORN["healthy"],
    "grayleafspot": PV_CORN["gray_leaf_spot"],
    "commonrust": PV_CORN["common_rust"],
    "bacterialleafstreak": "",
    "maizechloroticmottlevirus": "",
    "mcmv": "",
}
SITE_COL = re.compile(r"(site|field|farm|village|location|place|area|plot)", re.I)


def _bd_class(rel_parts: tuple[str, ...]) -> str | None:
    for part in reversed(rel_parts):
        n = _norm(part)
        for key in BD_CLASSES:
            if n == key or n.startswith(key):
                return key
    return None


def _metadata_sites(root: Path, names: set[str]) -> dict[str, str]:
    """file name -> site, from the first table under root with a file-name column and a site
    column (or latitude/longitude columns, rounded to ~1 km)."""
    for t in sorted(list(root.rglob("*.csv")) + list(root.rglob("*.xlsx")) + list(root.rglob("*.xls"))):
        try:
            df = pd.read_csv(t) if t.suffix == ".csv" else pd.read_excel(t)
        except Exception:  # unreadable or unsupported table: try the next one
            continue
        fcol = next((c for c in df.columns
                     if df[c].astype(str).map(lambda v: Path(v).name in names).mean() > 0.5), None)
        if fcol is None:
            continue
        key = df[fcol].astype(str).map(lambda v: Path(v).name)
        scol = next((c for c in df.columns if c != fcol and SITE_COL.search(str(c))
                     and 1 < df[c].nunique() < len(df)), None)
        if scol is not None:
            return dict(zip(key, "bd:" + df[scol].astype(str).str.strip()))
        lat = next((c for c in df.columns if re.search(r"^lat", str(c), re.I)), None)
        lon = next((c for c in df.columns if re.search(r"^(lon|lng)", str(c), re.I)), None)
        if lat and lon:
            s = "bd:" + df[lat].astype(float).round(2).astype(str) + "," + df[lon].astype(float).round(2).astype(str)
            return dict(zip(key, s))
    return {}


def _exif_site(path: Path) -> tuple[str | None, str | None]:
    """(site, source) from EXIF GPS rounded to 0.01 deg (~1 km), else capture month."""
    try:
        from PIL import Image

        ex = Image.open(path).getexif()
        gps = ex.get_ifd(0x8825)
        if gps and 2 in gps and 4 in gps:
            def deg(v):
                d, m, s = (float(x) for x in v)
                return d + m / 60 + s / 3600
            lat, lon = deg(gps[2]), deg(gps[4])
            if gps.get(1) == "S":
                lat = -lat
            if gps.get(3) == "W":
                lon = -lon
            return f"bd:gps{lat:.2f},{lon:.2f}", "exif_gps"
        dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        if dt:
            return f"bd:{str(dt)[:7].replace(':', '-')}", "exif_capture_month"
    except Exception:  # no or broken EXIF
        pass
    return None, None


def index_bd_corn(root: Path, keep_derived: bool = False) -> pd.DataFrame:
    imgs = _images(root, keep_derived)
    meta = _metadata_sites(Path(root), {p.name for p in imgs})
    rows, unparsed = [], 0
    for p in imgs:
        key = _bd_class(p.relative_to(root).parts[:-1])
        if key is None:
            unparsed += 1
            continue
        pv = BD_CLASSES[key]
        if p.name in meta:
            site, src = meta[p.name], "metadata"
        else:
            site, src = _exif_site(p)
            if site is None:
                m = re.search(r"(20\d{2})(\d{2})\d{2}[_-]?\d{6}", p.name)
                if m:
                    site, src = f"bd:{m.group(1)}-{m.group(2)}", "file_name_capture_month"
        rows.append({"path": str(p), "dataset": "bd_corn", "label_raw": key, "role": _role(pv),
                     "pv_label": pv, "site": site or "bd:all", "site_source": src or "none"})
    df = pd.DataFrame(rows, columns=COLUMNS)
    df.attrs["unparsed"] = unparsed
    return df


PRESETS = {"cm_corn": index_cm_corn, "bd_corn": index_bd_corn}


def build_field_manifest(specs: dict[str, Path], keep_derived: bool = False,
                         m2_as_novel: bool = False) -> pd.DataFrame:
    parts = []
    for preset, root in specs.items():
        if preset not in PRESETS:
            raise ValueError(f"unknown field dataset preset {preset!r}; choose from {sorted(PRESETS)}")
        kw = {"m2_as_novel": m2_as_novel} if preset == "cm_corn" else {}
        df = PRESETS[preset](Path(root), keep_derived=keep_derived, **kw)
        if df.empty:
            raise ValueError(f"{preset}: no images recognised under {root} "
                             f"({df.attrs.get('unparsed', 0)} images had no recognisable class)")
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def inventory(df: pd.DataFrame) -> str:
    lines = []
    for ds, d in df.groupby("dataset"):
        lines.append(f"{ds}: {len(d):,} images, {d['site'].nunique()} sites "
                     f"(site source: {', '.join(sorted(d['site_source'].unique()))})")
        t = d.groupby(["label_raw", "role"]).size().reset_index(name="n")
        for _, r in t.iterrows():
            lines.append(f"    {r['label_raw']:<32} {r['role']:<8} {r['n']:>6,}")
        s = d.groupby("site").size().sort_values(ascending=False)
        lines.append("    sites: " + ", ".join(f"{k} ({v})" for k, v in s.head(12).items())
                     + (" ..." if len(s) > 12 else ""))
    return "\n".join(lines)
