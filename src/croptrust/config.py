"""Dataset registry: where each dataset lives on disk and what its publishers document.

The *documented* facts below come from the publishers' own pages/papers (see `sources`).
They are NOT audit results. The audit (croptrust.audit) measures the files actually on disk
and the report shows both side by side, so any disagreement is visible.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CROPTRUST_DATA", Path(__file__).resolve().parents[2] / "data"))


@dataclass(frozen=True)
class DatasetInfo:
    key: str
    name: str
    url: str
    local_dir: Path
    licence: str
    citation: str
    documented: dict = field(default_factory=dict)
    sources: tuple[str, ...] = ()


DATASETS: dict[str, DatasetInfo] = {
    "cassava": DatasetInfo(
        key="cassava",
        name="Cassava Leaf Disease Classification (Kaggle, 2020-21)",
        url="https://www.kaggle.com/competitions/cassava-leaf-disease-classification",
        local_dir=DATA_ROOT / "cassava",
        licence=("Kaggle competition data: governed by the competition rules, which every user "
                 "must accept on Kaggle before downloading. Read the Rules tab and record the data "
                 "licence in this report; it is NOT assumed here."),
        citation=("Makerere University AI Lab (2020). Cassava Leaf Disease Classification, Kaggle. "
                  "Predecessor: Mwebaze et al. (2019) iCassava 2019 Fine-Grained Visual "
                  "Categorization Challenge, arXiv:1908.02900."),
        documented={
            "collection": "Crowdsourced from farmers in Uganda (iCassava paper: ~200 farmers/farms), "
                          "annotated by NaCRRI experts with the Makerere AI Lab.",
            "classes": 5,
            "labelled_images": "~21,397 train images (public train set; test labels are hidden)",
            "farm_ids": "Paper says images come from ~200 farms, but the competition release is "
                        "expected to carry only image_id and label. The audit checks the actual columns.",
        },
        sources=("https://arxiv.org/abs/1908.02900",),
    ),
    "digigreen": DatasetInfo(
        key="digigreen",
        name="Digital Green Crop Disease Expert Annotations (Hugging Face)",
        url="https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images",
        local_dir=DATA_ROOT / "digigreen",
        licence="CC-BY-4.0 (attribution to Digital Green required)",
        citation="Digital Green (2026). Crop Disease Expert Annotations. Hugging Face dataset "
                 "DigiGreen/Crop_Disease_Images, CC-BY-4.0.",
        documented={
            "collection": "Farmer photos sent to Farmer.Chat; reviewed by agronomists (Dec 2024 - Mar 2025).",
            "rows": "1,026 annotation rows for 989 images (37 images reviewed by >1 expert)",
            "columns": ["image_file", "crop", "diagnosis", "details", "country", "state"],
            "crops": 74,
            "diagnosis_strings": 145,
            "farm_ids": "No farm/farmer/village/district IDs, no GPS, no EXIF. Only country and state.",
        },
        sources=("https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images",),
    ),
    "plantvillage": DatasetInfo(
        key="plantvillage",
        name="PlantVillage (Mohanty et al., 2016)",
        url="https://huggingface.co/datasets/mohanty/PlantVillage",
        local_dir=DATA_ROOT / "plantvillage",
        licence=("CC-BY-SA-3.0 as declared on the Hugging Face card. The author's GitHub repository "
                 "(github.com/spMohanty/PlantVillage-Dataset) has no LICENSE file of its own."),
        citation=("Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for "
                  "image-based plant disease detection. Frontiers in Plant Science, 7, 1419. "
                  "doi:10.3389/fpls.2016.01419"),
        documented={
            "collection": "Leaves photographed under controlled conditions (uniform background).",
            "images": "54,306 (color config); 14 crops, 26 diseases, 38 classes",
            "leaf_grouping": "leaf-map.json groups multiple photos of the same physical leaf",
            "farm_ids": "None.",
        },
        sources=("https://huggingface.co/datasets/mohanty/PlantVillage",
                 "https://github.com/spMohanty/PlantVillage-Dataset"),
    ),
    "plant_pathology_2020": DatasetInfo(
        key="plant_pathology_2020",
        name="Plant Pathology 2020 - FGVC7 (Kaggle)",
        url="https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7",
        local_dir=DATA_ROOT / "plant_pathology_2020",
        licence=("Kaggle competition data: governed by the competition rules (accept on Kaggle). "
                 "Record the licence from the Rules tab; it is NOT assumed here."),
        citation=("Thapa, R., Zhang, K., Snavely, N., Belongie, S., & Khan, A. (2020). The Plant "
                  "Pathology Challenge 2020 data set to classify foliar disease of apples. "
                  "Applications in Plant Sciences, 8(9), e11390. doi:10.1002/aps3.11390"),
        documented={
            "collection": "Apple leaves photographed in one research orchard (Cornell AgriTech, Geneva NY), 2019.",
            "images": "3,651 images captured (Thapa et al. 2020); the Kaggle train/test split is measured after download",
            "classes": "healthy, multiple_diseases, rust, scab (one-hot columns)",
            "farm_ids": "Single site: farm-level generalisation cannot be studied with this dataset.",
        },
        sources=("https://doi.org/10.1002/aps3.11390", "https://arxiv.org/abs/2004.11958"),
    ),
    "coco_val2017": DatasetInfo(
        key="coco_val2017",
        name="Microsoft COCO 2017 validation (non-plant OOD set)",
        url="https://cocodataset.org/#download",
        local_dir=DATA_ROOT / "coco_val2017",
        licence=("Annotations: CC BY 4.0 (COCO Consortium). Images: not owned by COCO; use must follow the "
                 "Flickr Terms of Use. Each image carries its own licence id in the annotation file, which "
                 "the manifest keeps (license_id, license_name, license_url, flickr_url)."),
        citation=("Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV, arXiv:1405.0312. "
                  "Caesar, H., Uijlings, J., & Ferrari, V. (2018). COCO-Stuff: Thing and Stuff Classes in "
                  "Context. CVPR, arXiv:1612.03716."),
        documented={
            "images": "5,000 validation images (val2017.zip, ~1 GB)",
            "annotations": "instances_val2017.json (80 thing classes); stuff_val2017.json (91 stuff classes "
                           "+ 'other'), from annotations_trainval2017.zip and stuff_annotations_trainval2017.zip",
            "role": "Non-plant OOD evaluation ONLY (student decision 2026-11-25); never used for training.",
            "farm_ids": "Not applicable.",
        },
        sources=("https://cocodataset.org/#download", "https://arxiv.org/abs/1405.0312",
                 "https://github.com/nightrome/cocostuff"),
    ),
}

# Student decision 2026-11-25 (configs/decisions.md)
PRIMARY_TRAINING_DATASET = "plantvillage"
OOD_ONLY_DATASETS = ("coco_val2017",)

COCO_URLS = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "stuff_annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/stuff_annotations_trainval2017.zip",
}
# Plant-content exclusion for COCO (names are matched against the categories inside the files).
COCO_PLANT_THING_NAMES = ("potted plant", "broccoli", "carrot", "banana", "apple", "orange")
COCO_PLANT_STUFF_NAMES = ("tree", "grass", "bush", "leaves", "flower", "branch", "moss", "straw",
                          "plant-other", "fruit", "vegetable", "salad")
