# Recorded design decisions

The code reads these decisions from `configs/label_correspondence.csv` and `src/croptrust/config.py`. Change them only with a new dated entry here.

## 2026-11-25: decisions after reviewing the Phase 1 audit (student)

1. **Primary training dataset: PlantVillage.** It has 38 classes and 54,305 audited images. Original labels are kept, and splits use leakage-safe `split_group`s (leaf groups merged with exact and near duplicates).
2. **Apple label correspondence: approved with conditions.**
   - PlantVillage `Apple___Apple_scab` ↔ Plant Pathology 2020 `scab`
   - PlantVillage `Apple___Cedar_apple_rust` ↔ Plant Pathology 2020 `rust`
   - These are used **only** for cross-dataset external evaluation. The datasets are never merged and are never trained on together. Original labels and dataset identities are kept.
   - `Apple___healthy` ↔ `healthy` was **not** part of this approval and stays unapplied until a decision is made.
3. **Fifth dataset: Microsoft COCO 2017 validation.** Official source: cocodataset.org. It is used for non-plant OOD evaluation only, never for crop-condition classification.
   - Images are selected with the official annotations.
   - The `potted plant` category is excluded.
   - A sample is inspected by eye for plant content.
   - COCO image IDs, annotations and per-image licences are kept.
4. **Unseen-domain reframing: approved for the methodology.** Changing the submitted project title still needs the professor's approval.
   - The project uses cross-dataset domain generalisation and does not claim leave-one-farm-out evaluation.
   - Reports keep **unseen-domain detection** (supported by the data) separate from **unseen-farm detection** (not supported: no farm identifiers exist).

Additional requirements recorded the same day:
- PlantVillage stays the primary training set.
- Cassava and Digital Green are used for external evaluation wherever labels are compatible. Incompatible disease categories are never forced into common labels.
- Original labels and provenance are always kept, and splits stay leakage-safe.
- Only actually measured results are reported.
- Phase 2 does not start until every obtainable dataset has been downloaded, audited and documented.

## Implementation notes (Claude)

- **COCO plant filter.** The decision only names `potted plant` explicitly. To meet "genuine non-plant images" the filter also removes:
  - images whose official COCO annotations contain plant produce: `broccoli`, `carrot`, `banana`, `apple`, `orange`;
  - images whose official COCO-Stuff annotations contain vegetation or plant-food stuff classes: tree, grass, bush, leaves, flower, branch, moss, straw, plant-other, fruit, vegetable, salad.

  The exact category list is read from the annotation files and written into the audit report. A random sample of the remaining images is then inspected by eye.
- **Digital Green.** Label-compatible pairs with PlantVillage are only *proposed* automatically, by exact crop plus disease-name agreement (`configs/digigreen_correspondence_candidates.csv`). They need your approval before use, just like the apple mapping.
- **Cassava.** Cassava is not a PlantVillage crop, so no Cassava label is compatible. Cassava is used for unfamiliar-crop OOD and dataset-shift evaluation only.

## 2026-11-28: Phase 2 near-OOD class hold-out approved (student)

The following four PlantVillage disease classes are held out from supervised training and reserved for near-OOD evaluation:

- `Apple___Black_rot` (621 audited images)
- `Corn_(maize)___Common_rust_` (1,192 audited images)
- `Grape___Esca_(Black_Measles)` (1,383 audited images)
- `Tomato___Target_Spot` (1,404 audited images)

The remaining 34 PlantVillage classes form the in-distribution pool (49,705 audited images, 17,000 unique `split_group`s, verified against `reports/audit/audited_manifest.csv`). All splits must respect `split_group` to prevent known duplicate or near-duplicate leakage. The held-out classes must not be used for model training or model selection.

## 2026-11-29: Phase 3/4 implementation choices (Claude, PROPOSED: please confirm or change)

These were fixed in code before any real OOD result was computed, so no OOD data influences them:

- **Detectors:** MSP (T = 1), energy (T = 1, Liu et al. 2020), kNN with k = 50 on L2-normalised penultimate features (Sun et al. 2022), Mahalanobis on raw penultimate features with shared covariance and pseudo-inverse (Lee et al. 2018, without input pre-processing or feature ensembles). kNN and Mahalanobis are fitted on `pv_train` only.
- **ID reference** for AUROC / FPR@95%TPR is `pv_test`; the operating threshold for flag rates comes from `pv_val`.
- **Temperature** fitted on `pv_val` (design section 3). **Conformal** q̂ fitted on `pv_calib` with temperature-scaled probabilities; methods LAC and randomised APS; α ∈ {0.01, 0.05, 0.10, 0.20}.
- **Evaluation sets** exactly as design section 4, with the undecided items excluded and counted: Plant Pathology `healthy`, and Digital Green images of crops shared with PlantVillage (candidate pairs not yet approved). Digital Green far-OOD crops are the `unseen_crops_vs_primary` list measured in `reports/audit/audit_summary.json`.
- **Both Phase 2 models** (ConvNeXt-Tiny and ViT-Small) can be evaluated with the same code (`--arch convnext|vit`). `model.py` states ConvNeXt-Tiny is the only project model; decide whether ViT-Small is reported as a comparison or dropped.
