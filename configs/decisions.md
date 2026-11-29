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

## 2026-11-29: model comparison re-approved (student)

The earlier decision that ConvNeXt-Tiny is the only model is revised: **both ConvNeXt-Tiny and ViT-Small are approved as a two-model comparison** for Phase 2/3/4. A ViT-Small training and evaluation pipeline (`src/croptrust/vit.py`, `train_vit.py`, `evaluate_vit.py`) was already merged into `main` (PR #1, branch `feature/vit-small`) using the same 34-class in-distribution split as ConvNeXt-Tiny. Phase 3 (OOD detection) and Phase 4 (calibration/conformal) run against both checkpoints, reported side by side per method and per OOD set. No other architectures are added without a further dated decision here.

## 2026-11-29: Phase 4 protocol (PROPOSED, please confirm)

- **Temperature is fitted on the PlantVillage validation split (`fit_val`), conformal thresholds on `fit_calib`.** PHASE4_HANDOFF.md proposed fitting both on `fit_calib`; that reuses the same images for two fitted quantities and breaks the exchangeability split-conformal coverage relies on, and it contradicts EXPERIMENTAL_DESIGN.md section 3. The val split is added via `reports/phase4/val_manifest.csv` (one extra ~1-2 min GPU pass per model). Fallback (`--temperature-on calib_half`): split `fit_calib` by `split_group`.
- Conformal: LAC and APS (cumulative mass including the true class, as in the handoff; conservative) are the headline methods; randomised APS reported alongside. α ∈ {0.01, 0.05, 0.10, 0.20}. Coverage is claimed only on `id_test`; on `external_plant_pathology` it is measured under shift; OOD groups get set sizes only.
- Selective classification (handoff 4.3) uses softmax, temperature-scaled softmax, energy, k-NN (k = 10, as Phase 3) and Mahalanobis; reported as risk-coverage, AURC, E-AURC. Choosing operating thresholds stays in Phase 5.

## 2026-11-29: Phase 3 detector and evaluation settings

The following settings preserve the original experimental design:

- **MSP:** Maximum softmax probability, using T = 1.
- **Energy:** Energy-based OOD score, using T = 1 (Liu et al., 2020).
- **k-NN:** k = 50 on L2-normalised penultimate features.
- **Mahalanobis:** Raw penultimate features, shared covariance and pseudo-inverse (Lee et al., 2018).
- **Fitting:** k-NN and Mahalanobis are fitted using `fit_train` only.
- **Evaluation reference:** `id_test` is the in-distribution reference for AUROC and FPR@95%TPR. Validation data is used for operating-threshold selection where applicable.
- **Evaluation scope:** Near-OOD, external Plant Pathology and far-OOD datasets are evaluated separately. Unapproved label mappings and undecided samples remain excluded.

These settings are documented separately from the Phase 4 calibration protocol and Phase 5 selective-classification operating-threshold decisions.

