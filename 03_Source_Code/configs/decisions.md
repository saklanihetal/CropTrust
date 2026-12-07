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

## 2026-12-01: Phase 5 operating rule replaced (degenerate original thresholds)

The 8 single-score thresholds in `reports/phase5/all_method_certification.csv` (one per scoring method × model) were found to be **degenerate**: `select_threshold`'s 5% target risk never binds on in-distribution data (~99.5% accurate), so the maximum-coverage search always collapses to the single least-familiar calibration score. All 8 certified configurations had 100% selection coverage — the target never actually constrained anything. In practice this meant the Phase 7 app's confidence gate (MSP) barely rejected real-world OOD input: ~64-97% of Cassava images and ~29-54% of external Plant Pathology images were still accepted and given a confident (often wrong) answer, architecture-dependent.

**Replacement rule**, certified in `src/croptrust/phase5_fixed_rule.py` (`reports/phase5/fixed_rule_certification_<arch>.json`):
1. **Familiarity gate**: k-NN distance (k = 10) to the training features, threshold = the 5th percentile of the *selection* half's familiar scores (keeps ~95% of familiar images, independent of any accuracy target — the same quantity as the FPR@95%TPR numbers already measured in Phase 3, using only familiar images, no OOD data involved in setting it).
2. **Answer only if the 95% LAC conformal prediction set has exactly one class**; q̂ is refit on the selection half only (Phase 4's own `fit_calib`-based q̂ is untouched) so certifying on the disjoint certification half isn't optimistic.

Both models certify cleanly at the original 5% target risk (ConvNeXt: 0 errors, 0.13% risk bound; ViT: 2 errors, 0.28% risk bound), with 92-95% of in-distribution images still answered. Applied unchanged to every evaluation group: ~0% false acceptance on Plant Pathology, Cassava, Digital Green and COCO (vs. 29-97% before); near-OOD answer rate ~20-29% (the honest residual weakness — this is strictly harder than far-OOD by design, not a new problem).

**Caveat, stated plainly**: this rule was chosen *after* seeing the Phase 3/4 OOD and domain-shift results (the k-NN familiarity gate's quantile and the two-step structure were picked because they worked well there). The far-OOD/near-OOD numbers above are therefore an **evaluation of a rule informed by that data**, not an independent, blind guarantee the way the in-distribution certification is (the in-distribution 5% risk bound *is* a genuine, independently-certified guarantee, since it only uses the disjoint certification half). The original 8-threshold results are kept in `reports/phase5/` for the record, not deleted.

The Phase 7 app (`src/croptrust/app/service.py`) now uses this rule instead of the single MSP threshold.


## 2026-12-01: Phase 9, farm-level evaluation (replaces the unseen-domain substitute)

"Performance on unseen farms" was previously evaluated only through an unseen-domain substitute (Plant Pathology 2020), because none of the five original datasets has farm identifiers. Phase 9 adds two public CC BY 4.0 corn field datasets that do record farm/site (Cameroon corn-pest plantations, farm id in every file name; Natore, Bangladesh seasonal corn, site from metadata/EXIF). They are used for evaluation and for a leave-one-farm-out adaptation of the head and trust layer only; the Phase 2 backbones are not retrained.

Decisions, recorded before the run:
- Label mapping: Cameroon S → Corn healthy; Cameroon M2 (Helminthosporium leaf blight) → Corn Northern Leaf Blight (Exserohilum turcicum, formerly Helminthosporium turcicum), with `--m2-as-novel` available if the curators' definition turns out to be Southern leaf blight; Bangladesh Healthy / Gray_leaf_spot → the matching trained classes; Bangladesh Common_rust is our held-out near-OOD class; pests, Bacterial leaf streak and MCMV are unmapped (never seen).
- Segmented and augmented copies are excluded (derived from originals; would leak held-out farms).
- Adaptation fold: held-out farm fully excluded; other farms' trained-class photos split 50/25/25 per class into head + k-NN bank / selection (T, threshold, q̂) / certification. k-NN threshold = min of the PlantVillage and field 5th percentiles; q̂ = max of the two domains' LAC quantiles (per-domain 95% coverage). Head re-fit: Adam, 300 full-batch steps, lr 1e-3, L2 anchor 1e-3 to the original head, equal weight on the PlantVillage and field cross-entropy. These values were fixed before seeing any field result and must not be tuned on held-out farms.
- Reported per farm and pooled: zero-shot vs adapted answer rate and accuracy on trained conditions; answer rate on untrained conditions; certification per fold; PlantVillage re-check per fold.

## 2026-12-01: Phase 9 results, and the adapted rule is not the default

Run as pre-registered above (no setting changed after seeing results; one fix to skip 47 damaged image files, which does not touch any setting). Results in `reports/phase9/` and the README.

- Deployed rule on unseen farms: withholds ~99% of farm photos (ConvNeXt answers 42 of 3,092 photos of trained conditions, 4 wrong). Safe, not useful.
- Leave-one-farm-out adaptation (ConvNeXt): 82.8% of trained-condition photos on the held-out farm answered, 92.6% correct; all 14 folds certify, also on the field split alone. But 75.2% of photos of untrained conditions on the held-out farm are answered, near-OOD on PlantVillage rises from 29% to ~52%.
- ViT adaptation: field-only certification fails in 11 of 14 folds and Cassava acceptance rises to ~50%; not used.

Decision: the app keeps the certified Phase 5 rule by default. `--adapted` (ConvNeXt only) is a known-conditions mode. Any change to recover withholding after adaptation (for example training a reject option on other farms' untrained conditions) is post-hoc relative to these results and must be reported as such.

The M2 (Helminthosporium leaf blight) -> Northern Leaf Blight mapping is now doubtful: zero-shot, ConvNeXt labels 1 of 127 farm-C3 photos as Northern Leaf Blight. A run with `--m2-as-novel` is the check; its result would be reported alongside, not instead of, this one.

## 2026-12-01: blight-label check (`--m2-as-novel`)

Run as planned in the entry above, reported alongside the main run (`reports/phase9_m2_novel/`). The main run keeps the pre-registered mapping.

With Cameroon M2 treated as never trained, ConvNeXt's adapted accuracy on held-out farms rises from 92.6% to 98.0% (Cameroon: 357 of 357 answered photos correct), answer rate 81.2%, worst risk bound 0.62%, field-only certification 14/14. Untrained conditions are still answered at 74.8%, including 79 of the 112 blight photos. ViT: 95.3% accuracy, field-only certification 13/14, Cassava acceptance still ~53%.

Interpretation: the M2 -> Northern Leaf Blight correspondence is not supported by the model's behaviour (it essentially never predicted Northern Leaf Blight for these photos), so the main run's accuracy is a lower bound affected by a doubtful label. The decision above is unchanged: the default app rule stays on Phase 5.
