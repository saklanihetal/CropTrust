# Revised experimental design (after Phase 1)

Status: **proposal for approval before Phase 2.** Every count marked *measured* comes from `reports/audit/`. Numbers marked *documented* come from publishers and are re-checked once the files are downloaded.

## 1. What the project now claims, and what it does not

| | Supported by the data | Claimed? |
|---|---|---|
| **Unseen-domain detection**: flag images from a different dataset or capture setting than training (lab → field / orchard / farmer phone) | Yes: five sources with different capture conditions | **Yes** |
| **Unseen-crop / unseen-disease detection** | Yes: crops absent from PlantVillage; PlantVillage classes held out of training | **Yes** |
| **Non-plant input rejection** | Yes: COCO 2017 val after the plant filter | **Yes** |
| **Unseen-farm detection, leave-one-farm-out, per-farm coverage gap** | No: no dataset releases farm or farmer IDs (measured for PlantVillage; documented for the others) | **No** |

The title change ("Unseen-Farm" → "Unseen-Domain") waits for the professor's approval. Until then, every report states that farm-level generalisation is untested.

## 2. Datasets and roles

| Dataset | Role | Used for training? |
|---|---|---|
| PlantVillage (54,305 images, 38 classes, *measured*) | In-distribution: train / validation / calibration / test, plus held-out classes for unseen disease | **Yes (only this one)** |
| Plant Pathology 2020 | External evaluation on the **approved** pairs `scab ↔ Apple___Apple_scab` and `rust ↔ Apple___Cedar_apple_rust`. `multiple_diseases` = outside the label space. `healthy` = excluded until a decision is made | No |
| Digital Green | External evaluation on label-compatible pairs once you approve the candidate list. Crops absent from PlantVillage = unfamiliar-crop OOD. Per-state breakdown | No |
| Cassava | Unfamiliar-crop OOD and dataset shift. **No compatible labels** (cassava is not a PlantVillage crop) | No |
| COCO 2017 val | Non-plant OOD, using only images that pass the plant filter | No |

Labels are never merged. Each dataset keeps its own labels and identity (`label_key = <dataset>::<label>`). Cross-dataset pairs only *translate* a prediction at evaluation time.

## 3. Splits (PlantVillage, leakage-safe)

- **Split unit.** The split unit is `split_group`: published leaf groups merged with byte-identical and near-identical (pHash and dHash ≤ 4) copies. After the merge, 0 duplicate pairs cross groups (*measured*).
- **Unseen-disease hold-out.** A small set of PlantVillage disease classes is removed from training and used only as near-OOD. Each held-out disease's crop stays in training, so the test is "known crop, new disease". The exact classes are listed for your approval at the start of Phase 2.
- **Remaining classes.** Grouped and stratified split: **train 70% / validation 10% / calibration 10% / test 10%**.
  - *validation*: early stopping and temperature scaling (Guo et al. 2017).
  - *calibration*: conformal calibration and selective-threshold tuning. It is kept separate from validation, so the threshold choice does not reuse data that fitted the temperature.
  - *test*: touched once, for the final numbers.

## 4. Evaluation sets

| Set | Contents | Answers |
|---|---|---|
| ID test | PlantVillage test split | Accuracy, macro-F1, per-class recall, confusion matrix, calibration (ECE, NLL, Brier), conformal coverage and set size |
| Near-OOD | Held-out PlantVillage diseases | Can the detectors flag a new disease under the same capture conditions? |
| External (label-compatible) | Plant Pathology scab and rust; approved Digital Green pairs | Accuracy drop, calibration and **empirical** conformal coverage under domain shift |
| Far-OOD, plant | Cassava; Digital Green crops absent from PlantVillage; Plant Pathology `multiple_diseases` | AUROC, FPR@95%TPR per detector |
| Far-OOD, non-plant | COCO images passing the plant filter | AUROC, FPR@95%TPR per detector |

Images whose correct status is undecided are left out of OOD metrics. Examples: Plant Pathology `healthy`, and Digital Green pairs not yet approved. Counting a semantically in-distribution image as "OOD" would distort AUROC.

## 5. Methods (each implemented and evaluated separately)

| Method | Score | Fitted on |
|---|---|---|
| A. Softmax confidence (Hendrycks & Gimpel 2017) | max softmax probability | none |
| B. Energy (Liu et al. 2020) | −T·logsumexp(logits/T) | none (T = 1) |
| C1. k-NN feature distance (Sun et al. 2022) | distance to k-th nearest normalised training feature | train features |
| C2. Mahalanobis (Lee et al. 2018) | min over classes of the Mahalanobis distance, shared covariance | train features |
| D. Temperature scaling (Guo et al. 2017) | calibrated softmax | validation split |
| E. Split conformal, APS/LAC (Vovk et al. 2005; Angelopoulos & Bates 2021) | prediction sets at 1−α | calibration split |
| F. Selective classification (Geifman & El-Yaniv 2017) | accept / flag / refer thresholds; risk–coverage, AURC | calibration split |

## 6. Known limitations (to state in the report and viva)

1. **No farm-level claim.** Generalisation is measured across datasets, not across farms.
2. **Domain and novelty are confounded.** Every external dataset differs from PlantVillage in background, camera and lighting, *and* in crops or diseases. A detector can score well just by recognising "not a PlantVillage lab photo". The near-OOD hold-out (same capture conditions, new disease) is included to expose this.
3. **External slices are small.** Plant Pathology contributes only two approved diseases. Digital Green has about 1,000 images over many crops and diagnoses (*documented*), so per-class results there will be noisy. Confidence intervals will be reported.
4. **Conformal guarantees need exchangeability.** Coverage is guaranteed on PlantVillage-like data only. Under shift, coverage is *measured*, and it is expected to fall.
5. **Residual leakage risk.** 13,194 PlantVillage images have no leaf-map entry (*measured*). Different photos of the same leaf among them can't be linked unless they are near-identical.
6. **The COCO plant filter depends on human annotations.** Small plants can be missed. The visual inspection sample estimates the residual rate. It is not zero by assumption.
7. **Label noise and ambiguity.** Digital Green images can carry several diagnoses, and experts sometimes disagree (*documented*). Such images are excluded from single-label external evaluation.
8. **Licences.**
   - PlantVillage is CC-BY-SA-3.0 (share-alike applies to redistributed derived data).
   - COCO images carry individual Flickr licences, some NonCommercial. The app and the report show only images whose licence permits it, with attribution.
   - Kaggle data follows the competition rules.
9. **Compute.** Fine-tuning ConvNeXt or ViT needs a GPU. The CPU-only build environment can't train in reasonable time.
