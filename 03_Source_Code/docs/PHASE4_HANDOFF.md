# CropTrust: progress summary and Phase 4 plan

Status as of 2026-11-29. Everything below marked **measured** comes from real runs (Kaggle, Tesla T4 GPU) and files already in this repository. Nothing here is projected or assumed.

## 1. Where the project stands

| Phase | Content | Status |
|---|---|---|
| 1 | Dataset discovery, download, verification, audit, unified manifest | Done |
| 2 | ConvNeXt-Tiny / ViT-Small baselines | Done |
| 3 | Softmax, energy, k-NN, Mahalanobis OOD detection | Done |
| 4 | Temperature scaling, split conformal prediction | **Starting now** |
| 5 | Selective classification, threshold optimisation | Not started |
| 6 | Comparative experiments | Not started |
| 7 | Streamlit app and dashboard | Not started |
| 8 | Documentation, tests, viva prep | Not started |

Phase 3 work lives on branch `ood-detection` (not yet merged into `main`; verified as a clean fast-forward merge with all 20 tests passing). Phase 2 is on `main`.

## 2. Phase 2 recap: two trained models, same data

Both ConvNeXt-Tiny and ViT-Small are approved for a side-by-side comparison (`configs/decisions.md`, 2026-11-29 entry), trained on the identical leakage-safe PlantVillage split (`reports/splits/plantvillage_indist_splits.csv`, SHA-256 `684b09c9...`, confirmed to match the hash recorded inside **both** models' checkpoints).

- **Split**: 70/10/10/10 (train/val/calib/test) over the 34 in-distribution PlantVillage classes, built by `split_group` (leaf/near-duplicate groups never cross a split).
- **Held out from training entirely** (near-OOD evaluation set): `Apple___Black_rot`, `Corn_(maize)___Common_rust_`, `Grape___Esca_(Black_Measles)`, `Tomato___Target_Spot`.
- **ConvNeXt-Tiny**: best val_acc 0.9956 at epoch 6, early-stopped at epoch 9 (measured, `reports/phase2/training_log.json`).
- **ViT-Small**: test_accuracy 0.9944, macro_f1 0.9909 on the shared test split (measured, teammate's `evaluate_vit.py` output on `main`).

## 3. Phase 3 recap: OOD detection results

Built on branch `ood-detection`:

```
src/croptrust/ood_manifest.py       one row per image, tagged with an ood_group
src/croptrust/extract_features.py   one GPU pass per checkpoint -> cached logits.npy / features.npy
src/croptrust/ood_scores.py         softmax confidence, energy, k-NN distance, Mahalanobis distance
src/croptrust/evaluate_ood.py       AUROC + FPR@95%TPR per method, per OOD group, per model
```

**OOD groups** (75,041 images total): `id_test` (4,962), `near_ood` (4,600), `external_plant_pathology` (1,214), `far_ood_cassava` (21,397), `far_ood_digigreen` (677), `far_ood_coco` (2,469), plus `fit_train`/`fit_calib` (34,825 / 4,897) used only to fit k-NN and Mahalanobis.

**Results** (full tables in `reports/phase3/ood_eval_{convnext,vit}_report.md`):

| OOD group | Hardness | Best AUROC (ConvNeXt) | Best AUROC (ViT-Small) |
|---|---|---|---|
| far_ood_coco | trivial | 1.0000 | 1.0000 |
| far_ood_cassava | easy | 1.0000 | 0.9999 |
| far_ood_digigreen | easy | 1.0000 | 1.0000 |
| external_plant_pathology | easy | 0.9998 | 0.9982 |
| **near_ood** | **hard** | **0.9384** (energy) | **0.9665** (Mahalanobis) |

The informative comparison is `near_ood` (unseen diseases on crops the model already knows) — the only group where the two models and four methods meaningfully differ. ViT-Small's Mahalanobis score is the strongest single result: AUROC 0.9665, FPR@95%TPR 18.1% (vs. ConvNeXt's best, energy, at AUROC 0.9384, FPR@95%TPR 29.6%). Feature-based methods (k-NN, Mahalanobis) beat logit-based methods (softmax, energy) on every hard case for both models.

## 4. What Phase 4 adds, and why

Phase 1-3 answer "can the model recognise what it doesn't know?" Phase 4 answers "when the model does answer, can you trust its confidence number, and can you guarantee a coverage rate?" This is the core trustworthiness contribution of the project, beyond raw accuracy.

Everything below reuses the cached `logits.npy` / `rows.csv` per model — no GPU needed for the calibration/conformal/selective math itself, pure numpy/scipy. Three things have to be fixed/extended first, in order:

**(a) The Phase 3 feature caches are not in git.** `reports/phase3/features/{convnext,vit}/*.npy` were never committed (they're large, generated artifacts). Whoever runs Phase 4 needs to either redownload them from the Kaggle notebook's Output, or re-run `extract_features.py` for both models.

**(b) Temperature scaling and conformal calibration must NOT share a fitting set.** The original plan in this document wrongly had both fit on `fit_calib`. Fitting `T` on the same images used to calibrate conformal thresholds breaks the coverage guarantee, and contradicts `EXPERIMENTAL_DESIGN.md` section 3, which specifies *val* for temperature scaling and *calib* for conformal, kept separate for exactly this reason. Fixed now: `ood_manifest.py` has a new `fit_val` group (PlantVillage's val split, 5,021 images), alongside the existing `fit_train` (34,825, Phase 3 k-NN/Mahalanobis) and `fit_calib` (4,897, conformal). **This requires one more short GPU extraction pass per model** (a few minutes on a T4) to get `fit_val` rows into the feature cache, since the current cached `.npy` files predate this manifest change.

**(c) External Plant Pathology labels now translate to PlantVillage's label space.** `external_plant_pathology` rows carry a new `translated_label` column (`scab → Apple___Apple_scab`, `rust → Apple___Cedar_apple_rust`, via the approved rows of `configs/label_correspondence.csv`). Without this, you can't score accuracy, ECE, or conformal coverage against the model's own 34-class head on this group — this is also probably the single most interesting Phase 4 result, since it directly tests calibration under real domain shift (PlantVillage itself is ~99.5% accurate; a drop here would be the point).

### 4.1 Temperature scaling (`src/croptrust/calibration.py`)
Fit one scalar `T` per model by minimizing NLL on `fit_val` logits. Report **ECE**, **NLL**, **Brier score** on `id_test`, before vs. after scaling, for both models. This checks whether a model's softmax probabilities mean what they claim to mean (a 90%-confident prediction should be right ~90% of the time).

### 4.2 Split conformal prediction (`src/croptrust/conformal.py`)
Two variants, both calibrated on `fit_calib` (using the already-`T`-scaled probabilities from 4.1):
- **LAC**: nonconformity score = `1 - softmax_prob[true_class]`.
- **APS**: nonconformity score = cumulative softmax mass up to and including the true class.

Build prediction *sets* (not single labels) on `id_test` at a target coverage (e.g. 90%). Report empirical coverage (should land near the target, unlike plain softmax thresholds) and average set size. Optionally also show qualitatively that sets blow up in size on OOD groups.

### 4.3 Selective classification (`src/croptrust/selective.py`)
Rank `id_test` predictions by a confidence score (reusing `softmax_confidence`/`energy` from Phase 3's `ood_scores.py`). Build the risk-coverage curve (error rate among the most-confident X% of predictions, swept over X) and compute **AURC** (area under that curve) for both models.

### 4.4 External domain-shift evaluation
Using the `translated_label` column, compute accuracy/ECE/calibrated-conformal-coverage on `external_plant_pathology` and compare directly against `id_test` numbers — this is the "does trust survive real domain shift" result the earlier drafts of this plan were missing entirely.

### 4.5 Tie-together script (`src/croptrust/evaluate_calibration.py`)
Runs all four analyses per model, writes one report per model plus a side-by-side ConvNeXt-vs-ViT-Small comparison table — same format as the Phase 3 evaluation reports.

## 5. Where to find things

```
configs/decisions.md                 every approved decision, dated, with rationale
reports/phase2/                      training logs, pretrained-weight verification
reports/phase3/                      OOD manifest, per-model feature caches, evaluation reports
reports/phase3/ood_eval_*_report.md  the AUROC / FPR@95%TPR tables referenced above
docs/EXPERIMENTAL_DESIGN.md          full methodology, scope, and what is/isn't claimed
```

Checkpoints (`best.pt` for each model, 100-260MB) are not in git — they're private Kaggle Datasets (`croptrust-convnext-checkpoint`, `croptrust-vit-checkpoint1`), since this repo never holds raw/large binary data.
