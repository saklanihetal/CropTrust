# Phase 9: performance on unseen farms (vit)

- **bd_corn**: 2,943 images from 6 sites (site from: exif_capture_month, exif_gps, file_name_capture_month, none)
- **cm_corn**: 1,261 images from 9 sites (site from: file_name)

## A. Zero-shot: the deployed model and certified rule, unchanged

| Images | n | Answered | Accuracy when answered | Accuracy, model alone |
|---|---|---|---|---|
| Trained conditions | 3,092 | 5.6% (173) | 53.8% | 19.3% |
| Held-out PlantVillage condition | 129 | 0.0% (0) | -- | -- |
| Never-seen conditions (should be withheld) | 983 | 0.2% (2) | -- | -- |

## B. Leave-one-farm-out adaptation (14 folds: each farm scored only by a model adapted on the other farms)

| Images on the held-out farm | n | Zero-shot answered | Adapted answered | Zero-shot accuracy (answered) | Adapted accuracy (answered) | Adapted accuracy, model alone |
|---|---|---|---|---|---|---|
| Trained conditions | 2,968 | 4.6% | 83.7% | 42.0% | 88.7% | 84.9% |
| Held-out PlantVillage condition | 127 | 0.0% | 5.5% | -- | -- | -- |
| Never-seen conditions (should be withheld) | 983 | 0.2% | 72.3% | -- | -- | -- |

- Folds whose re-fitted rule certified (5% target, PlantVillage + field certification split): **14 / 14**, worst risk bound 1.78%
- PlantVillage check (mean over folds): test answered 99.2%, accuracy when answered 99.6%; near-OOD answered 47.6%; Cassava 50.1%; COCO 0.0%

Per-farm rows: `zero_shot_by_site.csv`, `lofo_by_site.csv`; certification per fold: `lofo_certification.csv`; PlantVillage re-check per fold: `lofo_plantvillage_check.csv`.
Never-seen conditions are never used for fitting, so their answer rate on a held-out farm is a genuine test of withholding.

47 damaged image file(s) could not be read and were left out (listed in `unreadable_images.csv`).
