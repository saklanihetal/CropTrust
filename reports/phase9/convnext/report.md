# Phase 9: performance on unseen farms (convnext)

- **bd_corn**: 2,943 images from 6 sites (site from: exif_capture_month, exif_gps, file_name_capture_month, none)
- **cm_corn**: 1,261 images from 9 sites (site from: file_name)

## A. Zero-shot: the deployed model and certified rule, unchanged

| Images | n | Answered | Accuracy when answered | Accuracy, model alone |
|---|---|---|---|---|
| Trained conditions | 3,092 | 1.4% (42) | 90.5% | 45.3% |
| Held-out PlantVillage condition | 129 | 0.0% (0) | -- | -- |
| Never-seen conditions (should be withheld) | 983 | 0.1% (1) | -- | -- |

## B. Leave-one-farm-out adaptation (14 folds: each farm scored only by a model adapted on the other farms)

| Images on the held-out farm | n | Zero-shot answered | Adapted answered | Zero-shot accuracy (answered) | Adapted accuracy (answered) | Adapted accuracy, model alone |
|---|---|---|---|---|---|---|
| Trained conditions | 2,968 | 1.0% | 82.8% | 87.1% | 92.6% | 89.8% |
| Held-out PlantVillage condition | 127 | 0.0% | 25.2% | -- | -- | -- |
| Never-seen conditions (should be withheld) | 983 | 0.1% | 75.2% | -- | -- | -- |

- Folds whose re-fitted rule certified (5% target, PlantVillage + field certification split): **14 / 14**, worst risk bound 1.02%
- PlantVillage check (mean over folds): test answered 99.5%, accuracy when answered 99.8%; near-OOD answered 52.4%; Cassava 0.8%; COCO 0.0%

Per-farm rows: `zero_shot_by_site.csv`, `lofo_by_site.csv`; certification per fold: `lofo_certification.csv`; PlantVillage re-check per fold: `lofo_plantvillage_check.csv`.
Never-seen conditions are never used for fitting, so their answer rate on a held-out farm is a genuine test of withholding.

47 damaged image file(s) could not be read and were left out (listed in `unreadable_images.csv`).
