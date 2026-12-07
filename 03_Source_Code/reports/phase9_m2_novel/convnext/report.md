Run with `--m2-as-novel`: Cameroon 'Helminthosporium leaf blight' treated as a condition the model was never trained on.

# Phase 9: performance on unseen farms (convnext)

- **bd_corn**: 2,943 images from 6 sites (site from: exif_capture_month, exif_gps, file_name_capture_month, none)
- **cm_corn**: 1,261 images from 9 sites (site from: file_name)

## A. Zero-shot: the deployed model and certified rule, unchanged

| Images | n | Answered | Accuracy when answered | Accuracy, model alone |
|---|---|---|---|---|
| Trained conditions | 2,980 | 1.4% (42) | 90.5% | 47.0% |
| Held-out PlantVillage condition | 129 | 0.0% (0) | -- | -- |
| Never-seen conditions (should be withheld) | 1,095 | 0.1% (1) | -- | -- |

## B. Leave-one-farm-out adaptation (14 folds: each farm scored only by a model adapted on the other farms)

| Images on the held-out farm | n | Zero-shot answered | Adapted answered | Zero-shot accuracy (answered) | Adapted accuracy (answered) | Adapted accuracy, model alone |
|---|---|---|---|---|---|---|
| Trained conditions | 2,856 | 1.1% | 81.2% | 87.1% | 98.0% | 94.9% |
| Held-out PlantVillage condition | 127 | 0.0% | 24.4% | -- | -- | -- |
| Never-seen conditions (should be withheld) | 1,095 | 0.1% | 74.8% | -- | -- | -- |

- Folds whose re-fitted rule certified (5% target, PlantVillage + field certification split): **14 / 14**, worst risk bound 0.62%
- PlantVillage check (mean over folds): test answered 99.4%, accuracy when answered 99.9%; near-OOD answered 51.4%; Cassava 0.4%; COCO 0.0%

Per-farm rows: `zero_shot_by_site.csv`, `lofo_by_site.csv`; certification per fold: `lofo_certification.csv`; PlantVillage re-check per fold: `lofo_plantvillage_check.csv`.
Never-seen conditions are never used for fitting, so their answer rate on a held-out farm is a genuine test of withholding.

47 damaged image file(s) could not be read and were left out (listed in `unreadable_images.csv`).
