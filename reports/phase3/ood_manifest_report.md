# Phase 3 OOD evaluation manifest report

| OOD group | Images |
|---|---|
| fit_train | 34,825 |
| far_ood_cassava | 21,397 |
| fit_val | 5,021 |
| id_test | 4,962 |
| fit_calib | 4,897 |
| near_ood | 4,600 |
| far_ood_coco | 2,469 |
| external_plant_pathology | 1,214 |
| far_ood_digigreen | 677 |

## Exclusions (status undecided, left out of OOD metrics)
- Plant Pathology 'healthy' and 'multiple_diseases' excluded (unapproved / out-of-space mapping).
- Digital Green images whose crop overlaps PlantVillage excluded (no approved label pairs yet; status undecided, not guessed at).
