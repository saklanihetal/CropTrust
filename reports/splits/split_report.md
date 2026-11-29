# Phase 2 in-distribution split report

Seed: 42
Total PlantVillage rows (all 38 classes): 54,305

## Exclusions (none silently discarded)
| Reason | Count |
|---|---|
| decode_failed | 0 |
| missing_label | 0 |
| held_out_near_ood_class | 4,600 |
| missing_split_group | 0 |

## In-distribution pool: 34 classes, 49,705 images, 17,000 split_groups

| Split | Images | Split groups |
|---|---|---|
| train | 34,825 | 11,900 |
| val | 5,021 | 1,701 |
| calib | 4,897 | 1,696 |
| test | 4,962 | 1,703 |
