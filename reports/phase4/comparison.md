# Phase 4 comparison

| Metric | convnext | vit |
|---|---|---|
| Protocol | T fitted on fit_val (PlantVillage val split) | T fitted on fit_val (PlantVillage val split) |
| Temperature T | 1.1545 | 0.9788 |
| Accuracy, id_test | 0.9976 | 0.9901 |
| ECE uncalibrated, id_test | 0.0010 | 0.0027 |
| NLL uncalibrated, id_test | 0.0090 | 0.0337 |
| ECE temperature_scaled, id_test | 0.0011 | 0.0028 |
| NLL temperature_scaled, id_test | 0.0090 | 0.0335 |
| Accuracy, external_plant_pathology | 0.4621 | 0.4728 |
| ECE uncalibrated, external_plant_pathology | 0.1196 | 0.1656 |
| NLL uncalibrated, external_plant_pathology | 1.6724 | 2.1180 |
| ECE temperature_scaled, external_plant_pathology | 0.0632 | 0.1735 |
| NLL temperature_scaled, external_plant_pathology | 1.6502 | 2.1363 |
| LAC coverage (target 0.90), id_test | 0.9067 | 0.9089 |
| LAC mean set size (target 0.90), id_test | 0.9067 | 0.9099 |
| LAC coverage (target 0.90), external_plant_pathology | 0.0000 | 0.0766 |
| LAC mean set size (target 0.90), external_plant_pathology | 0.0000 | 0.0766 |
| LAC coverage (target 0.95), id_test | 0.9661 | 0.9538 |
| LAC mean set size (target 0.95), id_test | 0.9663 | 0.9563 |
| LAC coverage (target 0.95), external_plant_pathology | 0.0000 | 0.1911 |
| LAC mean set size (target 0.95), external_plant_pathology | 0.0000 | 0.2026 |
| APS coverage (target 0.90), id_test | 0.9111 | 0.9012 |
| APS mean set size (target 0.90), id_test | 9.8416 | 11.2031 |
| APS coverage (target 0.90), external_plant_pathology | 1.0000 | 1.0000 |
| APS mean set size (target 0.90), external_plant_pathology | 32.6277 | 31.0478 |
| APS coverage (target 0.95), id_test | 0.9605 | 0.9591 |
| APS mean set size (target 0.95), id_test | 11.3656 | 12.9579 |
| APS coverage (target 0.95), external_plant_pathology | 1.0000 | 1.0000 |
| APS mean set size (target 0.95), external_plant_pathology | 32.7002 | 31.3526 |
| AURC softmax, id_test | 0.0000 | 0.0003 |
| AURC softmax_T, id_test | 0.0000 | 0.0003 |
| AURC energy, id_test | 0.0000 | 0.0006 |
| AURC knn_distance, id_test | 0.0001 | 0.0009 |
| AURC mahalanobis, id_test | 0.0000 | 0.0009 |
| AURC softmax, external_plant_pathology | 0.3344 | 0.2573 |
| AURC softmax_T, external_plant_pathology | 0.3313 | 0.2577 |
| AURC energy, external_plant_pathology | 0.3221 | 0.2472 |
| AURC knn_distance, external_plant_pathology | 0.3020 | 0.2585 |
| AURC mahalanobis, external_plant_pathology | 0.3664 | 0.2744 |
