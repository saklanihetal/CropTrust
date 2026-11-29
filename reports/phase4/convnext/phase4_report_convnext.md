# Phase 4 report (convnext)

Every number below is computed from the cached Phase 3 logits/features in this run.

- Protocol: T fitted on fit_val (PlantVillage val split); q_hat fitted on fit_calib.
- **Temperature T = 1.1545** (> 1: the raw model was over-confident).
- Accuracy (unchanged by T): id_test 0.9976, external_plant_pathology 0.4621
- Rows: fit_calib 4,897, id_test 4,962, external_plant_pathology 1,214, near_ood 4,600, far_ood_cassava 21,397, far_ood_digigreen 677, far_ood_coco 2,469, fit_val 5,021

## 4.1 Calibration

fit_val / T-half numbers are in-sample for T. ECE uses 15 equal-width bins (Guo et al. 2017).

| Group | Probabilities | n | Accuracy | Mean conf. | ECE | ECE (equal-mass) | NLL | Brier |
|---|---|---|---|---|---|---|---|---|
| fit_val | uncalibrated | 5,021 | 0.9956 | 0.9980 | 0.0033 | 0.0026 | 0.0169 | 0.0078 |
| fit_val | temperature_scaled | 5,021 | 0.9956 | 0.9968 | 0.0021 | 0.0021 | 0.0162 | 0.0076 |
| fit_calib | uncalibrated | 4,897 | 0.9955 | 0.9967 | 0.0022 | 0.0014 | 0.0174 | 0.0062 |
| fit_calib | temperature_scaled | 4,897 | 0.9955 | 0.9953 | 0.0025 | 0.0008 | 0.0172 | 0.0062 |
| id_test | uncalibrated | 4,962 | 0.9976 | 0.9983 | 0.0010 | 0.0010 | 0.0090 | 0.0040 |
| id_test | temperature_scaled | 4,962 | 0.9976 | 0.9974 | 0.0011 | 0.0005 | 0.0090 | 0.0040 |
| external_plant_pathology | uncalibrated | 1,214 | 0.4621 | 0.5817 | 0.1196 | 0.1196 | 1.6724 | 0.6863 |
| external_plant_pathology | temperature_scaled | 1,214 | 0.4621 | 0.5239 | 0.0632 | 0.0659 | 1.6502 | 0.6714 |

## 4.2 Split conformal prediction

Coverage is guaranteed (>= target, marginally) on id_test only. On the external set it is measured under domain shift. `aps` = cumulative mass including the true class (conservative); `aps_rand` = randomised APS.

| Method | Target | Group | n | Coverage | Min class cov. | Mean size | Singleton | Empty |
|---|---|---|---|---|---|---|---|---|
| lac | 0.99 | id_test | 4,962 | 0.9948 | 0.8776 | 1.00 | 0.996 | 0.004 |
| lac | 0.99 | external_plant_pathology | 1,214 | 0.1186 | 0.0064 | 0.13 | 0.133 | 0.867 |
| lac | 0.95 | id_test | 4,962 | 0.9661 | 0.7245 | 0.97 | 0.966 | 0.034 |
| lac | 0.95 | external_plant_pathology | 1,214 | 0.0000 | 0.0000 | 0.00 | 0.000 | 1.000 |
| lac | 0.90 | id_test | 4,962 | 0.9067 | 0.5000 | 0.91 | 0.907 | 0.093 |
| lac | 0.90 | external_plant_pathology | 1,214 | 0.0000 | 0.0000 | 0.00 | 0.000 | 1.000 |
| lac | 0.80 | id_test | 4,962 | 0.8025 | 0.0625 | 0.80 | 0.802 | 0.198 |
| lac | 0.80 | external_plant_pathology | 1,214 | 0.0000 | 0.0000 | 0.00 | 0.000 | 1.000 |
| aps | 0.99 | id_test | 4,962 | 0.9925 | 0.9554 | 13.48 | 0.012 | 0.007 |
| aps | 0.99 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 32.78 | 0.000 | 0.000 |
| aps | 0.95 | id_test | 4,962 | 0.9605 | 0.8216 | 11.37 | 0.035 | 0.040 |
| aps | 0.95 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 32.70 | 0.000 | 0.000 |
| aps | 0.90 | id_test | 4,962 | 0.9111 | 0.6673 | 9.84 | 0.048 | 0.089 |
| aps | 0.90 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 32.63 | 0.000 | 0.000 |
| aps | 0.80 | id_test | 4,962 | 0.8210 | 0.4851 | 7.77 | 0.065 | 0.179 |
| aps | 0.80 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 32.51 | 0.000 | 0.000 |
| aps_rand | 0.99 | id_test | 4,962 | 0.9913 | 0.9592 | 1.03 | 0.972 | 0.008 |
| aps_rand | 0.99 | external_plant_pathology | 1,214 | 0.9951 | 0.9904 | 21.60 | 0.002 | 0.000 |
| aps_rand | 0.95 | id_test | 4,962 | 0.9488 | 0.8980 | 0.96 | 0.944 | 0.050 |
| aps_rand | 0.95 | external_plant_pathology | 1,214 | 0.9761 | 0.9598 | 9.95 | 0.051 | 0.000 |
| aps_rand | 0.90 | id_test | 4,962 | 0.8970 | 0.8265 | 0.90 | 0.896 | 0.101 |
| aps_rand | 0.90 | external_plant_pathology | 1,214 | 0.9275 | 0.8987 | 6.16 | 0.105 | 0.004 |
| aps_rand | 0.80 | id_test | 4,962 | 0.8027 | 0.6970 | 0.81 | 0.803 | 0.195 |
| aps_rand | 0.80 | external_plant_pathology | 1,214 | 0.8303 | 0.7733 | 3.72 | 0.213 | 0.012 |

### Set sizes on OOD groups (no label in the model's label space)

A singleton set on an OOD image is a confident wrong answer; large sets signal unfamiliarity.

| Method | Target | Group | n | Mean size | Singleton | Size >= 3 |
|---|---|---|---|---|---|---|
| lac | 0.99 | near_ood | 4,600 | 0.65 | 0.645 | 0.000 |
| lac | 0.99 | far_ood_cassava | 21,397 | 0.04 | 0.044 | 0.000 |
| lac | 0.99 | far_ood_digigreen | 677 | 0.07 | 0.068 | 0.000 |
| lac | 0.99 | far_ood_coco | 2,469 | 0.00 | 0.001 | 0.000 |
| lac | 0.95 | near_ood | 4,600 | 0.32 | 0.324 | 0.000 |
| lac | 0.95 | far_ood_cassava | 21,397 | 0.00 | 0.000 | 0.000 |
| lac | 0.95 | far_ood_digigreen | 677 | 0.00 | 0.001 | 0.000 |
| lac | 0.95 | far_ood_coco | 2,469 | 0.00 | 0.000 | 0.000 |
| lac | 0.90 | near_ood | 4,600 | 0.23 | 0.229 | 0.000 |
| lac | 0.90 | far_ood_cassava | 21,397 | 0.00 | 0.000 | 0.000 |
| lac | 0.90 | far_ood_digigreen | 677 | 0.00 | 0.000 | 0.000 |
| lac | 0.90 | far_ood_coco | 2,469 | 0.00 | 0.000 | 0.000 |
| lac | 0.80 | near_ood | 4,600 | 0.13 | 0.129 | 0.000 |
| lac | 0.80 | far_ood_cassava | 21,397 | 0.00 | 0.000 | 0.000 |
| lac | 0.80 | far_ood_digigreen | 677 | 0.00 | 0.000 | 0.000 |
| lac | 0.80 | far_ood_coco | 2,469 | 0.00 | 0.000 | 0.000 |
| aps | 0.99 | near_ood | 4,600 | 27.93 | 0.000 | 1.000 |
| aps | 0.99 | far_ood_cassava | 21,397 | 32.99 | 0.000 | 1.000 |
| aps | 0.99 | far_ood_digigreen | 677 | 32.96 | 0.000 | 1.000 |
| aps | 0.99 | far_ood_coco | 2,469 | 33.00 | 0.000 | 1.000 |
| aps | 0.95 | near_ood | 4,600 | 27.11 | 0.000 | 1.000 |
| aps | 0.95 | far_ood_cassava | 21,397 | 32.98 | 0.000 | 1.000 |
| aps | 0.95 | far_ood_digigreen | 677 | 32.94 | 0.000 | 1.000 |
| aps | 0.95 | far_ood_coco | 2,469 | 33.00 | 0.000 | 1.000 |
| aps | 0.90 | near_ood | 4,600 | 26.43 | 0.000 | 1.000 |
| aps | 0.90 | far_ood_cassava | 21,397 | 32.97 | 0.000 | 1.000 |
| aps | 0.90 | far_ood_digigreen | 677 | 32.92 | 0.000 | 1.000 |
| aps | 0.90 | far_ood_coco | 2,469 | 33.00 | 0.000 | 1.000 |
| aps | 0.80 | near_ood | 4,600 | 25.34 | 0.000 | 1.000 |
| aps | 0.80 | far_ood_cassava | 21,397 | 32.93 | 0.000 | 1.000 |
| aps | 0.80 | far_ood_digigreen | 677 | 32.87 | 0.000 | 1.000 |
| aps | 0.80 | far_ood_coco | 2,469 | 33.00 | 0.000 | 1.000 |
| aps_rand | 0.99 | near_ood | 4,600 | 6.25 | 0.391 | 0.504 |
| aps_rand | 0.99 | far_ood_cassava | 21,397 | 26.86 | 0.000 | 1.000 |
| aps_rand | 0.99 | far_ood_digigreen | 677 | 27.36 | 0.003 | 0.996 |
| aps_rand | 0.99 | far_ood_coco | 2,469 | 31.67 | 0.000 | 1.000 |
| aps_rand | 0.95 | near_ood | 4,600 | 2.29 | 0.555 | 0.275 |
| aps_rand | 0.95 | far_ood_cassava | 21,397 | 17.30 | 0.004 | 0.993 |
| aps_rand | 0.95 | far_ood_digigreen | 677 | 17.79 | 0.025 | 0.965 |
| aps_rand | 0.95 | far_ood_coco | 2,469 | 26.07 | 0.000 | 1.000 |
| aps_rand | 0.90 | near_ood | 4,600 | 1.64 | 0.611 | 0.167 |
| aps_rand | 0.90 | far_ood_cassava | 21,397 | 11.64 | 0.024 | 0.961 |
| aps_rand | 0.90 | far_ood_digigreen | 677 | 12.41 | 0.052 | 0.920 |
| aps_rand | 0.90 | far_ood_coco | 2,469 | 21.59 | 0.000 | 0.999 |
| aps_rand | 0.80 | near_ood | 4,600 | 1.23 | 0.652 | 0.072 |
| aps_rand | 0.80 | far_ood_cassava | 21,397 | 6.59 | 0.084 | 0.861 |
| aps_rand | 0.80 | far_ood_digigreen | 677 | 7.41 | 0.124 | 0.809 |
| aps_rand | 0.80 | far_ood_coco | 2,469 | 15.97 | 0.002 | 0.996 |

## 4.3 Selective classification

AURC: lower is better. E-AURC removes the part due to the error rate itself.

| Group | Score | n | Accuracy | AURC | E-AURC | Acc @80% | Acc @90% | Acc @95% | Cov @1% risk | Cov @0.5% risk |
|---|---|---|---|---|---|---|---|---|---|---|
| id_test | softmax | 4,962 | 0.9976 | 0.00003 | 0.00003 | 1.0000 | 1.0000 | 0.9998 | 1.000 | 1.000 |
| id_test | softmax_T | 4,962 | 0.9976 | 0.00003 | 0.00003 | 1.0000 | 1.0000 | 0.9998 | 1.000 | 1.000 |
| id_test | energy | 4,962 | 0.9976 | 0.00005 | 0.00004 | 1.0000 | 0.9998 | 0.9998 | 1.000 | 1.000 |
| id_test | knn_distance | 4,962 | 0.9976 | 0.00006 | 0.00005 | 1.0000 | 1.0000 | 0.9998 | 1.000 | 1.000 |
| id_test | mahalanobis | 4,962 | 0.9976 | 0.00005 | 0.00005 | 1.0000 | 1.0000 | 0.9996 | 1.000 | 1.000 |
| external_plant_pathology | softmax | 1,214 | 0.4621 | 0.33444 | 0.15305 | 0.5381 | 0.4977 | 0.4809 | 0.022 | 0.022 |
| external_plant_pathology | softmax_T | 1,214 | 0.4621 | 0.33130 | 0.14992 | 0.5391 | 0.4986 | 0.4809 | 0.021 | 0.021 |
| external_plant_pathology | energy | 1,214 | 0.4621 | 0.32211 | 0.14072 | 0.5350 | 0.5023 | 0.4835 | 0.022 | 0.022 |
| external_plant_pathology | knn_distance | 1,214 | 0.4621 | 0.30201 | 0.12063 | 0.5504 | 0.5050 | 0.4835 | 0.037 | 0.037 |
| external_plant_pathology | mahalanobis | 1,214 | 0.4621 | 0.36642 | 0.18504 | 0.5298 | 0.5005 | 0.4809 | 0.015 | 0.015 |

![reliability](fig_reliability.png)

![risk-coverage](fig_risk_coverage.png)

Limitations: id_test accuracy is near ceiling, so it has few errors and its ECE/AURC estimates rest on a small number of mistakes; the external set is the more informative test. Conformal coverage is marginal, not per class, and assumes exchangeability (design section 6).
