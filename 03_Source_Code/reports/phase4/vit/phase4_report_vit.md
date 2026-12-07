# Phase 4 report (vit)

Every number below is computed from the cached Phase 3 logits/features in this run.

- Protocol: T fitted on fit_val (PlantVillage val split); q_hat fitted on fit_calib.
- **Temperature T = 0.9788** (< 1: the raw model was under-confident).
- Accuracy (unchanged by T): id_test 0.9901, external_plant_pathology 0.4728
- Rows: fit_calib 4,897, id_test 4,962, external_plant_pathology 1,214, near_ood 4,600, far_ood_cassava 21,397, far_ood_digigreen 677, far_ood_coco 2,469, fit_val 5,021

## 4.1 Calibration

fit_val / T-half numbers are in-sample for T. ECE uses 15 equal-width bins (Guo et al. 2017).

| Group | Probabilities | n | Accuracy | Mean conf. | ECE | ECE (equal-mass) | NLL | Brier |
|---|---|---|---|---|---|---|---|---|
| fit_val | uncalibrated | 5,021 | 0.9865 | 0.9883 | 0.0030 | 0.0030 | 0.0400 | 0.0197 |
| fit_val | temperature_scaled | 5,021 | 0.9865 | 0.9888 | 0.0030 | 0.0032 | 0.0400 | 0.0197 |
| fit_calib | uncalibrated | 4,897 | 0.9851 | 0.9874 | 0.0039 | 0.0035 | 0.0515 | 0.0232 |
| fit_calib | temperature_scaled | 4,897 | 0.9851 | 0.9880 | 0.0041 | 0.0037 | 0.0516 | 0.0232 |
| id_test | uncalibrated | 4,962 | 0.9901 | 0.9893 | 0.0027 | 0.0026 | 0.0337 | 0.0158 |
| id_test | temperature_scaled | 4,962 | 0.9901 | 0.9899 | 0.0028 | 0.0023 | 0.0335 | 0.0157 |
| external_plant_pathology | uncalibrated | 1,214 | 0.4728 | 0.6384 | 0.1656 | 0.1662 | 2.1180 | 0.6892 |
| external_plant_pathology | temperature_scaled | 1,214 | 0.4728 | 0.6463 | 0.1735 | 0.1740 | 2.1363 | 0.6932 |

## 4.2 Split conformal prediction

Coverage is guaranteed (>= target, marginally) on id_test only. On the external set it is measured under domain shift. `aps` = cumulative mass including the true class (conservative); `aps_rand` = randomised APS.

| Method | Target | Group | n | Coverage | Min class cov. | Mean size | Singleton | Empty |
|---|---|---|---|---|---|---|---|---|
| lac | 0.99 | id_test | 4,962 | 0.9952 | 0.8265 | 1.01 | 0.987 | 0.000 |
| lac | 0.99 | external_plant_pathology | 1,214 | 0.5107 | 0.1527 | 1.20 | 0.746 | 0.034 |
| lac | 0.95 | id_test | 4,962 | 0.9538 | 0.4694 | 0.96 | 0.956 | 0.044 |
| lac | 0.95 | external_plant_pathology | 1,214 | 0.1911 | 0.0000 | 0.20 | 0.203 | 0.797 |
| lac | 0.90 | id_test | 4,962 | 0.9089 | 0.2653 | 0.91 | 0.910 | 0.090 |
| lac | 0.90 | external_plant_pathology | 1,214 | 0.0766 | 0.0000 | 0.08 | 0.077 | 0.923 |
| lac | 0.80 | id_test | 4,962 | 0.7985 | 0.0000 | 0.80 | 0.798 | 0.202 |
| lac | 0.80 | external_plant_pathology | 1,214 | 0.0091 | 0.0000 | 0.01 | 0.009 | 0.991 |
| aps | 0.99 | id_test | 4,962 | 0.9911 | 0.9173 | 15.24 | 0.016 | 0.009 |
| aps | 0.99 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 31.68 | 0.000 | 0.000 |
| aps | 0.95 | id_test | 4,962 | 0.9591 | 0.6942 | 12.96 | 0.044 | 0.041 |
| aps | 0.95 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 31.35 | 0.000 | 0.000 |
| aps | 0.90 | id_test | 4,962 | 0.9012 | 0.4423 | 11.20 | 0.055 | 0.099 |
| aps | 0.90 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 31.05 | 0.000 | 0.000 |
| aps | 0.80 | id_test | 4,962 | 0.8150 | 0.2308 | 9.21 | 0.077 | 0.185 |
| aps | 0.80 | external_plant_pathology | 1,214 | 1.0000 | 1.0000 | 30.57 | 0.000 | 0.000 |
| aps_rand | 0.99 | id_test | 4,962 | 0.9911 | 0.9286 | 1.21 | 0.920 | 0.007 |
| aps_rand | 0.99 | external_plant_pathology | 1,214 | 0.9580 | 0.9212 | 15.40 | 0.095 | 0.001 |
| aps_rand | 0.95 | id_test | 4,962 | 0.9508 | 0.8367 | 1.01 | 0.926 | 0.045 |
| aps_rand | 0.95 | external_plant_pathology | 1,214 | 0.8278 | 0.6849 | 7.83 | 0.236 | 0.008 |
| aps_rand | 0.90 | id_test | 4,962 | 0.9008 | 0.7755 | 0.93 | 0.888 | 0.095 |
| aps_rand | 0.90 | external_plant_pathology | 1,214 | 0.7381 | 0.5386 | 5.18 | 0.302 | 0.020 |
| aps_rand | 0.80 | id_test | 4,962 | 0.8085 | 0.6531 | 0.83 | 0.807 | 0.184 |
| aps_rand | 0.80 | external_plant_pathology | 1,214 | 0.6021 | 0.3762 | 3.14 | 0.381 | 0.056 |

### Set sizes on OOD groups (no label in the model's label space)

A singleton set on an OOD image is a confident wrong answer; large sets signal unfamiliarity.

| Method | Target | Group | n | Mean size | Singleton | Size >= 3 |
|---|---|---|---|---|---|---|
| lac | 0.99 | near_ood | 4,600 | 1.29 | 0.723 | 0.014 |
| lac | 0.99 | far_ood_cassava | 21,397 | 1.21 | 0.786 | 0.005 |
| lac | 0.99 | far_ood_digigreen | 677 | 1.12 | 0.690 | 0.004 |
| lac | 0.99 | far_ood_coco | 2,469 | 0.74 | 0.578 | 0.002 |
| lac | 0.95 | near_ood | 4,600 | 0.30 | 0.302 | 0.000 |
| lac | 0.95 | far_ood_cassava | 21,397 | 0.13 | 0.128 | 0.000 |
| lac | 0.95 | far_ood_digigreen | 677 | 0.03 | 0.028 | 0.000 |
| lac | 0.95 | far_ood_coco | 2,469 | 0.00 | 0.000 | 0.000 |
| lac | 0.90 | near_ood | 4,600 | 0.17 | 0.167 | 0.000 |
| lac | 0.90 | far_ood_cassava | 21,397 | 0.01 | 0.013 | 0.000 |
| lac | 0.90 | far_ood_digigreen | 677 | 0.01 | 0.006 | 0.000 |
| lac | 0.90 | far_ood_coco | 2,469 | 0.00 | 0.000 | 0.000 |
| lac | 0.80 | near_ood | 4,600 | 0.06 | 0.062 | 0.000 |
| lac | 0.80 | far_ood_cassava | 21,397 | 0.00 | 0.000 | 0.000 |
| lac | 0.80 | far_ood_digigreen | 677 | 0.00 | 0.000 | 0.000 |
| lac | 0.80 | far_ood_coco | 2,469 | 0.00 | 0.000 | 0.000 |
| aps | 0.99 | near_ood | 4,600 | 30.48 | 0.000 | 1.000 |
| aps | 0.99 | far_ood_cassava | 21,397 | 32.38 | 0.000 | 1.000 |
| aps | 0.99 | far_ood_digigreen | 677 | 32.90 | 0.000 | 1.000 |
| aps | 0.99 | far_ood_coco | 2,469 | 33.00 | 0.000 | 1.000 |
| aps | 0.95 | near_ood | 4,600 | 29.88 | 0.000 | 1.000 |
| aps | 0.95 | far_ood_cassava | 21,397 | 32.19 | 0.000 | 1.000 |
| aps | 0.95 | far_ood_digigreen | 677 | 32.86 | 0.000 | 1.000 |
| aps | 0.95 | far_ood_coco | 2,469 | 33.00 | 0.000 | 1.000 |
| aps | 0.90 | near_ood | 4,600 | 29.34 | 0.000 | 0.999 |
| aps | 0.90 | far_ood_cassava | 21,397 | 32.01 | 0.000 | 1.000 |
| aps | 0.90 | far_ood_digigreen | 677 | 32.81 | 0.000 | 1.000 |
| aps | 0.90 | far_ood_coco | 2,469 | 32.99 | 0.000 | 1.000 |
| aps | 0.80 | near_ood | 4,600 | 28.58 | 0.001 | 0.998 |
| aps | 0.80 | far_ood_cassava | 21,397 | 31.73 | 0.000 | 1.000 |
| aps | 0.80 | far_ood_digigreen | 677 | 32.72 | 0.000 | 1.000 |
| aps | 0.80 | far_ood_coco | 2,469 | 32.99 | 0.000 | 1.000 |
| aps_rand | 0.99 | near_ood | 4,600 | 9.12 | 0.203 | 0.683 |
| aps_rand | 0.99 | far_ood_cassava | 21,397 | 17.07 | 0.017 | 0.971 |
| aps_rand | 0.99 | far_ood_digigreen | 677 | 23.55 | 0.007 | 0.991 |
| aps_rand | 0.99 | far_ood_coco | 2,469 | 28.25 | 0.000 | 1.000 |
| aps_rand | 0.95 | near_ood | 4,600 | 3.39 | 0.384 | 0.395 |
| aps_rand | 0.95 | far_ood_cassava | 21,397 | 7.02 | 0.181 | 0.737 |
| aps_rand | 0.95 | far_ood_digigreen | 677 | 13.87 | 0.044 | 0.934 |
| aps_rand | 0.95 | far_ood_coco | 2,469 | 20.35 | 0.000 | 1.000 |
| aps_rand | 0.90 | near_ood | 4,600 | 2.24 | 0.490 | 0.262 |
| aps_rand | 0.90 | far_ood_cassava | 21,397 | 4.11 | 0.308 | 0.544 |
| aps_rand | 0.90 | far_ood_digigreen | 677 | 9.49 | 0.072 | 0.870 |
| aps_rand | 0.90 | far_ood_coco | 2,469 | 15.56 | 0.002 | 0.997 |
| aps_rand | 0.80 | near_ood | 4,600 | 1.53 | 0.593 | 0.137 |
| aps_rand | 0.80 | far_ood_cassava | 21,397 | 2.30 | 0.454 | 0.321 |
| aps_rand | 0.80 | far_ood_digigreen | 677 | 5.71 | 0.157 | 0.742 |
| aps_rand | 0.80 | far_ood_coco | 2,469 | 10.43 | 0.008 | 0.984 |

## 4.3 Selective classification

AURC: lower is better. E-AURC removes the part due to the error rate itself.

| Group | Score | n | Accuracy | AURC | E-AURC | Acc @80% | Acc @90% | Acc @95% | Cov @1% risk | Cov @0.5% risk |
|---|---|---|---|---|---|---|---|---|---|---|
| id_test | softmax | 4,962 | 0.9901 | 0.00035 | 0.00030 | 1.0000 | 0.9993 | 0.9977 | 1.000 | 0.984 |
| id_test | softmax_T | 4,962 | 0.9901 | 0.00035 | 0.00030 | 1.0000 | 0.9993 | 0.9977 | 1.000 | 0.984 |
| id_test | energy | 4,962 | 0.9901 | 0.00062 | 0.00057 | 1.0000 | 0.9982 | 0.9949 | 1.000 | 0.939 |
| id_test | knn_distance | 4,962 | 0.9901 | 0.00086 | 0.00081 | 0.9990 | 0.9969 | 0.9953 | 1.000 | 0.956 |
| id_test | mahalanobis | 4,962 | 0.9901 | 0.00090 | 0.00085 | 0.9990 | 0.9969 | 0.9943 | 1.000 | 0.948 |
| external_plant_pathology | softmax | 1,214 | 0.4728 | 0.25734 | 0.08410 | 0.5658 | 0.5197 | 0.4939 | 0.094 | 0.084 |
| external_plant_pathology | softmax_T | 1,214 | 0.4728 | 0.25766 | 0.08442 | 0.5658 | 0.5197 | 0.4939 | 0.093 | 0.083 |
| external_plant_pathology | energy | 1,214 | 0.4728 | 0.24721 | 0.07398 | 0.5679 | 0.5151 | 0.4948 | 0.115 | 0.076 |
| external_plant_pathology | knn_distance | 1,214 | 0.4728 | 0.25847 | 0.08524 | 0.5658 | 0.5215 | 0.4957 | 0.114 | 0.072 |
| external_plant_pathology | mahalanobis | 1,214 | 0.4728 | 0.27440 | 0.10116 | 0.5556 | 0.5169 | 0.4913 | 0.085 | 0.031 |

![reliability](fig_reliability.png)

![risk-coverage](fig_risk_coverage.png)

Limitations: id_test accuracy is near ceiling, so it has few errors and its ECE/AURC estimates rest on a small number of mistakes; the external set is the more informative test. Conformal coverage is marginal, not per class, and assumes exchangeability (design section 6).
